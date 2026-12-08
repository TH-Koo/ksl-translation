# -*- coding: utf-8 -*-
"""
dataset_loader.py (all-frames + padding mask)
- JSONL(train/val/test) 기반 수어 데이터셋 로더
- 비디오: frames=-1 이면 "전 프레임" 사용, 샘플마다 길이가 달라도 배치에서 시간축 0-패딩
- 출력 마스크:
    video_mask: [B, T]  (True=유효 프레임, False=패딩)
    kpt_mask:   [B, Tk] (True=유효 프레임, False=패딩)  # include_kpt일 때
- FaceMesh KPT(JSON)도 시간축 패딩하여 K: [B, Tk, P, C]
"""
from __future__ import annotations
import json, os, warnings
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torchvision.io import read_video
import torchvision.transforms as tvt

# ---- (옵션) mediapipe 사용 여부: compute_kpt_if_missing 때만 필요 ----
try:
    import mediapipe as mp  # pip install mediapipe
    MP_OK = True
except Exception:
    MP_OK = False

# ---- (선택) PyAV 폴백 ----
try:
    import av
    HAS_AV = True
except Exception:
    HAS_AV = False


# -----------------------------
# 0) 간단 문자 토크나이저
# -----------------------------
class CharTokenizer:
    def __init__(self, texts: List[str], specials=("<pad>", "<bos>", "<eos>")):
        vocab = set()
        for s in texts:
            if isinstance(s, str):
                vocab.update(list(s))
        self.itos = list(specials) + sorted(vocab)
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.pad_id = self.stoi["<pad>"]
        self.bos_id = self.stoi["<bos>"]
        self.eos_id = self.stoi["<eos>"]

    def encode(self, s: str) -> List[int]:
        ids = [self.bos_id]
        for ch in (s or ""):
            if ch in self.stoi:
                ids.append(self.stoi[ch])
        ids.append(self.eos_id)
        return ids

    def decode(self, ids: List[int]) -> str:
        toks = []
        for i in ids:
            if 0 <= i < len(self.itos):
                t = self.itos[i]
                if t not in ("<pad>", "<bos>", "<eos>"):
                    toks.append(t)
        return "".join(toks)

    @property
    def vocab_size(self) -> int:
        return len(self.itos)


# -----------------------------
# 1) 시간축 인덱스 샘플러
# -----------------------------
def uniform_temporal_indices(num_src: int, num_dst: int) -> np.ndarray:
    """
    num_dst > 0 : 균일 샘플링 (기존과 동일)
    num_dst == -1: 전 프레임 사용 (0..num_src-1)
    """
    if num_src <= 0:
        return np.zeros((1,), dtype=np.int64)  # 빈 영상 방어
    if num_dst == -1:
        return np.arange(num_src, dtype=np.int64)  # <-- 전 프레임
    if num_src == num_dst:
        return np.arange(num_dst, dtype=np.int64)
    ts = np.linspace(0, max(num_src - 1, 0), num_dst)
    return np.clip(np.round(ts).astype(np.int64), 0, max(num_src - 1, 0))


# -----------------------------
# 2) 형태소 JSON 파서(옵션)
# -----------------------------
def parse_morpheme_json(json_path: str) -> Dict[str, Any]:
    out = {"segments": [], "text": ""}
    if not json_path or not os.path.isfile(json_path):
        return out
    try:
        obj = json.loads(Path(json_path).read_text(encoding="utf-8"))
    except Exception:
        return out

    data = obj.get("data", [])
    items = []
    for seg in data:
        st = float(seg.get("start", 0.0)) if str(seg.get("start", "")).strip() != "" else 0.0
        en = float(seg.get("end", 0.0)) if str(seg.get("end", "")).strip() != "" else 0.0
        attrs = seg.get("attributes", [])
        if isinstance(attrs, dict):
            attrs = [attrs]
        names = []
        for a in attrs:
            nm = a.get("name")
            if isinstance(nm, str) and nm.strip():
                names.append(nm.strip())
        if names:
            tok = " ".join(names)
            items.append((st, en, tok))

    items.sort(key=lambda x: x[0])
    out["segments"] = items
    out["text"] = " ".join([t for _, _, t in items]).strip()
    return out


# -----------------------------
# 3) KPT(JSON) 파서
# -----------------------------
def _facemesh_array(sequence) -> Optional[np.ndarray]:
    try:
        array = np.asarray(sequence, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if (array.ndim != 3 or array.shape[0] == 0 or array.shape[1] not in (468, 478)
            or array.shape[2] not in (2, 3) or not np.isfinite(array).all()):
        return None
    array = array[:, :468]
    if array.shape[2] == 2:
        array = np.pad(array, ((0, 0), (0, 0), (0, 1)))
    return array


def parse_kpt_json(json_path: str) -> Optional[np.ndarray]:
    """
    다양한 스키마 시도:
    - {"frames":[{"landmarks":[{"x":..,"y":..,"z":..}, ...]}, ...]}
    - {"data":[{"keypoints":[[x,y(,z)]*P], "frame":t}, ...]}
    - {"landmarks":[[x,y,z]*P]*T}
    반환: np.ndarray [T,468,3]
    """
    if not json_path or not os.path.isfile(json_path):
        return None
    try:
        obj = json.loads(Path(json_path).read_text(encoding="utf-8"))
    except Exception:
        return None

    frames = obj.get("frames")
    if isinstance(frames, list) and len(frames) > 0 and "landmarks" in frames[0]:
        seq = []
        for fr in frames:
            lms = fr.get("landmarks", [])
            row = []
            for p in lms:
                if isinstance(p, dict) and "x" in p and "y" in p:
                    row.append([float(p["x"]), float(p["y"]), float(p.get("z", 0.0))])
            seq.append(row[:468] if row else np.zeros((468, 3), dtype=np.float32))
        if seq:
            return _facemesh_array(seq)

    data = obj.get("data")
    if isinstance(data, list) and len(data) > 0:
        seq = []
        for it in data:
            kps = it.get("keypoints")
            if isinstance(kps, list) and len(kps) > 0 and isinstance(kps[0], list):
                seq.append(kps)
        if seq:
            return _facemesh_array(seq)

    lms = obj.get("landmarks")
    if isinstance(lms, list) and len(lms) > 0 and isinstance(lms[0], list):
        return _facemesh_array(lms)

    return None


# -----------------------------
# 4) Dataset & Collate
# -----------------------------
@dataclass
class VideoCfg:
    frames: int = 32     # -1: 전 프레임 사용
    size: int = 224
    center_crop: bool = False
    normalize: bool = True

class SignDataset(Dataset):
    def __init__(
        self,
        jsonl_path: str,
        video_cfg: VideoCfg = VideoCfg(),
        include_kpt: bool = False,
        include_morph: bool = False,
        text_key: str = "text",
        compute_kpt_if_missing: bool = False,   # mediapipe 가용 시만 유효
    ):
        super().__init__()
        self.rows: List[Dict[str, Any]] = [
            json.loads(l) for l in Path(jsonl_path).read_text(encoding="utf-8").splitlines() if l.strip()
        ]
        self.cfg = video_cfg
        self.include_kpt = include_kpt
        self.include_morph = include_morph
        self.text_key = text_key
        self.compute_kpt_if_missing = compute_kpt_if_missing

        # 비디오 전처리
        self.resize = tvt.Resize((self.cfg.size, self.cfg.size))
        self.crop = tvt.CenterCrop((self.cfg.size, self.cfg.size)) if self.cfg.center_crop else None
        self.to_float = tvt.ConvertImageDtype(torch.float32)
        self.norm = tvt.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)) if self.cfg.normalize else nn.Identity()

        # (옵션) mediapipe 준비
        if self.compute_kpt_if_missing and self.include_kpt and not MP_OK:
            warnings.warn("[WARN] compute_kpt_if_missing=True 이지만 mediapipe 미설치 → kpt 추출 비활성화")

    def __len__(self) -> int:
        return len(self.rows)

    def _load_video(self, path: str) -> Optional[torch.Tensor]:
        if not os.path.isfile(path):
            warnings.warn(f"[WARN] video not found: {path}")
            return None

        # 1) torchvision backend
        try:
            video, _, _ = read_video(path, pts_unit="sec")  # [T,H,W,C] uint8
            if video.numel() == 0 or video.shape[0] == 0:
                raise RuntimeError("empty decoded frames")
            idx = uniform_temporal_indices(video.shape[0], self.cfg.frames)
            video = video[idx]  # frames == -1 이면 전 프레임
            video = video.permute(0, 3, 1, 2)  # [T,C,H,W]
            frames = []
            for f in video:  # [C,H,W]
                f = self.resize(f)
                if self.crop is not None:
                    f = self.crop(f)
                f = self.to_float(f / 255.0)
                f = self.norm(f)
                frames.append(f)
            v = torch.stack(frames, dim=1)  # [C,T,H,W]
            return v
        except Exception as e:
            warnings.warn(f"[WARN] torchvision read_video failed: {path} ({e})")

        # 2) PyAV 폴백
        if HAS_AV:
            try:
                container = av.open(path)
                stream = container.streams.video[0]
                frames_list = []
                for _, frame in enumerate(container.decode(stream)):
                    img = frame.to_rgb().to_ndarray()  # HWC uint8
                    ten = torch.from_numpy(img).permute(2, 0, 1)  # CHW
                    ten = self.resize(ten)
                    if self.crop is not None:
                        ten = self.crop(ten)
                    ten = self.to_float(ten / 255.0)
                    ten = self.norm(ten)
                    frames_list.append(ten)
                    if self.cfg.frames != -1 and len(frames_list) >= self.cfg.frames:
                        break
                container.close()
                if not frames_list:
                    raise RuntimeError("empty decoded frames by PyAV")
                v = torch.stack(frames_list, dim=1)  # [C,T,H,W]
                if self.cfg.frames != -1:
                    T = v.shape[1]
                    if T < self.cfg.frames:
                        pad = torch.zeros(v.shape[0], self.cfg.frames - T, v.shape[2], v.shape[3], dtype=v.dtype)
                        v = torch.cat([v, pad], dim=1)
                return v
            except Exception as e:
                warnings.warn(f"[WARN] PyAV decode failed: {path} ({e})")

        return None

    def _load_kpt(self, kpt_path: str, video_for_fallback: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """
        kpt_path가 있으면 JSON을 읽고, 없고 compute_kpt_if_missing=True면 mediapipe로 프레임별 추출(느림)
        반환: torch.Tensor [T, P, C]  (C=2|3)
        """
        arr = parse_kpt_json(kpt_path) if kpt_path else None
        if arr is not None:
            return torch.from_numpy(arr.astype("float32"))

        # fallback: mediapipe 런타임 추출 (느림)
        if self.compute_kpt_if_missing and MP_OK and (video_for_fallback is not None):
            T = video_for_fallback.shape[1]
            vid = (video_for_fallback - video_for_fallback.min()) / (video_for_fallback.max() - video_for_fallback.min() + 1e-6)
            vid = (vid * 255.0).clamp(0, 255).to(torch.uint8).cpu()
            seq = []
            with mp.solutions.face_mesh.FaceMesh(max_num_faces=1, static_image_mode=False,
                                                 refine_landmarks=True) as fm:
                for t in range(T):
                    img = vid[:, t].permute(1, 2, 0).contiguous().numpy()
                    res = fm.process(img)
                    if not res.multi_face_landmarks:
                        seq.append(np.zeros((468, 3), dtype=np.float32))
                        continue
                    lm = res.multi_face_landmarks[0].landmark[:468]
                    seq.append(np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32))
            return torch.from_numpy(np.stack(seq, axis=0))
        return None

    def __getitem__(self, i: int) -> Optional[Dict[str, Any]]:
        row = self.rows[i]
        video_path = row.get("video", "")
        text = row.get(self.text_key, "") or ""

        v = self._load_video(video_path)
        if v is None:
            return None

        sample: Dict[str, Any] = {
            "video": v,                # [C,T,H,W]
            "text": text,
            "video_path": video_path,
            "sample_id": row.get("sample_id", ""),
            "angle": row.get("angle", ""),
            "method": row.get("method", ""),
            "kind": row.get("kind", ""),
        }

        if self.include_morph:
            morph_path = row.get("morph", "")
            morph_info = parse_morpheme_json(morph_path)
            sample["morph_text"] = morph_info.get("text", "")
            sample["morph_segments"] = morph_info.get("segments", [])

        if self.include_kpt:
            kpt_path = row.get("kpt", "")
            kpt = self._load_kpt(kpt_path, v)
            sample["kpt"] = kpt if kpt is not None else None  # [T,P,C] or None

        return sample


def collate_sign(batch: List[Optional[Dict[str, Any]]], tokenizer: CharTokenizer) -> Optional[Dict[str, Any]]:
    # None 샘플 제거
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return None

    # --- (1) 비디오 시간축 패딩 ---
    vids = [b["video"] for b in batch]  # each: [C,T,H,W]
    Ts = [v.shape[1] for v in vids]
    maxT = max(Ts)
    C, H, W = vids[0].shape[0], vids[0].shape[2], vids[0].shape[3]
    V = torch.zeros(len(batch), C, maxT, H, W, dtype=vids[0].dtype)
    Vmask = torch.zeros(len(batch), maxT, dtype=torch.bool)  # True = 유효 프레임
    for i, v in enumerate(vids):
        t = v.shape[1]
        V[i, :, :t] = v
        Vmask[i, :t] = True

    # --- (2) 텍스트 패딩 ---
    ys = [torch.tensor(tokenizer.encode(b["text"]), dtype=torch.long) for b in batch]
    maxL = max(y.size(0) for y in ys)
    y_ids = torch.full((len(batch), maxL), tokenizer.pad_id, dtype=torch.long)
    y_mask = torch.zeros((len(batch), maxL), dtype=torch.bool)
    for i, y in enumerate(ys):
        L = y.size(0)
        y_ids[i, :L] = y
        y_mask[i, :L] = True

    out: Dict[str, Any] = {
        "video": V,                # [B,3,T,H,W]
        "video_mask": Vmask,       # [B,T]  (True=유효)
        "y_ids": y_ids,            # [B,L]
        "y_mask": y_mask,          # [B,L] (True=유효)
        "video_paths": [b["video_path"] for b in batch],
        "sample_ids": [b["sample_id"] for b in batch],
        "angles": [b["angle"] for b in batch],
        "methods": [b["method"] for b in batch],
        "kinds": [b["kind"] for b in batch],
        "raw_texts": [b["text"] for b in batch],
    }

    # --- (3) kpt 시간축 패딩 (있는 경우만) ---
    if "kpt" in batch[0]:
        kpts = [b.get("kpt") for b in batch]            # each: [T,P,C] or None
        valid = [k for k in kpts if k is not None]
        if len(valid) == 0:
            out["kpt"] = None
            out["kpt_mask"] = None
        else:
            P = valid[0].shape[1]; Cc = valid[0].shape[2]
            Tk = [k.shape[0] if k is not None else 0 for k in kpts]
            maxTk = max(Tk)
            K = torch.zeros(len(batch), maxTk, P, Cc, dtype=torch.float32)
            Km = torch.zeros(len(batch), maxTk, dtype=torch.bool)
            for i, k in enumerate(kpts):
                if k is None:
                    continue
                t = k.shape[0]
                K[i, :t] = k
                Km[i, :t] = True
            out["kpt"] = K              # [B,Tk,P,C]
            out["kpt_mask"] = Km        # [B,Tk]

    if "morph_text" in batch[0]:
        out["morph_texts"] = [b.get("morph_text", "") for b in batch]
        out["morph_segments"] = [b.get("morph_segments", []) for b in batch]

    return out
