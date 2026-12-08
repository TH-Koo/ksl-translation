# -*- coding: utf-8 -*-
"""
dataset_loader.py
- JSONL(train/val/test) 기반 수어 데이터셋 로더
- 비디오 로딩 실패 시 None 반환(학습 계속)
- collate에서 None 샘플 제거
"""

from __future__ import annotations
import json, os, warnings
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torchvision.io import read_video
import torchvision.transforms as tvt

# PyAV 폴백(선택)
try:
    import av  # pip install av
    HAS_AV = True
except Exception:
    HAS_AV = False


# -----------------------------
# 1) 간단 토크나이저 (문자 단위)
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
# 2) 시간축 샘플링/보정
# -----------------------------
def uniform_temporal_indices(num_src: int, num_dst: int) -> np.ndarray:
    if num_src <= 0:
        return np.zeros((num_dst,), dtype=np.int64)
    if num_src == num_dst:
        return np.arange(num_dst, dtype=np.int64)
    ts = np.linspace(0, max(num_src - 1, 0), num_dst)
    return np.clip(np.round(ts).astype(np.int64), 0, max(num_src - 1, 0))


# -----------------------------
# 3) 형태소/비수지 JSON 파서 (간단)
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
# 4) Dataset
# -----------------------------
@dataclass
class VideoCfg:
    frames: int = 32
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
    ):
        super().__init__()
        self.rows: List[Dict[str, Any]] = [
            json.loads(l) for l in Path(jsonl_path).read_text(encoding="utf-8").splitlines() if l.strip()
        ]
        self.cfg = video_cfg
        self.include_kpt = include_kpt
        self.include_morph = include_morph
        self.text_key = text_key

        # 비디오 전처리
        self.resize = tvt.Resize((self.cfg.size, self.cfg.size))
        self.crop = tvt.CenterCrop((self.cfg.size, self.cfg.size)) if self.cfg.center_crop else None
        self.to_float = tvt.ConvertImageDtype(torch.float32)
        self.norm = tvt.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)) if self.cfg.normalize else nn.Identity()

    def __len__(self) -> int:
        return len(self.rows)

    # ---- 비디오 로딩 (실패 시 None 반환) ----
    def _load_video(self, path: str) -> Optional[torch.Tensor]:
        if not os.path.isfile(path):
            warnings.warn(f"[WARN] video not found: {path}")
            return None

        # 1) torchvision.read_video 시도
        try:
            video, _, _ = read_video(path, pts_unit="sec")  # [T,H,W,C] uint8
            if video.numel() == 0 or video.shape[0] == 0:
                raise RuntimeError("empty decoded frames")
            idx = uniform_temporal_indices(video.shape[0], self.cfg.frames)
            video = video[idx]  # [T,H,W,C]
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

        # 2) PyAV 폴백 시도
        if HAS_AV:
            try:
                container = av.open(path)
                stream = container.streams.video[0]
                frames_list = []
                for i, frame in enumerate(container.decode(stream)):
                    img = frame.to_rgb().to_ndarray()  # HWC uint8
                    ten = torch.from_numpy(img).permute(2, 0, 1)  # CHW
                    ten = self.resize(ten)
                    if self.crop is not None:
                        ten = self.crop(ten)
                    ten = self.to_float(ten / 255.0)
                    ten = self.norm(ten)
                    frames_list.append(ten)
                    if len(frames_list) >= self.cfg.frames:
                        break
                container.close()
                if not frames_list:
                    raise RuntimeError("empty decoded frames by PyAV")
                v = torch.stack(frames_list, dim=1)  # [C,T,H,W]
                # 길이 부족하면 pad
                T = v.shape[1]
                if T < self.cfg.frames:
                    pad = torch.zeros(v.shape[0], self.cfg.frames - T, v.shape[2], v.shape[3], dtype=v.dtype)
                    v = torch.cat([v, pad], dim=1)
                return v
            except Exception as e:
                warnings.warn(f"[WARN] PyAV decode failed: {path} ({e})")

        # 3) 완전 실패 → None
        return None

    def __getitem__(self, i: int) -> Optional[Dict[str, Any]]:
        row = self.rows[i]
        video_path = row.get("video", "")
        text = row.get(self.text_key, "") or ""

        v = self._load_video(video_path)
        if v is None:
            # 깨진/읽기불가 영상 → None 리턴(나중에 collate에서 걸러냄)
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

        return sample


# -----------------------------
# 5) Collate (None 샘플 제거)
# -----------------------------
def collate_sign(batch: List[Optional[Dict[str, Any]]], tokenizer: CharTokenizer) -> Optional[Dict[str, Any]]:
    # None 샘플 제거
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return None

    # 비디오 묶기
    vids = torch.stack([b["video"] for b in batch], dim=0)  # [B,3,T,H,W]

    # 텍스트 토큰화 + 패딩
    ys = [torch.tensor(tokenizer.encode(b["text"]), dtype=torch.long) for b in batch]
    maxL = max(y.size(0) for y in ys)
    y_ids = torch.full((len(batch), maxL), tokenizer.pad_id, dtype=torch.long)
    y_mask = torch.zeros((len(batch), maxL), dtype=torch.bool)
    for i, y in enumerate(ys):
        L = y.size(0)
        y_ids[i, :L] = y
        y_mask[i, :L] = True

    out: Dict[str, Any] = {
        "video": vids,            # [B,3,T,H,W]
        "y_ids": y_ids,           # [B,L]
        "y_mask": y_mask,         # [B,L]
        "video_paths": [b["video_path"] for b in batch],
        "sample_ids": [b["sample_id"] for b in batch],
        "angles": [b["angle"] for b in batch],
        "methods": [b["method"] for b in batch],
        "kinds": [b["kind"] for b in batch],
        "raw_texts": [b["text"] for b in batch],
    }

    if "morph_text" in batch[0]:
        out["morph_texts"] = [b.get("morph_text", "") for b in batch]
        out["morph_segments"] = [b.get("morph_segments", []) for b in batch]

    return out
