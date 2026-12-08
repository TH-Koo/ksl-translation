# -*- coding: utf-8 -*-
"""
dataset_index.py (fixed)
- 영상/형태소/키포인트를 '정규화된 base'로 매칭
- 형태소 JSON: data[*].attributes[*].name 을 start 시간순으로 이어 text 생성
- 폴더 재귀 탐색(SEN/WRD/01~17 등)
"""
import argparse, json, os, re, sys, random
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

# ===== 파일명 정규화 =====
ANGLE_RE = re.compile(r"(?:_|-)([FUDRL])$", re.IGNORECASE)
SUFFIX_RE = re.compile(r"(?:_morpheme|_morph|_keypoint|_keypoints)$", re.IGNORECASE)

def normalize_base(name: str) -> str:
    """
    입력: 파일명(확장자 제거된 stem)
    처리: 접미어(_morpheme/_keypoint/...) 제거 → 끝의 각도(_F/_U/_D/_R/_L) 제거
    출력: 매칭에 쓰는 base
    예) NIA_SL_FS0001_CROWD01_F_morpheme -> NIA_SL_FS0001_CROWD01
        NIA_SL_FS0001_CROWD01_F -> NIA_SL_FS0001_CROWD01
    """
    stem = name
    # 1) 접미어 제거
    stem = SUFFIX_RE.sub("", stem)
    # 2) 끝 각도 토큰 제거
    m = ANGLE_RE.search(stem)
    if m:
        stem = stem[:-(len(m.group(1)) + 1)]
    return stem

def guess_kind_from_dir(path: Path) -> str:
    parts = [p.name.upper() for p in path.parents]
    for k in ("SEN", "WRD", "FINSP"):
        if k in parts:
            return k
    n = path.name.upper()
    if n.startswith("NIA_SL_SEN"): return "SEN"
    if n.startswith("NIA_SL_WRD"): return "WRD"
    if n.startswith("NIA_SL_FINSP"): return "FINSP"
    return "UNK"

# ===== 형태소 JSON → text =====
def load_text_from_morpheme(json_path: Path) -> Optional[str]:
    """
    data[*].attributes[*].name을 start 시간 기준 정렬 후 공백으로 연결.
    입력 구조는 metaData, data[{start,end,attributes[{name}]}] 형태입니다.
    """
    try:
        obj = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception:
        return None

    data = obj.get("data", [])
    items = []
    for seg in data:
        try:
            st = float(seg.get("start", 0.0))
        except Exception:
            st = 0.0
        attrs = seg.get("attributes", [])
        if isinstance(attrs, dict):
            attrs = [attrs]
        tokens = []
        for a in attrs:
            name = a.get("name")
            if isinstance(name, str) and name.strip():
                tokens.append(name.strip())
        if tokens:
            items.append((st, " ".join(tokens)))
    items.sort(key=lambda x: x[0])
    if not items:
        return None
    return " ".join(t for _, t in items).strip()

# ===== 유틸 =====
def rglob_many(root: Path, exts: Tuple[str, ...]) -> List[Path]:
    out: List[Path] = []
    for ext in exts:
        out += list(root.rglob(f"*{ext}"))
    return out

def first_or_none(paths: List[Path]) -> Optional[Path]:
    for p in paths:
        if p.is_file():
            return p
    return None

# ===== 인덱싱 =====
def build_index(videos_dir: Path, morph_dir: Path, kpt_dir: Path, out_dir: Path,
                train_ratio=0.8, val_ratio=0.1, seed=42):
    random.seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    video_files = rglob_many(videos_dir, (".mp4", ".avi"))
    morph_files = rglob_many(morph_dir,  (".json",))
    kpt_files   = rglob_many(kpt_dir,    (".json",))

    if not video_files:
        print(f"[ERROR] No video files in {videos_dir}"); sys.exit(1)

    videos_by_base: Dict[str, List[Path]] = defaultdict(list)
    for vp in video_files:
        base = normalize_base(vp.stem)
        videos_by_base[base].append(vp)

    morph_by_base: Dict[str, List[Path]] = defaultdict(list)
    for mp in morph_files:
        base = normalize_base(mp.stem)
        morph_by_base[base].append(mp)

    kpt_by_base: Dict[str, List[Path]] = defaultdict(list)
    for kp in kpt_files:
        base = normalize_base(kp.stem)
        kpt_by_base[base].append(kp)

    all_bases = sorted(set(videos_by_base.keys()))
    print(f"[INFO] base groups (video): {len(all_bases)}")

    n = len(all_bases)
    ids = list(range(n))
    random.shuffle(ids)
    n_train = int(n * train_ratio)
    n_val   = int(n * val_ratio)
    train_set = set(all_bases[i] for i in ids[:n_train])
    val_set   = set(all_bases[i] for i in ids[n_train:n_train+n_val])
    test_set  = set(all_bases[i] for i in ids[n_train+n_val:])

    print(f"[INFO] train: {len(train_set)} base groups")
    print(f"[INFO] val:   {len(val_set)} base groups")
    print(f"[INFO] test:  {len(test_set)} base groups")

    writers = {
        "train": (out_dir / "train.jsonl").open("w", encoding="utf-8"),
        "val":   (out_dir / "val.jsonl").open("w", encoding="utf-8"),
        "test":  (out_dir / "test.jsonl").open("w", encoding="utf-8"),
    }
    counts = {"train":0, "val":0, "test":0}
    missing = 0
    nonempty_text_groups = 0

    for base in all_bases:
        split = "train" if base in train_set else ("val" if base in val_set else "test")

        vlist = sorted(videos_by_base.get(base, []))
        morph_cands = sorted(morph_by_base.get(base, []))
        kpt_cands   = sorted(kpt_by_base.get(base, []))

        morph_path = first_or_none(morph_cands)
        kpt_path   = first_or_none(kpt_cands)

        text = None
        if morph_path:
            text = load_text_from_morpheme(morph_path)
            if text:
                nonempty_text_groups += 1

        for vp in vlist:
            line = {
                "video": vp.as_posix(),
                "text": text or "",
                "morph": morph_path.as_posix() if morph_path else "",
                "kpt":   kpt_path.as_posix() if kpt_path else "",
                "sample_id": base,
                "kind": guess_kind_from_dir(vp)
            }
            writers[split].write(json.dumps(line, ensure_ascii=False) + "\n")
            counts[split] += 1

        if not morph_path or not kpt_path:
            missing += 1

    for f in writers.values():
        f.close()

    print(f"[DONE] train/val/test jsonl saved to: {out_dir}")
    print(f"       counts: {counts}")
    print(f"[INFO] base groups with non-empty text: {nonempty_text_groups}")
    if missing > 0:
        print(f"[WARN] {missing} base groups had missing morph or keypoints. (text='' or kpt='')")

# ===== CLI =====
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos_dir", type=str, required=True)
    ap.add_argument("--morph_dir",  type=str, required=True)
    ap.add_argument("--kpt_dir",    type=str, required=True)
    ap.add_argument("--out_dir",    type=str, default="dataset/meta")
    ap.add_argument("--train_ratio", type=float, default=0.8)
    ap.add_argument("--val_ratio",   type=float, default=0.1)
    ap.add_argument("--seed",        type=int,   default=42)
    args = ap.parse_args()

    build_index(
        Path(args.videos_dir),
        Path(args.morph_dir),
        Path(args.kpt_dir),
        Path(args.out_dir),
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed
    )

if __name__ == "__main__":
    main()
