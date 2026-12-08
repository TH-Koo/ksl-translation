# -*- coding: utf-8 -*-
"""
infer.py — 학습된 3D-CvT + NMT 디코더로 수어 비디오 번역(추론)
예시:
python infer.py ^
  --video "dataset\\videos\\SEN\\real\\01\\sample.mp4" ^
  --ckpt runs\\exp1\\ckpt_best.pt ^
  --vocab runs\\exp1\\vocab.json ^
  --frames 16 --size 192 ^
  --strategy beam --beam_size 5 --max_len 128 --device auto
"""

from __future__ import annotations
import json, argparse, math, warnings
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as tvt
from torchvision.io import read_video

# 학습 시 사용한 모듈
from cvt3d_encoder import CvT3DEncoderMS
from nmt_decoder import NMTDecoder

warnings.filterwarnings("ignore", message=".*nested_tensor.*")
warnings.filterwarnings("ignore", category=UserWarning, module="torchvision.io")


# -----------------------------
# 토크나이저 (추론 전용: decode만 필요)
# -----------------------------
class CharTokenizerLite:
    def __init__(self, itos):
        self.itos = itos
        # 학습 스크립트에서 pad/bos/eos 순서는 (<pad>, <bos>, <eos>) 고정
        self.pad_id, self.bos_id, self.eos_id = 0, 1, 2

    def decode(self, ids):
        out = []
        for i in ids:
            if 0 <= i < len(self.itos):
                tok = self.itos[i]
                if tok not in ("<pad>", "<bos>", "<eos>"):
                    out.append(tok)
        return "".join(out)


# -----------------------------
# 비디오 로딩/전처리
# -----------------------------
def uniform_indices(num_src: int, num_dst: int):
    import numpy as np
    if num_src <= 0:
        return [0] * num_dst
    if num_src == num_dst:
        return list(range(num_dst))
    ts = np.linspace(0, max(0, num_src - 1), num_dst)
    return list(map(int, ts.round()))

def load_video_tensor(path: str, frames: int = 32, size: int = 224, normalize=True) -> torch.Tensor:
    """
    반환: [1, 3, T, H, W] float32
    """
    v, _, _ = read_video(path, pts_unit="sec")  # [T,H,W,C] uint8
    if v.numel() == 0:
        raise RuntimeError(f"Empty video: {path}")
    T_src = v.shape[0]
    idx = uniform_indices(T_src, frames)
    v = v[idx]  # [T,H,W,C]

    # [T,C,H,W]
    v = v.permute(0, 3, 1, 2).contiguous()
    resize = tvt.Resize((size, size))
    to_float = tvt.ConvertImageDtype(torch.float32)
    norm = tvt.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)) if normalize else nn.Identity()

    frames_out = []
    for f in v:
        f = resize(f)
        f = to_float(f / 255.0)
        f = norm(f)
        frames_out.append(f)
    x = torch.stack(frames_out, dim=1)  # [C,T,H,W]
    return x.unsqueeze(0)               # [1,3,T,H,W]


# -----------------------------
# Greedy / Beam 디코딩 유틸
# -----------------------------
@torch.no_grad()
def greedy_decode(dec: NMTDecoder, memory: torch.Tensor,
                  bos_id: int, eos_id: int, pad_id: int,
                  max_len: int = 128) -> torch.Tensor:
    """
    간단한 greedy 디코더 (배치 1 전제)
    반환: [1, L] (BOS 포함)
    """
    device = memory.device
    y = torch.tensor([[bos_id]], dtype=torch.long, device=device)  # [1,1]
    for _ in range(max_len):
        logits = dec(memory, y)        # [1,L,V]
        next_tok = logits[:, -1, :].argmax(-1)  # [1]
        y = torch.cat([y, next_tok.unsqueeze(1)], dim=1)
        if next_tok.item() == eos_id:
            break
    return y


@torch.no_grad()
def beam_search(dec: NMTDecoder, memory: torch.Tensor,
                bos_id: int, eos_id: int, pad_id: int,
                beam_size: int = 5, max_len: int = 128, length_penalty: float = 0.6) -> torch.Tensor:
    """
    간단한 빔 서치 구현 (배치 1 전제)
    반환: [1, L] (BOS 포함)
    """
    device = memory.device
    # 후보: (seqTensor, logprob, finished)
    beams = [(torch.tensor([bos_id], dtype=torch.long, device=device), 0.0, False)]

    for _ in range(max_len):
        new_beams = []
        all_finished = True
        for seq, score, done in beams:
            if done:
                new_beams.append((seq, score, True))
                continue
            all_finished = False
            # 전체 prefix를 넣고 마지막 step 확률만 사용
            logits = dec(memory, seq.unsqueeze(0))          # [1,L,V]
            logprobs = F.log_softmax(logits[:, -1, :], dim=-1).squeeze(0)  # [V]
            topk = torch.topk(logprobs, k=beam_size, dim=-1)
            for tok, lp in zip(topk.indices.tolist(), topk.values.tolist()):
                next_seq = torch.cat([seq, torch.tensor([tok], device=device)])
                next_done = (tok == eos_id)
                new_beams.append((next_seq, score + lp, next_done))

        # 종료 체크
        if all_finished:
            break

        # 상위 beam_size 선택 (length penalty 포함)
        def normed(s, l):
            # GNMT 스타일 length penalty
            lp = ((5 + l) / 6) ** length_penalty
            return s / lp

        new_beams.sort(key=lambda x: normed(x[1], len(x[0]) - 1), reverse=True)
        beams = new_beams[:beam_size]

        # 모든 빔이 EOS면 종료
        if all(b[2] for b in beams):
            break

    # 최종 선택
    beams.sort(key=lambda x: (x[2], x[1] / (((5 + len(x[0]) - 1) / 6) ** length_penalty)), reverse=True)
    best_seq = beams[0][0].unsqueeze(0)  # [1,L]
    return best_seq


# -----------------------------
# 모델 로드 (checkpoints)
# -----------------------------
def load_models(ckpt_path: str, vocab_path: str, device: torch.device):
    # 토크나이저 복원
    itos = json.loads(Path(vocab_path).read_text(encoding="utf-8"))["itos"]
    tokenizer = CharTokenizerLite(itos)

    # 모델 생성 (학습 시 기본 설정과 동일)
    enc = CvT3DEncoderMS(in_ch=3, out_dim=384).to(device)
    dec = NMTDecoder(
        vocab=len(itos),
        d_model=384,              # enc_dim과 일치
        nhead=6,
        num_layers=4,
        dim_ff=1536,
        dropout=0.1,
        max_len=1024,
        enc_dim=enc.out_dim,
        pad_id=tokenizer.pad_id,
        bos_id=tokenizer.bos_id,
        eos_id=tokenizer.eos_id,
    ).to(device)

    # 체크포인트 로드 (불일치 키 허용)
    ckpt = torch.load(ckpt_path, map_location=device)
    if "enc" in ckpt:
        enc.load_state_dict(ckpt["enc"], strict=False)
    if "dec" in ckpt:
        dec.load_state_dict(ckpt["dec"], strict=False)
    enc.eval(); dec.eval()
    return enc, dec, tokenizer


# -----------------------------
# 추론
# -----------------------------
@torch.no_grad()
def translate_video(video_path: str, ckpt_path: str, vocab_path: str,
                    frames: int = 32, size: int = 224, strategy: str = "greedy",
                    beam_size: int = 5, max_len: int = 128, device_str: str = "auto") -> str:
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    enc, dec, tok = load_models(ckpt_path, vocab_path, device)
    x = load_video_tensor(video_path, frames=frames, size=size).to(device)  # [1,3,T,H,W]
    memory = enc(x, mode="seq")  # [1,N,D]

    if strategy.lower() == "beam":
        hyp_ids = beam_search(dec, memory, tok.bos_id, tok.eos_id, tok.pad_id,
                              beam_size=beam_size, max_len=max_len)
    else:
        hyp_ids = greedy_decode(dec, memory, tok.bos_id, tok.eos_id, tok.pad_id,
                                max_len=max_len)

    ids = hyp_ids[0].tolist()
    # BOS 제거, EOS까지 자르기
    if ids and ids[0] == tok.bos_id: ids = ids[1:]
    if tok.eos_id in ids: ids = ids[:ids.index(tok.eos_id)]
    text = tok.decode(ids)
    return text


# -----------------------------
# CLI
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=str, required=True, help="입력 수어 영상 경로 (.mp4 등)")
    ap.add_argument("--ckpt", type=str, required=True, help="학습된 체크포인트 (ckpt_best.pt 또는 ckpt_epXXX.pt)")
    ap.add_argument("--vocab", type=str, required=True, help="vocab.json (train.py가 저장)")
    ap.add_argument("--frames", type=int, default=32)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--strategy", type=str, default="greedy", choices=["greedy", "beam"])
    ap.add_argument("--beam_size", type=int, default=5, help="beam search width")
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--device", type=str, default="auto", help="auto|cpu|cuda")
    args = ap.parse_args()

    text = translate_video(
        video_path=args.video,
        ckpt_path=args.ckpt,
        vocab_path=args.vocab,
        frames=args.frames,
        size=args.size,
        strategy=args.strategy,
        beam_size=args.beam_size,
        max_len=args.max_len,
        device_str=args.device
    )
    print(f"[INPUT]  {args.video}")
    print(f"[OUTPUT] {text}")


if __name__ == "__main__":
    main()
