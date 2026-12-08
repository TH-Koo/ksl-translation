# -*- coding: utf-8 -*-
"""
infer.py (sliding-window ready + padding mask wired)

예)
python infer.py \
  --video sample.mp4 \
  --ckpt  runs/exp_sw/ckpt_best.pt \
  --vocab runs/exp_sw/vocab.json \
  --frames -1 --size 224 \
  --strategy beam --beam_size 5 \
  --use_kpt --kpt_json sample.kpt.json --fusion concat \
  --use_sliding --win 64 --stride 16
"""
from __future__ import annotations
import json, argparse, warnings
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as tvt
from torchvision.io import read_video
import numpy as np

from cvt3d_encoder import CvT3DEncoderMS
from dataset_loader import parse_kpt_json
from nmt_decoder import NMTDecoder
from facemesh_encoder import FaceMeshEncoder
from dual_encoder import DualEncoder

warnings.filterwarnings("ignore", message=".*nested_tensor.*")
warnings.filterwarnings("ignore", category=UserWarning, module="torchvision.io")

class CharTokenizerLite:
    def __init__(self, itos):
        self.itos = itos
        self.pad_id, self.bos_id, self.eos_id = 0, 1, 2
    def decode(self, ids):
        out = []
        for i in ids:
            if 0 <= i < len(self.itos):
                tok = self.itos[i]
                if tok not in ("<pad>", "<bos>", "<eos>"):
                    out.append(tok)
        return "".join(out)

def _uniform_indices(num_src: int, num_dst: int):
    if num_src <= 0: 
        return [0]
    if num_dst == -1:
        return list(range(num_src))          # <-- 전 프레임
    if num_src == num_dst:
        return list(range(num_dst))
    ts = np.linspace(0, max(0, num_src-1), num_dst)
    return list(map(int, ts.round()))

def load_video_tensor(path: str, frames: int = 32, size: int = 224, normalize=True):
    v, _, _ = read_video(path, pts_unit="sec")  # [T,H,W,C] uint8
    if v.numel() == 0:
        raise RuntimeError(f"Empty video: {path}")
    T_src = v.shape[0]
    idx = _uniform_indices(T_src, frames)
    v = v[idx].permute(0, 3, 1, 2).contiguous()  # [T,C,H,W]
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

# -----------------------
# 슬라이딩 윈도우 인코딩
# -----------------------
@torch.no_grad()
def _encode_with_sliding(enc, video_1: torch.Tensor,
                         kpt_1: torch.Tensor | None,
                         use_kpt: bool, fusion: str,
                         win: int, stride: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    video_1: [1,3,T,H,W], kpt_1: [1,Tk,P,C] or None
    -> memory [1, N_total, D], mem_kpm [1, N_total] (True=pad)
    """
    assert video_1.ndim == 5 and video_1.shape[0] == 1
    device = video_1.device
    T = video_1.shape[2]
    mem_chunks, valid_chunks = [], []
    t0 = 0
    while t0 < T:
        t1 = min(t0 + win, T)
        v_chunk = video_1[:, :, t0:t1]
        if use_kpt and (kpt_1 is not None):
            Tk = kpt_1.shape[1]
            k0, k1 = min(t0, Tk), min(t1, Tk)
            k_chunk = kpt_1[:, k0:k1] if k1 > k0 else None
            mem = enc(v_chunk, k_chunk)
        else:
            mem = enc(v_chunk)
        Nw = mem.shape[1]
        mem_chunks.append(mem)
        valid_chunks.append(torch.ones(1, Nw, dtype=torch.bool, device=device))
        if t1 == T: break
        t0 += stride
    memory = torch.cat(mem_chunks, dim=1)
    mem_kpm = ~torch.cat(valid_chunks, dim=1)   # True=pad → 없음(전부 유효) → False
    return memory, mem_kpm

@torch.no_grad()
def _encode_no_sliding(enc, video_1: torch.Tensor,
                       kpt_1: torch.Tensor | None,
                       use_kpt: bool, fusion: str) -> tuple[torch.Tensor, torch.Tensor]:
    if use_kpt and (kpt_1 is not None):
        mem = enc(video_1, kpt_1)
    else:
        mem = enc(video_1)
    mem_kpm = torch.zeros(1, mem.shape[1], dtype=torch.bool, device=mem.device)  # pad 없음
    return mem, mem_kpm

# -----------------------
# 디코딩
# -----------------------
@torch.no_grad()
def greedy_decode(dec: NMTDecoder, memory: torch.Tensor,
                  bos_id: int, eos_id: int, pad_id: int,
                  memory_key_padding_mask: torch.Tensor | None,
                  max_len: int = 128) -> torch.Tensor:
    y = torch.tensor([[bos_id]], dtype=torch.long, device=memory.device)  # [1,1]
    for _ in range(max_len):
        tgt_kpm = (y == pad_id)  # [1, L]
        logits = dec(memory, y,
                     memory_key_padding_mask=memory_key_padding_mask,
                     tgt_key_padding_mask=tgt_kpm)
        nxt = logits[:, -1, :].argmax(-1)  # [1]
        y = torch.cat([y, nxt.unsqueeze(1)], dim=1)
        if nxt.item() == eos_id: break
    return y

@torch.no_grad()
def beam_search(dec: NMTDecoder, memory: torch.Tensor,
                bos_id: int, eos_id: int, pad_id: int,
                memory_key_padding_mask: torch.Tensor | None,
                beam_size: int = 5, max_len: int = 128, length_penalty: float = 0.6) -> torch.Tensor:
    beams = [(torch.tensor([bos_id], device=memory.device), 0.0, False)]
    for _ in range(max_len):
        new_beams=[]
        all_finished = True
        for seq, score, done in beams:
            if done:
                new_beams.append((seq, score, True)); continue
            all_finished = False
            tgt_kpm = (seq.unsqueeze(0) == pad_id)  # [1,L]
            logits = dec(memory, seq.unsqueeze(0),
                         memory_key_padding_mask=memory_key_padding_mask,
                         tgt_key_padding_mask=tgt_kpm)
            logprobs = F.log_softmax(logits[:, -1, :], dim=-1).squeeze(0)
            topk = torch.topk(logprobs, k=beam_size, dim=-1)
            for tok, lp in zip(topk.indices.tolist(), topk.values.tolist()):
                ns = torch.cat([seq, torch.tensor([tok], device=memory.device)])
                new_beams.append((ns, score+lp, tok==eos_id))
        if all_finished: break
        def normed(s, l): lp = ((5+l)/6)**length_penalty; return s/lp
        new_beams.sort(key=lambda x: normed(x[1], len(x[0])-1), reverse=True)
        beams = new_beams[:beam_size]
        if all(b[2] for b in beams): break
    beams.sort(key=lambda x: (x[2], x[1]/(((5+len(x[0])-1)/6)**length_penalty)), reverse=True)
    return beams[0][0].unsqueeze(0)

# -----------------------
# 모델 로드
# -----------------------
def load_models(ckpt_path: str, vocab_path: str, device: torch.device,
                use_kpt: bool, fusion: str):
    itos = json.loads(Path(vocab_path).read_text(encoding="utf-8"))["itos"]
    tok = CharTokenizerLite(itos)
    vid_enc = CvT3DEncoderMS(in_ch=3, out_dim=384).to(device)
    if use_kpt:
        kpt_enc = FaceMeshEncoder(points=468, coord_dim=3, out_dim=384, num_layers=2).to(device)
        enc = DualEncoder(vid_enc, kpt_enc, fusion=fusion, out_dim=384).to(device)
        enc_dim = 384
    else:
        enc = vid_enc
        enc_dim = 384
    dec = NMTDecoder(
        vocab=len(itos), d_model=384, nhead=6, num_layers=4, dim_ff=1536, dropout=0.1,
        max_len=1024, enc_dim=enc_dim, pad_id=tok.pad_id, bos_id=tok.bos_id, eos_id=tok.eos_id
    ).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    if "enc" in ckpt: enc.load_state_dict(ckpt["enc"], strict=False)
    if "dec" in ckpt: dec.load_state_dict(ckpt["dec"], strict=False)
    enc.eval(); dec.eval()
    return enc, dec, tok

# -----------------------
# 메인 추론
# -----------------------
@torch.no_grad()
def translate_video(video_path: str, ckpt_path: str, vocab_path: str,
                    frames: int = -1, size: int = 224, strategy: str = "greedy",
                    beam_size: int = 5, max_len: int = 128, device_str: str = "auto",
                    use_kpt: bool=False, kpt_json: str="", fusion: str="concat",
                    use_sliding: bool=False, win: int=64, stride: int=16) -> str:
    if device_str == "auto":
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)
    enc, dec, tok = load_models(ckpt_path, vocab_path, device, use_kpt, fusion)
    x = load_video_tensor(video_path, frames=frames, size=size).to(device)  # [1,3,T,H,W]
    kpt = None
    if use_kpt:
        landmarks = parse_kpt_json(kpt_json)
        if landmarks is None:
            raise ValueError("듀얼 추론에는 FaceMesh 좌표가 포함된 --kpt_json이 필요합니다.")
        kpt = torch.from_numpy(landmarks).unsqueeze(0).to(device)

    if use_sliding:
        memory, mem_kpm = _encode_with_sliding(enc, x, kpt, use_kpt, fusion, win, stride)
    else:
        memory, mem_kpm = _encode_no_sliding(enc, x, kpt, use_kpt, fusion)

    if strategy.lower() == "beam":
        hyp_ids = beam_search(dec, memory, tok.bos_id, tok.eos_id, tok.pad_id,
                              memory_key_padding_mask=mem_kpm,
                              beam_size=beam_size, max_len=max_len)
    else:
        hyp_ids = greedy_decode(dec, memory, tok.bos_id, tok.eos_id, tok.pad_id,
                                memory_key_padding_mask=mem_kpm,
                                max_len=max_len)

    ids = hyp_ids[0].tolist()
    if ids and ids[0] == tok.bos_id: ids = ids[1:]
    if tok.eos_id in ids: ids = ids[:ids.index(tok.eos_id)]
    return tok.decode(ids)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=str, required=True)
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--vocab", type=str, required=True)
    ap.add_argument("--frames", type=int, default=-1)  # -1: 전 프레임
    ap.add_argument("--size",   type=int, default=224)
    ap.add_argument("--strategy", type=str, default="greedy", choices=["greedy","beam"])
    ap.add_argument("--beam_size", type=int, default=5)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--device", type=str, default="auto")

    # 듀얼 옵션
    ap.add_argument("--use_kpt", action="store_true")
    ap.add_argument("--kpt_json", type=str, default="")
    ap.add_argument("--fusion", type=str, default="concat", choices=["concat","proj"])

    # ★ 슬라이딩 윈도우
    ap.add_argument("--use_sliding", action="store_true")
    ap.add_argument("--win", type=int, default=64)
    ap.add_argument("--stride", type=int, default=16)

    args = ap.parse_args()

    text = translate_video(
        video_path=args.video, ckpt_path=args.ckpt, vocab_path=args.vocab,
        frames=args.frames, size=args.size, strategy=args.strategy,
        beam_size=args.beam_size, max_len=args.max_len, device_str=args.device,
        use_kpt=args.use_kpt, kpt_json=args.kpt_json, fusion=args.fusion,
        use_sliding=args.use_sliding, win=args.win, stride=args.stride
    )
    print(f"[INPUT]  {args.video}")
    print(f"[OUTPUT] {text}")

if __name__ == "__main__":
    main()
