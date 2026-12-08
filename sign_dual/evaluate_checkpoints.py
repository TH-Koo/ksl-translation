# -*- coding: utf-8 -*-
"""
evaluate_checkpoints.py (sliding-window ready + padding mask wired)

예)
python evaluate_checkpoints.py \
  --val_json dataset/meta/val.jsonl \
  --save_dir runs/exp_sw \
  --frames -1 --size 224 \
  --use_kpt --fusion concat \
  --use_sliding --win 64 --stride 16
"""
import os, re, json, math, argparse, warnings, shutil, time
from functools import partial
from typing import Optional, List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset_loader import SignDataset, collate_sign, CharTokenizer, VideoCfg
from cvt3d_encoder import CvT3DEncoderMS
from nmt_decoder import NMTDecoder
from facemesh_encoder import FaceMeshEncoder
from dual_encoder import DualEncoder

warnings.filterwarnings("ignore", message=".*nested_tensor.*")
warnings.filterwarnings("ignore", category=UserWarning, module="torchvision.io")

# --------- 배치 인코딩(슬라이딩/일반 공통) ---------
@torch.no_grad()
def _encode_one_with_sliding(enc, video_1: torch.Tensor,
                             kpt_1: torch.Tensor | None,
                             use_kpt: bool, fusion: str,
                             win: int, stride: int) -> tuple[torch.Tensor, torch.Tensor]:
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
    mem_kpm = ~torch.cat(valid_chunks, dim=1)
    return memory, mem_kpm

@torch.no_grad()
def _encode_batch(enc, video: torch.Tensor,
                  kpt: torch.Tensor | None,
                  use_kpt: bool, fusion: str,
                  use_sliding: bool, win: int, stride: int) -> tuple[torch.Tensor, torch.Tensor]:
    B = video.shape[0]
    mem_list, valid_list = [], []
    for i in range(B):
        v1 = video[i:i+1]
        k1 = kpt[i:i+1] if (use_kpt and kpt is not None) else None
        if use_sliding:
            mem, kpm = _encode_one_with_sliding(enc, v1, k1, use_kpt, fusion, win, stride)
        else:
            if use_kpt:
                mem = enc(v1, k1)
            else:
                mem = enc(v1, mode="seq")
            kpm = torch.zeros(1, mem.shape[1], dtype=torch.bool, device=mem.device)
        mem_list.append(mem)
        valid_list.append(~kpm)  # True=valid

    # pad
    B = len(mem_list); D = mem_list[0].shape[2]
    Nmax = max(m.shape[1] for m in mem_list)
    memory = torch.zeros(B, Nmax, D, dtype=mem_list[0].dtype, device=mem_list[0].device)
    mem_kpm = torch.ones(B, Nmax, dtype=torch.bool, device=mem_list[0].device)  # True=pad
    for i, (m, valid) in enumerate(zip(mem_list, valid_list)):
        n = m.shape[1]
        memory[i, :n]  = m.squeeze(0)
        mem_kpm[i, :n] = ~valid.squeeze(0)  # True=pad
    return memory, mem_kpm

# --------- 단일 체크포인트 평가 ---------
def eval_one_ckpt(ckpt_path, val_json, frames, size,
                  batch_size=2, workers=2, device="auto",
                  use_kpt: bool=False, fusion: str="concat",
                  use_sliding: bool=False, win: int=64, stride: int=16):

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    torch.backends.cudnn.benchmark = True

    # tokenizer 복원 또는 jsonl에서 구성
    ckpt = torch.load(ckpt_path, map_location=device)
    if "vocab" in ckpt and ckpt["vocab"]:
        tok = CharTokenizer(["a"])
        tok.itos = list(ckpt["vocab"])
        tok.stoi = {ch:i for i,ch in enumerate(tok.itos)}
    else:
        texts=[]
        with open(val_json,"r",encoding="utf-8") as f:
            for line in f:
                if not line.strip(): continue
                obj = json.loads(line)
                t = (obj.get("text") or "").strip()
                if t: texts.append(t)
        tok = CharTokenizer(texts)

    vcfg = VideoCfg(frames=frames, size=size)
    ds_va = SignDataset(val_json, video_cfg=vcfg, include_kpt=use_kpt, include_morph=False)
    dl_va = DataLoader(ds_va, batch_size=batch_size, shuffle=False,
                       num_workers=workers, pin_memory=True,
                       prefetch_factor=2 if workers>0 else None,
                       persistent_workers=True if workers>0 else False,
                       collate_fn=partial(collate_sign, tokenizer=tok))

    vid_enc = CvT3DEncoderMS(in_ch=3, out_dim=384).to(device)
    if use_kpt:
        kpt_enc = FaceMeshEncoder(points=468, coord_dim=3, out_dim=384, num_layers=2).to(device)
        enc = DualEncoder(vid_enc, kpt_enc, fusion=fusion, out_dim=384).to(device)
        enc_dim = 384
    else:
        enc = vid_enc
        enc_dim = 384

    dec = NMTDecoder(
        vocab=tok.vocab_size, d_model=384, nhead=6, num_layers=4, dim_ff=1536, dropout=0.1,
        max_len=1024, enc_dim=enc_dim,
        pad_id=tok.pad_id, bos_id=tok.bos_id, eos_id=tok.eos_id
    ).to(device)

    if "enc" in ckpt: enc.load_state_dict(ckpt["enc"], strict=False)
    if "dec" in ckpt: dec.load_state_dict(ckpt["dec"], strict=False)

    loss_fn = nn.CrossEntropyLoss(ignore_index=tok.pad_id)
    enc.eval(); dec.eval()

    vsum_loss, vsum_tok = 0.0, 0
    t0 = time.time()
    with torch.no_grad():
        for batch in dl_va:
            if batch is None: continue
            video = batch["video"].to(device)
            y_ids = batch["y_ids"].to(device)
            y_in, y_out = y_ids[:, :-1], y_ids[:, 1:]
            tgt_kpm = (y_in == tok.pad_id)
            ntok = (y_out != tok.pad_id).sum().item()
            if ntok == 0: continue

            kpt = batch.get("kpt")
            if kpt is not None: kpt = kpt.to(device)

            memory, mem_kpm = _encode_batch(
                enc, video, kpt, use_kpt, fusion,
                use_sliding=use_sliding, win=win, stride=stride
            )
            logits = dec(memory, y_in,
                        memory_key_padding_mask=mem_kpm,
                        tgt_key_padding_mask=tgt_kpm)
            loss = loss_fn(logits.reshape(-1, tok.vocab_size), y_out.reshape(-1))
            vsum_loss += loss.item() * ntok
            vsum_tok  += ntok

    va_loss = vsum_loss / max(1, vsum_tok)
    va_ppl  = math.exp(max(va_loss, 1e-12))
    elapsed = time.time() - t0
    return va_loss, va_ppl, elapsed

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val_json", required=True)
    ap.add_argument("--save_dir", required=True)
    ap.add_argument("--frames", type=int, default=-1)
    ap.add_argument("--size",   type=int, default=224)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--workers",    type=int, default=2)
    ap.add_argument("--device",     type=str, default="auto")
    ap.add_argument("--use_kpt", action="store_true")
    ap.add_argument("--fusion", type=str, default="concat", choices=["concat","proj"])

    # ★ 슬라이딩 윈도우
    ap.add_argument("--use_sliding", action="store_true")
    ap.add_argument("--win", type=int, default=64)
    ap.add_argument("--stride", type=int, default=16)

    args = ap.parse_args()

    pat = re.compile(r"^ckpt_ep(\d+)\.pt$")
    ckpts = []
    for fn in os.listdir(args.save_dir):
        m = pat.match(fn)
        if m:
            ckpts.append((int(m.group(1)), os.path.join(args.save_dir, fn)))
    ckpts.sort()

    if not ckpts:
        print("[ERR] No ckpt_epXXX.pt found in", args.save_dir)
        return

    metrics = []
    best_loss, best_ep, best_path = float("inf"), -1, None

    for ep, path in ckpts:
        print(f"[EVAL] epoch={ep:03d} ckpt={os.path.basename(path)} ...")
        va_loss, va_ppl, sec = eval_one_ckpt(
            path, args.val_json, args.frames, args.size,
            batch_size=args.batch_size, workers=args.workers, device=args.device,
            use_kpt=args.use_kpt, fusion=args.fusion,
            use_sliding=args.use_sliding, win=args.win, stride=args.stride
        )
        print(f"       val_loss={va_loss:.4f} ppl={va_ppl:.2f} ({sec/60:.1f} min)")
        metrics.append((ep, va_loss, va_ppl))
        if va_loss < best_loss:
            best_loss, best_ep, best_path = va_loss, ep, path

    if best_path:
        dst = os.path.join(args.save_dir, "ckpt_best.pt")
        shutil.copyfile(best_path, dst)
        print(f"[SAVE] BEST ep={best_ep:03d} (val_loss={best_loss:.4f}) -> {dst}")

    csv_path = os.path.join(args.save_dir, "metrics.csv")
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("epoch,val_loss,val_ppl\n")
        for ep, l, p in metrics:
            f.write(f"{ep},{l:.6f},{p:.4f}\n")
    print(f"[SAVE] {csv_path}")

    # 그래프 저장
    eps  = [ep for ep,_,_ in metrics]
    vls  = [l for _,l,_ in metrics]
    vpps = [p for *_,p in metrics]

    import matplotlib.pyplot as plt
    plt.figure(); plt.plot(eps, vls, marker="o", label="val loss")
    if best_ep != -1:
        plt.scatter([best_ep],[best_loss], marker="*", s=200, label=f"best@{best_ep}")
    plt.xlabel("epoch"); plt.ylabel("loss"); plt.title("Validation Loss")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(args.save_dir, "loss_curve.png")); plt.close()

    plt.figure(); plt.plot(eps, vpps, marker="o", label="val ppl")
    plt.xlabel("epoch"); plt.ylabel("perplexity"); plt.title("Validation Perplexity")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(args.save_dir, "ppl_curve.png")); plt.close()
    print(f"[SAVE] loss_curve.png / ppl_curve.png in {args.save_dir}")
    print("[DONE]")

if __name__ == "__main__":
    main()
