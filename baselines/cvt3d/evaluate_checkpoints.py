# -*- coding: utf-8 -*-
"""
모든 ckpt_epXXX.pt를 검증해 best를 선정하고,
metrics.csv / loss_curve.png / ppl_curve.png를 생성합니다.
- 기존 코드베이스(dataset_loader, cvt3d_encoder, nmt_decoder)를 그대로 사용
- 로드시 strict=False로 불일치 키 허용
"""

import os, re, json, math, argparse, warnings, shutil, time
from functools import partial

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from dataset_loader import SignDataset, collate_sign, CharTokenizer, VideoCfg
from cvt3d_encoder import CvT3DEncoderMS
from nmt_decoder import NMTDecoder

warnings.filterwarnings("ignore", message=".*nested_tensor.*")
warnings.filterwarnings("ignore", category=UserWarning, module="torchvision.io")

def eval_one_ckpt(ckpt_path, val_json, frames, size, batch_size=2, workers=2, device="auto"):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    torch.backends.cudnn.benchmark = True

    # 토크나이저 복원 (ckpt 우선, 없으면 jsonl에서)
    ckpt = torch.load(ckpt_path, map_location=device)
    if "vocab" in ckpt and ckpt["vocab"]:
        tok = CharTokenizer(["a"])
        tok.itos = list(ckpt["vocab"])
        tok.stoi = {ch:i for i,ch in enumerate(tok.itos)}
    else:
        # val_json에서 재구성(안전장치)
        texts = []
        with open(val_json, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip(): continue
                obj = json.loads(line)
                t = (obj.get("text") or "").strip()
                if t: texts.append(t)
        tok = CharTokenizer(texts)

    # 데이터로더
    vcfg = VideoCfg(frames=frames, size=size)
    ds_va = SignDataset(val_json, video_cfg=vcfg, include_morph=False)
    dl_va = DataLoader(
        ds_va, batch_size=batch_size, shuffle=False,
        num_workers=workers, pin_memory=True,
        prefetch_factor=2 if workers>0 else None,
        persistent_workers=True if workers>0 else False,
        collate_fn=partial(collate_sign, tokenizer=tok)
    )

    # 모델
    enc = CvT3DEncoderMS(in_ch=3, out_dim=384).to(device)
    dec = NMTDecoder(
        vocab=tok.vocab_size, d_model=384, nhead=6, num_layers=4, dim_ff=1536, dropout=0.1,
        max_len=1024, enc_dim=enc.out_dim,
        pad_id=tok.pad_id, bos_id=tok.bos_id, eos_id=tok.eos_id
    ).to(device)

    # 로드 (불일치 키 허용)
    if "enc" in ckpt:
        enc.load_state_dict(ckpt["enc"], strict=False)
    if "dec" in ckpt:
        dec.load_state_dict(ckpt["dec"], strict=False)

    loss_fn = nn.CrossEntropyLoss(ignore_index=tok.pad_id)
    enc.eval(); dec.eval()

    vsum_loss, vsum_tok = 0.0, 0
    t0 = time.time()
    with torch.no_grad():
        for batch in dl_va:
            if batch is None:
                continue
            video = batch["video"].to(device)
            y_ids = batch["y_ids"].to(device)
            y_in, y_out = y_ids[:, :-1], y_ids[:, 1:]
            ntok = (y_out != tok.pad_id).sum().item()
            if ntok == 0: continue

            memory = enc(video, mode="seq")
            logits = dec(memory, y_in)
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
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--size",   type=int, default=192)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--workers",    type=int, default=2)
    ap.add_argument("--device",     type=str, default="auto")
    args = ap.parse_args()

    # ckpt 리스트 수집
    pat = re.compile(r"^ckpt_ep(\d+)\.pt$")
    ckpts = []
    for fn in os.listdir(args.save_dir):
        m = pat.match(fn)
        if m:
            ckpts.append((int(m.group(1)), os.path.join(args.save_dir, fn)))
    ckpts.sort()  # epoch 순

    if not ckpts:
        print("[ERR] No ckpt_epXXX.pt found in", args.save_dir)
        return

    metrics = []
    best_loss, best_ep, best_path = float("inf"), -1, None

    for ep, path in ckpts:
        print(f"[EVAL] epoch={ep:03d} ckpt={os.path.basename(path)} ...")
        va_loss, va_ppl, sec = eval_one_ckpt(
            path, args.val_json, args.frames, args.size,
            batch_size=args.batch_size, workers=args.workers, device=args.device
        )
        print(f"       val_loss={va_loss:.4f} ppl={va_ppl:.2f} ({sec/60:.1f} min)")
        metrics.append((ep, va_loss, va_ppl))
        if va_loss < best_loss:
            best_loss, best_ep, best_path = va_loss, ep, path

    # ckpt_best.pt 저장(복사)
    if best_path:
        dst = os.path.join(args.save_dir, "ckpt_best.pt")
        shutil.copyfile(best_path, dst)
        print(f"[SAVE] BEST ep={best_ep:03d} (val_loss={best_loss:.4f}) -> {dst}")

    # metrics.csv 저장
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

    plt.figure()
    plt.plot(eps, vls, marker="o", label="val loss")
    if best_ep != -1:
        plt.scatter([best_ep],[best_loss], marker="*", s=200, label=f"best@{best_ep}")
    plt.xlabel("epoch"); plt.ylabel("loss"); plt.title("Validation Loss")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(args.save_dir, "loss_curve.png"))
    plt.close()

    plt.figure()
    plt.plot(eps, vpps, marker="o", label="val ppl")
    plt.xlabel("epoch"); plt.ylabel("perplexity"); plt.title("Validation Perplexity")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(args.save_dir, "ppl_curve.png"))
    plt.close()

    print(f"[SAVE] loss_curve.png / ppl_curve.png in {args.save_dir}")
    print("[DONE]")


if __name__ == "__main__":
    main()
