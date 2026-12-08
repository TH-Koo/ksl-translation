# -*- coding: utf-8 -*-
"""
train.py (sliding-window ready + all-frames + padding mask wired)

사용법 예)
python train.py \
  --train_json dataset/meta/train.jsonl \
  --val_json   dataset/meta/val.jsonl \
  --save_dir   runs/exp_sw \
  --epochs 20 --batch_size 2 --frames -1 --size 224 \
  --use_kpt --fusion concat \
  --use_sliding --win 64 --stride 16
"""
import os, json, math, time, argparse, warnings
from functools import partial
from typing import Tuple, Optional, List

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from dataset_loader import SignDataset, collate_sign, CharTokenizer, VideoCfg
from cvt3d_encoder import CvT3DEncoderMS
from nmt_decoder import NMTDecoder
from facemesh_encoder import FaceMeshEncoder
from dual_encoder import DualEncoder

warnings.filterwarnings("ignore", message=".*nested_tensor.*")
warnings.filterwarnings("ignore", category=UserWarning, module="torchvision.io")

# -----------------------
# AMP 유틸 (환경 호환)
# -----------------------
def _make_amp():
    def make_scaler(enabled):
        from torch.cuda.amp import GradScaler as _GS
        return _GS(enabled=enabled)
    def autocast_ctx(enabled):
        from torch.cuda.amp import autocast as _ac
        return _ac(enabled=enabled)
    try:
        from torch.amp import autocast as _ac, GradScaler as _GS
        try:
            _ = _GS(device_type="cuda", enabled=False)
            def make_scaler(enabled): return _GS(device_type="cuda", enabled=enabled)
        except TypeError:
            def make_scaler(enabled): return _GS(enabled=enabled)
        def autocast_ctx(enabled):
            try:    return _ac(device_type="cuda", enabled=enabled)
            except: return _ac(enabled=enabled)
        return make_scaler, autocast_ctx
    except Exception:
        return make_scaler, autocast_ctx

make_scaler, autocast_ctx = _make_amp()

# -----------------------
# 토크나이저 유틸
# -----------------------
def build_tokenizer_from_jsonl(jsonl_path: str) -> CharTokenizer:
    texts = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            obj = json.loads(line)
            t = (obj.get("text") or "").strip()
            if t: texts.append(t)
    return CharTokenizer(texts)

def build_tokenizer_from_itos(itos) -> CharTokenizer:
    tok = CharTokenizer(["a"])
    tok.itos = list(itos); tok.stoi = {ch: i for i, ch in enumerate(tok.itos)}
    return tok

# -----------------------
# 마스크 구성
# -----------------------
def _build_mem_mask_from_valid(valid_list: List[torch.Tensor]) -> torch.Tensor:
    """
    valid_list: 각 샘플의 mem_valid [1, N_i] (True=유효)
    -> 배치 패딩 후 memory_key_padding_mask [B, N_max] (True=pad)
    """
    B = len(valid_list)
    Nmax = max(v.shape[1] for v in valid_list)
    out = torch.ones(B, Nmax, dtype=torch.bool, device=valid_list[0].device)  # True=pad 초기화
    for i, v in enumerate(valid_list):
        n = v.shape[1]
        out[i, :n] = ~v.squeeze(0)
    return out  # True=pad

def _pad_and_stack_mem(mem_list: List[torch.Tensor]) -> torch.Tensor:
    """
    mem_list: 각 샘플 메모리 [1, N_i, D]
    -> [B, N_max, D]
    """
    B = len(mem_list)
    D = mem_list[0].shape[2]
    Nmax = max(m.shape[1] for m in mem_list)
    out = torch.zeros(B, Nmax, D, dtype=mem_list[0].dtype, device=mem_list[0].device)
    for i, m in enumerate(mem_list):
        n = m.shape[1]
        out[i, :n, :] = m.squeeze(0)
    return out

# -----------------------
# 슬라이딩 윈도우 인코딩
# -----------------------
def _encode_one_with_sliding(enc, video_1: torch.Tensor,
                             kpt_1: Optional[torch.Tensor],
                             use_kpt: bool, fusion: str,
                             win: int, stride: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    video_1: [1,3,T,H,W]
    kpt_1:   [1,Tk,P,C] or None   (Tk≈T 권장)
    반환: memory [1, N_total, D], mem_valid [1, N_total](True=유효)
    """
    assert video_1.ndim == 5 and video_1.shape[0] == 1
    device = video_1.device
    T = video_1.shape[2]
    mem_chunks, valid_chunks = [], []

    # 윈도우 시작 인덱스: 0, stride, ...
    t0 = 0
    while t0 < T:
        t1 = min(t0 + win, T)
        v_chunk = video_1[:, :, t0:t1]  # [1,3,t,H,W]
        if use_kpt and (kpt_1 is not None):
            # kpt가 더 짧거나 길 수 있음 → 동일 구간 슬라이스(가능 범위에서)
            Tk = kpt_1.shape[1]
            k0 = min(t0, Tk)
            k1 = min(t1, Tk)
            k_chunk = kpt_1[:, k0:k1] if k1 > k0 else None
            mem = enc(v_chunk, k_chunk)  # DualEncoder: [1, Nw, D]
        else:
            mem = enc(v_chunk)  # The dual encoder can also use video alone.
        Nw = mem.shape[1]

        mem_chunks.append(mem)
        valid_chunks.append(torch.ones(1, Nw, dtype=torch.bool, device=device))  # 윈도우 내 토큰은 모두 유효

        if t1 == T: break
        t0 += stride

    memory = torch.cat(mem_chunks, dim=1)              # [1, sum Nw, D]
    mem_valid = torch.cat(valid_chunks, dim=1)         # [1, sum Nw]
    return memory, mem_valid

def _encode_batch(enc, video: torch.Tensor,
                  kpt: Optional[torch.Tensor],
                  use_kpt: bool, fusion: str,
                  use_sliding: bool, win: int, stride: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    배치 단위 인코딩 + 마스크 구성
    video: [B,3,T,H,W]
    kpt:   [B,Tk,P,C] or None
    반환:
      memory_padded: [B, N_max, D]
      mem_kpm:       [B, N_max] (True=pad)
    """
    B = video.shape[0]
    mem_list, valid_list = [], []
    for i in range(B):
        v1 = video[i:i+1]
        k1 = kpt[i:i+1] if (use_kpt and kpt is not None) else None
        if use_sliding:
            mem, valid = _encode_one_with_sliding(enc, v1, k1, use_kpt, fusion, win, stride)
        else:
            if use_kpt:
                mem = enc(v1, k1)
            else:
                mem = enc(v1, mode="seq")
            valid = torch.ones(1, mem.shape[1], dtype=torch.bool, device=mem.device)
        mem_list.append(mem)
        valid_list.append(valid)

    memory = _pad_and_stack_mem(mem_list)               # [B,Nmax,D]
    mem_kpm = _build_mem_mask_from_valid(valid_list)    # [B,Nmax] True=pad
    return memory, mem_kpm

# -----------------------
# 학습 루틴
# -----------------------
def train(train_json, val_json, save_dir,
          epochs=10, batch_size=2, frames=-1, size=224, lr=2e-4, workers=2,
          eta_print_every=50, resume=None,
          use_kpt: bool=False, compute_kpt_if_missing: bool=False, fusion: str="concat",
          use_sliding: bool=False, win: int=64, stride: int=16):

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")
    if device.type == "cuda":
        print(f"[INFO] CUDA device name: {torch.cuda.get_device_name(0)}")

    # tokenizer (resume 우선)
    ckpt = None
    start_ep = 1
    if resume:
        print(f"[INFO] Resuming from checkpoint: {resume}")
        ckpt = torch.load(resume, map_location=device)
        if "vocab" in ckpt and ckpt["vocab"]:
            tokenizer = build_tokenizer_from_itos(ckpt["vocab"])
            print("[INFO] tokenizer restored from checkpoint")
        else:
            tokenizer = build_tokenizer_from_jsonl(train_json)
            print("[WARN] checkpoint had no vocab; tokenizer rebuilt from jsonl")
        start_ep = int(ckpt.get("epoch", 0)) + 1
        print(f"[INFO] Will start from epoch {start_ep}")
    else:
        tokenizer = build_tokenizer_from_jsonl(train_json)

    vocab_size = tokenizer.vocab_size
    print(f"[INFO] vocab_size={vocab_size} (pad={tokenizer.pad_id}, bos={tokenizer.bos_id}, eos={tokenizer.eos_id})")

    # Dataset / DataLoader
    vcfg = VideoCfg(frames=frames, size=size)
    ds_tr = SignDataset(train_json, video_cfg=vcfg,
                        include_kpt=use_kpt, include_morph=False,
                        compute_kpt_if_missing=compute_kpt_if_missing)
    ds_va = SignDataset(val_json,   video_cfg=vcfg,
                        include_kpt=use_kpt, include_morph=False,
                        compute_kpt_if_missing=False)

    common = dict(
        num_workers=workers, pin_memory=True,
        prefetch_factor=2 if workers > 0 else None,
        persistent_workers=True if workers > 0 else False,
    )
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True,
                       collate_fn=partial(collate_sign, tokenizer=tokenizer), **common)
    dl_va = DataLoader(ds_va, batch_size=batch_size, shuffle=False,
                       collate_fn=partial(collate_sign, tokenizer=tokenizer), **common)

    # Model
    vid_enc = CvT3DEncoderMS(in_ch=3, out_dim=384).to(device)
    if use_kpt:
        kpt_enc = FaceMeshEncoder(points=468, coord_dim=3, out_dim=384, num_layers=2).to(device)
        enc = DualEncoder(vid_enc, kpt_enc, fusion=fusion, out_dim=384).to(device)
        enc_out_dim = 384
    else:
        enc = vid_enc
        enc_out_dim = 384

    dec = NMTDecoder(
        vocab=vocab_size, d_model=384, nhead=6, num_layers=4, dim_ff=1536, dropout=0.1,
        max_len=1024, enc_dim=enc_out_dim,
        pad_id=tokenizer.pad_id, bos_id=tokenizer.bos_id, eos_id=tokenizer.eos_id
    ).to(device)

    opt = optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=lr)
    loss_fn = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id)
    scaler = make_scaler(enabled=(device.type == "cuda"))

    # resume weights
    if ckpt is not None:
        if "enc" in ckpt:
            try: enc.load_state_dict(ckpt["enc"], strict=False)
            except Exception as e: print(f"[WARN] encoder resume load failed: {e}")
        if "dec" in ckpt:
            try: dec.load_state_dict(ckpt["dec"], strict=False)
            except Exception as e: print(f"[WARN] decoder resume load failed: {e}")
        if "opt" in ckpt:
            try: opt.load_state_dict(ckpt["opt"])
            except Exception as e: print(f"[WARN] optimizer state load failed: {e}")

    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump({"itos": tokenizer.itos}, f, ensure_ascii=False, indent=2)

    global_start = time.time()
    for ep in range(start_ep, epochs + 1):
        enc.train(); dec.train()
        sum_loss, sum_tok = 0.0, 0
        epoch_start = time.time()
        print(f"[INFO] Epoch {ep}/{epochs} ...")

        for it, batch in enumerate(dl_tr, 1):
            if batch is None: continue
            video = batch["video"].to(device)                 # [B,3,T,H,W]
            y_ids = batch["y_ids"].to(device)                 # [B,L]
            y_in, y_out = y_ids[:, :-1], y_ids[:, 1:]
            tgt_kpm = (y_in == tokenizer.pad_id)              # [B,L-1]
            ntok = (y_out != tokenizer.pad_id).sum().item()
            if ntok == 0: continue

            # 듀얼 입력
            kpt = batch.get("kpt")
            if kpt is not None: kpt = kpt.to(device)

            opt.zero_grad(set_to_none=True)
            with autocast_ctx(enabled=(device.type == "cuda")):
                # ★ 슬라이딩/일반 공통: 배치별 memory + mask 생성
                memory, mem_kpm = _encode_batch(
                    enc, video, kpt, use_kpt, fusion,
                    use_sliding=use_sliding, win=win, stride=stride
                )
                logits = dec(memory, y_in,
                            memory_key_padding_mask=mem_kpm,
                            tgt_key_padding_mask=tgt_kpm)
                loss = loss_fn(logits.reshape(-1, tokenizer.vocab_size), y_out.reshape(-1))

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            sum_loss += loss.item() * ntok
            sum_tok  += ntok

            if it % 50 == 0:
                ppl = math.exp(max(loss.item(), 1e-12))
                print(f"[TRAIN] ep={ep} it={it:05d} loss={loss.item():.4f} ppl={ppl:.2f}")

        tr_loss = sum_loss / max(1, sum_tok)
        tr_ppl  = math.exp(max(tr_loss, 1e-12))
        print(f"[INFO] Epoch {ep} train_loss={tr_loss:.4f} ppl={tr_ppl:.2f} (time={(time.time()-epoch_start)/60:.1f}m)")

        # Validation
        enc.eval(); dec.eval()
        vsum_loss, vsum_tok = 0.0, 0
        with torch.no_grad():
            for batch in dl_va:
                if batch is None: continue
                video = batch["video"].to(device)
                y_ids = batch["y_ids"].to(device)
                y_in, y_out = y_ids[:, :-1], y_ids[:, 1:]
                tgt_kpm = (y_in == tokenizer.pad_id)
                ntok = (y_out != tokenizer.pad_id).sum().item()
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
                loss = nn.functional.cross_entropy(
                    logits.reshape(-1, tokenizer.vocab_size), y_out.reshape(-1),
                    ignore_index=tokenizer.pad_id
                )
                vsum_loss += loss.item() * ntok
                vsum_tok  += ntok

        va_loss = vsum_loss / max(1, vsum_tok)
        va_ppl  = math.exp(max(va_loss, 1e-12))
        print(f"[EVAL] ep={ep}/{epochs} val_loss={va_loss:.4f} ppl={va_ppl:.2f}")

        # checkpoint 저장
        torch.save({
            "enc": enc.state_dict(), "dec": dec.state_dict(), "opt": opt.state_dict(),
            "epoch": ep, "vocab": tokenizer.itos,
        }, os.path.join(save_dir, f"ckpt_ep{ep:03d}.pt"))

    total_time = time.time() - global_start
    print(f"[INFO] Training done. Total time: {total_time/3600:.2f} hours")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_json", type=str, required=True)
    ap.add_argument("--val_json",   type=str, required=True)
    ap.add_argument("--save_dir",   type=str, required=True)
    ap.add_argument("--epochs",     type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--frames",     type=int, default=-1)   # -1: 전 프레임 사용(로더)
    ap.add_argument("--size",       type=int, default=224)
    ap.add_argument("--lr",         type=float, default=2e-4)
    ap.add_argument("--workers",    type=int, default=2)
    ap.add_argument("--eta_print_every", type=int, default=50)
    ap.add_argument("--resume",     type=str, default=None)

    # 듀얼 인코더 옵션
    ap.add_argument("--use_kpt", action="store_true")
    ap.add_argument("--compute_kpt_if_missing", action="store_true")
    ap.add_argument("--fusion", type=str, default="concat", choices=["concat","proj"])

    # ★ 슬라이딩 윈도우 옵션
    ap.add_argument("--use_sliding", action="store_true", help="슬라이딩 윈도우 인코딩 사용")
    ap.add_argument("--win", type=int, default=64, help="윈도우 길이(프레임)")
    ap.add_argument("--stride", type=int, default=16, help="윈도우 보폭(프레임)")

    args = ap.parse_args()

    train(args.train_json, args.val_json, args.save_dir,
          epochs=args.epochs, batch_size=args.batch_size,
          frames=args.frames, size=args.size, lr=args.lr,
          workers=args.workers, eta_print_every=args.eta_print_every,
          resume=args.resume,
          use_kpt=args.use_kpt, compute_kpt_if_missing=args.compute_kpt_if_missing, fusion=args.fusion,
          use_sliding=args.use_sliding, win=args.win, stride=args.stride)
