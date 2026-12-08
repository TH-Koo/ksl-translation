# -*- coding: utf-8 -*-
"""
train.py
- SignDataset + CvT3DEncoderMS + NMTDecoder 학습 스크립트
- AMP 호환 (torch.amp / torch.cuda.amp 자동 선택)
- Windows 호환(collate_fn=partial), 깨진 영상/빈 배치 스킵
- ▶ 에폭별 소요시간, 에폭 시작 시 총 iteration 수, 실시간 ETA 출력
- ▶ --resume 체크포인트 복원 + strict=False 로 불일치 키 허용
"""

import os, json, math, time, argparse, warnings
from functools import partial
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from dataset_loader import SignDataset, collate_sign, CharTokenizer, VideoCfg
from cvt3d_encoder import CvT3DEncoderMS
from nmt_decoder import NMTDecoder

warnings.filterwarnings("ignore", message=".*nested_tensor.*")
warnings.filterwarnings("ignore", category=UserWarning, module="torchvision.io")

# ---------------------------
# AMP 호환 (torch.amp 우선)
# ---------------------------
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
    # 체크포인트에서 어휘 복구
    tok = CharTokenizer(["a"])  # dummy 생성 후 테이블 교체
    tok.itos = list(itos)
    tok.stoi = {ch: i for i, ch in enumerate(tok.itos)}
    return tok


def train(train_json, val_json, save_dir,
          epochs=10, batch_size=2, frames=16, size=192, lr=2e-4, workers=2,
          eta_print_every=50, resume=None):

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")
    if device.type == "cuda":
        print(f"[INFO] CUDA device name: {torch.cuda.get_device_name(0)}")

    # --- tokenizer 준비 (resume 시 ckpt에서 복원 우선) ---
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

    # --- Dataset / DataLoader ---
    vcfg = VideoCfg(frames=frames, size=size)
    ds_tr = SignDataset(train_json, video_cfg=vcfg, include_morph=False)
    ds_va = SignDataset(val_json,   video_cfg=vcfg, include_morph=False)

    common = dict(
        num_workers=workers, pin_memory=True,
        prefetch_factor=2 if workers > 0 else None,
        persistent_workers=True if workers > 0 else False,
    )
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True,
                       collate_fn=partial(collate_sign, tokenizer=tokenizer), **common)
    dl_va = DataLoader(ds_va, batch_size=batch_size, shuffle=False,
                       collate_fn=partial(collate_sign, tokenizer=tokenizer), **common)

    # --- Model ---
    enc = CvT3DEncoderMS(in_ch=3, out_dim=384).to(device)
    dec = NMTDecoder(
        vocab=vocab_size, d_model=384, nhead=6, num_layers=4, dim_ff=1536, dropout=0.1,
        max_len=1024, enc_dim=enc.out_dim,
        pad_id=tokenizer.pad_id, bos_id=tokenizer.bos_id, eos_id=tokenizer.eos_id
    ).to(device)

    opt = optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=lr)
    loss_fn = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id)
    scaler = make_scaler(enabled=(device.type == "cuda"))

    # --- 체크포인트에서 모델/옵티마이저 복원 (strict=False로 불일치 허용) ---
    if ckpt is not None:
        if "enc" in ckpt:
            missing, unexpected = enc.load_state_dict(ckpt["enc"], strict=False)
            print(f"[WARN] encoder resume: missing={list(missing)}, unexpected={list(unexpected)}")
        if "dec" in ckpt:
            missing, unexpected = dec.load_state_dict(ckpt["dec"], strict=False)
            print(f"[WARN] decoder resume: missing={list(missing)}, unexpected={list(unexpected)}")
        if "opt" in ckpt:
            try:
                opt.load_state_dict(ckpt["opt"])
            except Exception as e:
                print(f"[WARN] optimizer state could not be loaded: {e}")

    os.makedirs(save_dir, exist_ok=True)
    tr_losses, va_losses, tr_ppls, va_ppls = [], [], [], []

    # === 전체 학습 타이머 ===
    global_start = time.time()

    # --------- 메인 루프 (resume 고려) ---------
    for ep in range(start_ep, epochs + 1):
        enc.train(); dec.train()
        sum_loss, sum_tok = 0.0, 0

        # 에폭 타이머 & 예정 it 출력
        epoch_start = time.time()
        planned_it = len(dl_tr)
        print(f"[INFO] Epoch {ep}/{epochs} 시작 - 예정 iterations: {planned_it}")

        # (ETA 계산용) 스텝 타임 누적
        step_times = []

        for it, batch in enumerate(dl_tr, 1):
            step_t0 = time.time()

            if batch is None:
                continue

            video = batch["video"].to(device)     # [B,3,T,H,W]
            y_ids = batch["y_ids"].to(device)     # [B,L]
            y_in, y_out = y_ids[:, :-1], y_ids[:, 1:]

            ntok = (y_out != tokenizer.pad_id).sum().item()
            if ntok == 0:
                continue

            opt.zero_grad(set_to_none=True)
            with autocast_ctx(enabled=(device.type == "cuda")):
                memory = enc(video, mode="seq")
                logits = dec(memory, y_in)     # [B,L-1,V]
                loss = loss_fn(logits.reshape(-1, vocab_size), y_out.reshape(-1))

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            sum_loss += loss.item() * ntok
            sum_tok  += ntok

            # --- 스텝 시간 기록 ---
            step_times.append(time.time() - step_t0)

            # --- 주기적으로 ETA/속도 출력 ---
            if it % eta_print_every == 0:
                recent = step_times[-100:] if len(step_times) > 100 else step_times
                avg_step = sum(recent) / max(1, len(recent))
                remaining_it_epoch = max(planned_it - it, 0)
                eta_epoch_sec = remaining_it_epoch * avg_step
                remaining_epochs = max(epochs - ep, 0)
                eta_total_sec = eta_epoch_sec + remaining_epochs * planned_it * avg_step
                ppl = math.exp(max(loss.item(), 1e-12))
                print(
                    f"[TRAIN] ep={ep} it={it:05d} loss={loss.item():.4f} ppl={ppl:.2f} | "
                    f"avg_step={avg_step:.2f}s ETA(ep)={eta_epoch_sec/60:.1f}m ETA(total)={eta_total_sec/3600:.2f}h"
                )

        # --- Epoch 요약 ---
        tr_loss = sum_loss / max(1, sum_tok)
        tr_ppl  = math.exp(max(tr_loss, 1e-12))
        tr_losses.append(tr_loss); tr_ppls.append(tr_ppl)

        epoch_time = time.time() - epoch_start
        print(f"[INFO] Epoch {ep} finished in {epoch_time/60:.1f} minutes | train_loss={tr_loss:.4f} ppl={tr_ppl:.2f}")

        # ---- Validation ----
        enc.eval(); dec.eval()
        vsum_loss, vsum_tok = 0.0, 0
        with torch.no_grad():
            for batch in dl_va:
                if batch is None:
                    continue
                video = batch["video"].to(device)
                y_ids = batch["y_ids"].to(device)
                y_in, y_out = y_ids[:, :-1], y_ids[:, 1:]
                ntok = (y_out != tokenizer.pad_id).sum().item()
                if ntok == 0:
                    continue
                with autocast_ctx(enabled=(device.type == "cuda")):
                    memory = enc(video, mode="seq")
                    logits = dec(memory, y_in)
                    loss = loss_fn(logits.reshape(-1, vocab_size), y_out.reshape(-1))
                vsum_loss += loss.item() * ntok
                vsum_tok  += ntok

        va_loss = vsum_loss / max(1, vsum_tok)
        va_ppl  = math.exp(max(va_loss, 1e-12))
        va_losses.append(va_loss); va_ppls.append(va_ppl)
        print(f"[EVAL] ep={ep}/{epochs} val_loss={va_loss:.4f} ppl={va_ppl:.2f}")

        # --- 체크포인트 저장 ---
        torch.save({
            "enc": enc.state_dict(), "dec": dec.state_dict(), "opt": opt.state_dict(),
            "epoch": ep, "vocab": tokenizer.itos,
        }, os.path.join(save_dir, f"ckpt_ep{ep:03d}.pt"))

        # --- 남은 총 ETA 안내(에폭 끝 기준) ---
        avg_step_epoch = (sum(step_times) / len(step_times)) if step_times else (epoch_time / max(1, planned_it))
        remaining_epochs = max(epochs - ep, 0)
        total_eta_sec = remaining_epochs * planned_it * avg_step_epoch
        print(f"[INFO] Remaining ETA ≈ {total_eta_sec/3600:.2f} hours (based on last epoch speed)")

    total_time = time.time() - global_start
    print(f"[INFO] Training done. Total time: {total_time/3600:.2f} hours")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_json", type=str, required=True)
    ap.add_argument("--val_json",   type=str, required=True)
    ap.add_argument("--save_dir",   type=str, required=True)
    ap.add_argument("--epochs",     type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--frames",     type=int, default=16)
    ap.add_argument("--size",       type=int, default=192)
    ap.add_argument("--lr",         type=float, default=2e-4)
    ap.add_argument("--workers",    type=int, default=2)
    ap.add_argument("--eta_print_every", type=int, default=50)
    ap.add_argument("--resume",     type=str, default=None, help="path to checkpoint (.pt) to resume")
    args = ap.parse_args()

    train(args.train_json, args.val_json, args.save_dir,
          epochs=args.epochs, batch_size=args.batch_size,
          frames=args.frames, size=args.size, lr=args.lr,
          workers=args.workers, eta_print_every=args.eta_print_every,
          resume=args.resume)
