# -*- coding: utf-8 -*-
"""
NMT Transformer Decoder for Sign -> Korean (PyTorch)
- 학습 : forward(memory, y_in)  # teacher forcing
- 추론 : generate_greedy(...) / generate_beam(...)
"""

from __future__ import annotations
from typing import Optional, Tuple, List
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---- Positional Encoding (learnable embedding) ----
class PositionalEmbedding(nn.Module):
    def __init__(self, max_len: int, d_model: int):
        super().__init__()
        self.pos = nn.Embedding(max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, d]
        B, L, d = x.shape
        idx = torch.arange(L, device=x.device).unsqueeze(0).expand(B, L)
        return x + self.pos(idx)


# ---- NMT Decoder ----
class NMTDecoder(nn.Module):
    """
    Transformer Decoder (causal) + final linear to vocab
    - vocab: 어휘 크기
    - d_model: 디코더 숨김 차원
    - enc_dim: 인코더 출력 차원(D_enc). 다르면 내부에서 proj_enc로 맞춤
    """
    def __init__(
        self,
        vocab: int,
        d_model: int = 384,
        nhead: int = 6,
        num_layers: int = 4,
        dim_ff: int = 1536,
        dropout: float = 0.1,
        max_len: int = 1024,
        enc_dim: Optional[int] = None,
        pad_id: int = 0,
        bos_id: int = 1,
        eos_id: int = 2,
    ):
        super().__init__()
        self.vocab = vocab
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.d_model = d_model

        self.tok_emb = nn.Embedding(vocab, d_model)
        self.pos_emb = PositionalEmbedding(max_len=max_len, d_model=d_model)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True, norm_first=True
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers)
        self.out = nn.Linear(d_model, vocab)

        # 인코더 차원과 디코더 차원이 다르면 프로젝션
        self.enc_proj = None
        if enc_dim is not None and enc_dim != d_model:
            self.enc_proj = nn.Linear(enc_dim, d_model)

    # ---- 마스크 유틸 ----
    @staticmethod
    def causal_mask(L: int, device: torch.device) -> torch.Tensor:
        # True: mask 위치
        return torch.triu(torch.ones(L, L, device=device, dtype=torch.bool), diagonal=1)

    @staticmethod
    def key_padding_mask(ids: torch.Tensor, pad_id: int) -> torch.Tensor:
        # True: pad 위치
        return (ids == pad_id)

    def forward(
        self,
        memory: torch.Tensor,     # [B, N, D_enc] (3D-CvT 시퀀스 출력)
        y_in: torch.Tensor,       # [B, L] (교사강요 입력: <bos> ... <eos-1>)
        memory_key_padding_mask: Optional[torch.Tensor] = None,  # [B, N] (True=mask)
    ) -> torch.Tensor:
        """
        반환: 로짓 [B, L, V]
        """
        B, L = y_in.shape
        dev = y_in.device

        # 1) 인코더 차원 정렬
        mem = memory
        if self.enc_proj is not None:
            mem = self.enc_proj(mem)  # [B, N, d_model]

        # 2) 디코더 입력 임베딩 + 위치
        tgt = self.tok_emb(y_in)      # [B, L, d]
        tgt = self.pos_emb(tgt)

        # 3) 마스크
        tgt_mask = self.causal_mask(L, dev)                   # [L, L]
        tgt_key_padding = self.key_padding_mask(y_in, self.pad_id)  # [B, L]

        # 4) Transformer 디코더
        z = self.decoder(
            tgt=tgt,
            memory=mem,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding,
            memory_key_padding_mask=memory_key_padding_mask,
        )  # [B, L, d]

        # 5) 로짓
        logits = self.out(z)  # [B, L, V]
        return logits

    # ---- Greedy decoding ----
    @torch.no_grad()
    def generate_greedy(
        self,
        memory: torch.Tensor,                # [B, N, D_enc]
        max_len: int = 128,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        반환: y_ids [B, L] (BOS 포함, EOS에서 멈춤; L<=max_len)
        """
        B = memory.size(0)
        dev = memory.device

        mem = memory
        if self.enc_proj is not None:
            mem = self.enc_proj(mem)

        # 초기 토큰: BOS
        y = torch.full((B, 1), self.bos_id, dtype=torch.long, device=dev)

        for _ in range(max_len - 1):
            tgt = self.pos_emb(self.tok_emb(y))  # [B, L, d]
            L = y.size(1)
            logits = self.decoder(
                tgt=tgt,
                memory=mem,
                tgt_mask=self.causal_mask(L, dev),
                tgt_key_padding_mask=self.key_padding_mask(y, self.pad_id),
                memory_key_padding_mask=memory_key_padding_mask,
            )
            logits = self.out(logits[:, -1:, :])  # 마지막 스텝만
            next_id = torch.argmax(logits, dim=-1)  # [B,1]
            y = torch.cat([y, next_id], dim=1)

            # EOS 전원 도착 시 조기 종료
            if torch.all(next_id.squeeze(1) == self.eos_id):
                break

        return y

    # ---- Beam search decoding ----
    @torch.no_grad()
    def generate_beam(
        self,
        memory: torch.Tensor,                 # [B, N, D_enc]
        beam_size: int = 4,
        max_len: int = 128,
        length_penalty: float = 1.0,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        단순 배치=1용 빔서치(필요 시 배치 확장 가능)
        반환: best_ids [1, L]
        """
        assert memory.size(0) == 1, "현재 예시는 B=1 가정. 배치 빔은 확장 구현 필요."

        dev = memory.device
        mem = memory
        if self.enc_proj is not None:
            mem = self.enc_proj(mem)

        beams = [(torch.tensor([[self.bos_id]], device=dev, dtype=torch.long), 0.0)]  # (ids, logprob)
        finished: List[Tuple[torch.Tensor, float]] = []

        for _ in range(max_len - 1):
            new_beams: List[Tuple[torch.Tensor, float]] = []
            for ids, logp in beams:
                if ids[0, -1].item() == self.eos_id:
                    finished.append((ids, logp))
                    continue

                tgt = self.pos_emb(self.tok_emb(ids))
                L = ids.size(1)
                logits = self.decoder(
                    tgt=tgt,
                    memory=mem,
                    tgt_mask=self.causal_mask(L, dev),
                    tgt_key_padding_mask=self.key_padding_mask(ids, self.pad_id),
                    memory_key_padding_mask=memory_key_padding_mask,
                )
                logits = self.out(logits[:, -1, :])  # [1, V]
                log_probs = F.log_softmax(logits, dim=-1).squeeze(0)  # [V]

                topk_logp, topk_ids = torch.topk(log_probs, beam_size)
                for lp, tid in zip(topk_logp.tolist(), topk_ids.tolist()):
                    new_ids = torch.cat([ids, torch.tensor([[tid]], device=dev)], dim=1)
                    new_beams.append((new_ids, logp + lp))

            # 길이정규화 없이 상위 beam_size 유지
            new_beams.sort(key=lambda x: x[1], reverse=True)
            beams = new_beams[:beam_size]

            # 모두 EOS면 종료
            if all(b[0][0, -1].item() == self.eos_id for b in beams) and len(finished) == 0:
                finished = beams
                break

        candidates = finished if finished else beams
        # 길이 보정
        def score_fn(pair):
            ids, lp = pair
            L = ids.size(1)
            denom = (L ** length_penalty) if length_penalty != 1.0 else L
            return lp / max(1.0, denom)

        best = max(candidates, key=score_fn)
        return best[0]  # [1, L]
