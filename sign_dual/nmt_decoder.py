# -*- coding: utf-8 -*-
"""
nmt_decoder.py
- Transformer 디코더
- memory_key_padding_mask / tgt_key_padding_mask 지원
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

def generate_square_subsequent_mask(sz: int, device: torch.device) -> torch.Tensor:
    # [sz, sz] 상삼각 가려주는 -inf 마스크
    return torch.triu(torch.full((sz, sz), float("-inf"), device=device), diagonal=1)

class NMTDecoder(nn.Module):
    def __init__(
        self,
        vocab: int,
        d_model: int = 384,
        nhead: int = 6,
        num_layers: int = 4,
        dim_ff: int = 1536,
        dropout: float = 0.1,
        max_len: int = 1024,
        enc_dim: int = 384,
        pad_id: int = 0,
        bos_id: int = 1,
        eos_id: int = 2,
    ):
        super().__init__()
        self.vocab = vocab
        self.d_model = d_model
        self.max_len = max_len
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.eos_id = eos_id

        self.tok_emb = nn.Embedding(vocab, d_model, padding_idx=pad_id)
        self.pos_emb = nn.Embedding(max_len, d_model)

        self.enc_proj = nn.Identity() if enc_dim == d_model else nn.Linear(enc_dim, d_model, bias=False)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=dim_ff, dropout=dropout,
            batch_first=True, norm_first=True, activation="gelu"
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers)
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)

        self._reset()

    def _reset(self):
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)
        if isinstance(self.enc_proj, nn.Linear):
            nn.init.kaiming_normal_(self.enc_proj.weight, nonlinearity="linear")
        nn.init.zeros_(self.head.weight)

    def forward(
        self,
        memory: torch.Tensor,               # [B, N, enc_dim]
        y_in: torch.Tensor,                 # [B, L]
        *,
        memory_key_padding_mask: torch.Tensor | None = None,   # [B, N] True=패딩
        tgt_key_padding_mask: torch.Tensor | None = None       # [B, L] True=패딩
    ) -> torch.Tensor:
        """
        반환: logits [B, L, vocab]
        """
        B, L = y_in.shape
        device = y_in.device

        # 1) 임베딩 + 위치
        pos_idx = torch.arange(L, device=device).unsqueeze(0).expand(B, L)
        x = self.tok_emb(y_in) + self.pos_emb(pos_idx)   # [B,L,D]

        # 2) 인코더 메모리 차원 정렬
        mem = self.enc_proj(memory)                      # [B,N,D]

        # 3) causal mask (decoder self-attn)
        causal = generate_square_subsequent_mask(L, device=device)  # [L,L]

        # 4) TransformerDecoder
        h = self.decoder(
            tgt=x, memory=mem,
            tgt_mask=causal,
            tgt_key_padding_mask=tgt_key_padding_mask,                 # True=pad
            memory_key_padding_mask=memory_key_padding_mask            # True=pad
        )                                                              # [B,L,D]

        h = self.ln(h)
        logits = self.head(h)                                          # [B,L,V]
        return logits
