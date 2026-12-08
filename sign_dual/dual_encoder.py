# -*- coding: utf-8 -*-
"""
dual_encoder.py
- CvT3DEncoderMS(비디오) + FaceMeshEncoder(키포인트)를 결합
- 출력: memory [B, N_v + T_k, D]
"""
from __future__ import annotations
from typing import Optional
import torch
import torch.nn as nn

class DualEncoder(nn.Module):
    def __init__(self, video_encoder: nn.Module, kpt_encoder: nn.Module,
                 fusion: str = "concat", out_dim: int = 384):
        super().__init__()
        assert fusion in ("concat", "proj"), "fusion must be concat|proj"
        self.vid_enc = video_encoder
        self.kpt_enc = kpt_encoder
        self.fusion = fusion
        self.out_dim = out_dim
        self.post = nn.Identity()
        if fusion == "proj":
            self.post = nn.Linear(out_dim, out_dim, bias=False)

    @torch.no_grad()
    def encode_video(self, video: torch.Tensor) -> torch.Tensor:
        # video: [B,3,T,H,W] -> [B,N_v,D]
        return self.vid_enc(video, mode="seq")

    @torch.no_grad()
    def encode_kpt(self, kpt: torch.Tensor) -> torch.Tensor:
        # kpt: [B,T,P,C] -> [B,T,D]
        return self.kpt_enc(kpt)

    def forward(self, video: torch.Tensor, kpt: Optional[torch.Tensor] = None) -> torch.Tensor:
        mv = self.vid_enc(video, mode="seq")   # [B,Nv,D]
        if kpt is None:
            return self.post(mv)
        mk = self.kpt_enc(kpt)                 # [B,Tk,D]
        mem = torch.cat([mv, mk], dim=1)       # [B, Nv+Tk, D]
        mem = self.post(mem)
        return mem
