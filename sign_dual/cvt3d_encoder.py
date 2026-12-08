# -*- coding: utf-8 -*-
"""
cvt3d_encoder.py
- 3D Conv → (Conv)Transformer 인코더로 비디오를 시퀀스 임베딩으로 변환
- train.py / nmt_decoder.py 와 연동: CvT3DEncoderMS.forward(..., mode="seq") -> [B, N, D]
- 디바이스 정합(device alignment) 보강: pos/cls 등 고정 텐서를 입력과 같은 장치로 이동

입력:  x: [B, 3, T, H, W]
출력:  memory: [B, N, D]   (N = 축약된 T*H*W 토큰 수)
기본 out_dim(D) = 384
"""

from __future__ import annotations
import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv3x3x3(in_c, out_c, s=(1, 2, 2)):
    # 시간축은 보존(=1) 또는 2로 줄이고, 공간축은 2로 줄이는 기본 블록
    return nn.Conv3d(in_c, out_c, kernel_size=3, stride=s, padding=1, bias=False)


class PatchEmbed3D(nn.Module):
    """
    간단한 3D 패치 임베더 (Conv3d 다운샘플)
    """
    def __init__(self, in_c=3, embed_c=128):
        super().__init__()
        self.conv1 = _conv3x3x3(in_c, 64,  s=(1, 2, 2))   # [T, H/2,  W/2]
        self.bn1   = nn.BatchNorm3d(64)
        self.conv2 = _conv3x3x3(64, embed_c, s=(2, 2, 2)) # [T/2, H/4, W/4]
        self.bn2   = nn.BatchNorm3d(embed_c)
        self.act   = nn.ReLU(inplace=True)

    def forward(self, x):  # x: [B,3,T,H,W]
        x = self.act(self.bn1(self.conv1(x)))
        x = self.act(self.bn2(self.conv2(x)))
        return x  # [B, C, T', H', W']


class Stage3D(nn.Module):
    """
    시퀀스 변환 + Transformer 인코더 스테이지
    - x_map: [B,C,T,H,W] → flatten → [B,N,C] → pos add → Transformer
    - 첫 입력으로 위치 임베딩의 길이를 정하고, 다른 길이에는 보간하여 사용
    """
    def __init__(self, dim: int, nhead: int, num_layers: int, ff: int, dropout: float):
        super().__init__()
        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=nhead, dim_feedforward=ff,
            dropout=dropout, batch_first=True, norm_first=True,
            activation="gelu"
        )
        self.blocks = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        self.pos = nn.Parameter(torch.empty(1, 0, dim))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        saved = state_dict.get(prefix + "pos")
        if (saved is not None and saved.ndim == 3 and saved.shape[0] == 1
                and saved.shape[2] == self.pos.shape[2] and saved.shape != self.pos.shape):
            with torch.no_grad():
                self.pos.set_(self.pos.new_empty(saved.shape))
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def forward(self, x_map: torch.Tensor):
        # x_map: [B,C,T,H,W]
        B, C, T, H, W = x_map.shape
        x_seq = x_map.flatten(2).transpose(1, 2)  # [B,N,C], N=T*H*W

        num_tokens = x_seq.shape[1]
        if self.pos.shape[1] == 0:
            with torch.no_grad():
                initial = self.pos.new_empty((1, num_tokens, C))
                nn.init.trunc_normal_(initial, std=0.02)
                self.pos.set_(initial)

        pos = self.pos
        if pos.shape[1] != num_tokens:
            pos = F.interpolate(pos.transpose(1, 2), size=num_tokens, mode="linear",
                                align_corners=False).transpose(1, 2)
        x_seq = x_seq + pos.to(dtype=x_seq.dtype)

        # Transformer
        x_seq = self.blocks(x_seq)  # [B,N,C]
        x_map = x_seq.transpose(1, 2).reshape(B, C, T, H, W)
        return x_map, x_seq, (T, H, W)


class CvT3DEncoderMS(nn.Module):
    """
    3D-CvT 스타일의 멀티스테이지 인코더(간이 구현)
    - PatchEmbed3D → Stage3D(=Transformer) x 2
    - 최종 시퀀스 임베딩 출력 [B,N,D]
    """
    def __init__(self,
                 in_ch: int = 3,
                 out_dim: int = 384,
                 d_stage1: int = 192,
                 d_stage2: int = 384,
                 nhead1: int = 6,
                 nhead2: int = 6,
                 layers1: int = 2,
                 layers2: int = 4,
                 ff_mult: int = 4,
                 dropout: float = 0.1):
        super().__init__()
        self.out_dim = out_dim

        # 3D 패치 임베딩(Conv)로 초기 다운샘플
        self.patch = PatchEmbed3D(in_c=in_ch, embed_c=d_stage1)

        # 스테이지1: 차원 유지
        self.stage1 = Stage3D(
            dim=d_stage1,
            nhead=nhead1,
            num_layers=layers1,
            ff=d_stage1 * ff_mult,
            dropout=dropout
        )

        # 다운샘플(공간/시간 축 추가 축약) + 채널확대
        self.down = nn.Sequential(
            _conv3x3x3(d_stage1, d_stage2, s=(2, 2, 2)),  # [T/4, H/8, W/8] → [T/8, H/16, W/16]
            nn.BatchNorm3d(d_stage2),
            nn.ReLU(inplace=True)
        )

        # 스테이지2: 최종 차원(out_dim)으로 투영
        self.proj = nn.Conv3d(d_stage2, out_dim, kernel_size=1, bias=False)
        self.bn_p = nn.BatchNorm3d(out_dim)

        self.stage2 = Stage3D(
            dim=out_dim,
            nhead=nhead2,
            num_layers=layers2,
            ff=out_dim * ff_mult,
            dropout=dropout
        )

    def forward(self, x: torch.Tensor, mode: str = "seq"):
        """
        x: [B,3,T,H,W]
        mode:
          - "seq": [B,N,D] (디코더로 넘길 메모리)
          - "map": [B,D,T',H',W']
        """
        # 3D 패치 임베딩
        x = self.patch(x)                          # [B,d1,T1,H1,W1]

        # Stage 1
        x, _, _ = self.stage1(x)                   # [B,d1,T1,H1,W1]

        # Down + proj
        x = self.down(x)                           # [B,d2,T2,H2,W2]
        x = self.bn_p(self.proj(x))                # [B,D,T2,H2,W2]

        # Stage 2 (최종)
        x, x_seq, _ = self.stage2(x)               # x_seq: [B,N,D]

        if mode == "map":
            return x
        return x_seq  # [B,N,D]
