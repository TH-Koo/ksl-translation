# -*- coding: utf-8 -*-
"""
facemesh_encoder.py
- FaceMesh/Keypoint 시퀀스를 임베딩하여 [B, T, D] 출력
- 입력: kpt: [B, T, P, C]  (P=468, C=2|3; 값 범위 [0,1] 가정)
- 선택: temporal transformer로 프레임간 문맥 인코딩
- 옵션: norm/pos-emb/linear-proj
"""
from __future__ import annotations
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

class FaceMeshEncoder(nn.Module):
    """
    프레임별 landmark를 임베딩하고(Linear), temporal Transformer로 인코딩.
    출력: [B, T, D]
    """
    def __init__(
        self,
        points: int = 468,
        coord_dim: int = 3,      # (x,y,z) 또는 (x,y)
        out_dim: int = 384,
        nhead: int = 6,
        num_layers: int = 2,
        ff_mult: int = 4,
        dropout: float = 0.1,
        use_pos_emb: bool = True,
        normalize_input: bool = True,
    ):
        super().__init__()
        self.points = points
        self.coord_dim = coord_dim
        self.in_dim = points * coord_dim
        self.out_dim = out_dim
        self.normalize_input = normalize_input
        self.use_pos_emb = use_pos_emb

        self.proj = nn.Linear(self.in_dim, out_dim, bias=False)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=out_dim, nhead=nhead,
            dim_feedforward=out_dim*ff_mult,
            dropout=dropout, batch_first=True, norm_first=True, activation="gelu"
        )
        self.temporal = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        if use_pos_emb:
            self.pos = nn.Parameter(torch.zeros(1, 2048, out_dim)) # max T=2048
            nn.init.trunc_normal_(self.pos, std=0.02)
        else:
            self.register_parameter("pos", None)

        self._reset()

    def _reset(self):
        nn.init.kaiming_normal_(self.proj.weight, nonlinearity="linear")

    def forward(self, kpt: torch.Tensor) -> torch.Tensor:
        """
        kpt: [B, T, P, C]
        반환: [B, T, D]
        """
        B, T, P, C = kpt.shape
        x = kpt
        if self.normalize_input:
            # 좌표 정규화: 평균0, 표준편차 정규화(프레임별)
            mean = x.mean(dim=(2,3), keepdim=True)
            std  = x.std(dim=(2,3), keepdim=True).clamp_min(1e-6)
            x = (x - mean) / std

        x = x.reshape(B, T, P*C)     # [B, T, P*C]
        x = self.proj(x)             # [B, T, D]

        if self.pos is not None:
            pos = self.pos[:, :T, :].to(x.device)
            x = x + pos

        x = self.temporal(x)         # [B, T, D]
        return x



# (옵션) FaceMeshExtractor: 비디오 텐서 -> 랜드마크
# 입력 video: [B,3,T,H,W] float32 (-1~1 또는 0~1 상관X)
# 출력 kpt:   [B,T,468,3]   (없으면 None)
try:
    import mediapipe as mp
    MP_OK = True
except Exception:
    MP_OK = False

class FaceMeshExtractor:
    def __init__(self, max_num_faces=1, static_image_mode=False, refine_landmarks=True):
        if not MP_OK:
            raise RuntimeError("mediapipe가 설치되어 있지 않습니다. pip install mediapipe")
        self.mp = mp.solutions.face_mesh
        self.face_mesh = self.mp.FaceMesh(
            max_num_faces=max_num_faces,
            static_image_mode=static_image_mode,
            refine_landmarks=refine_landmarks
        )

    @torch.no_grad()
    def __call__(self, video: torch.Tensor) -> Optional[torch.Tensor]:
        # video: [B,3,T,H,W] (CPU tensor 권장)
        import numpy as np
        if video.device.type != "cpu":
            video = video.cpu()
        B, C, T, H, W = video.shape
        out = []
        for b in range(B):
            frames = []
            for t in range(T):
                img = video[b, :, t].permute(1,2,0).numpy() # HWC
                img = (img - img.min()) / (img.max()-img.min() + 1e-6)
                img = (img*255).astype("uint8")
                res = self.face_mesh.process(img)
                if not res.multi_face_landmarks:
                    frames.append(torch.zeros(468, 3))
                    continue
                lm = res.multi_face_landmarks[0].landmark[:468]
                arr = np.array([[p.x, p.y, getattr(p, "z", 0.0)] for p in lm], dtype="float32")
                frames.append(torch.from_numpy(arr))
            out.append(torch.stack(frames, dim=0))  # [T,468,3]
        return torch.stack(out, dim=0)  # [B,T,468,3]
