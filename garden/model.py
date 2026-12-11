"""OpenAI CLIP visual encoder and the bias-free GARDEN classifier."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CLIPWithHead(nn.Module):
    """Adapt the final visual block, post-layer norm, projection, and head."""

    def __init__(self, num_classes: int, device: str) -> None:
        super().__init__()
        try:
            import clip
        except ImportError as exc:
            raise ImportError("Install the OpenAI CLIP dependency from requirements.txt.") from exc

        clip_model, _ = clip.load("ViT-L/14", device=device, jit=False)
        self.visual = clip_model.visual.float()
        self.freeze_visual()
        self.visual.transformer.resblocks[-1].requires_grad_(True)
        self.visual.ln_post.requires_grad_(True)
        self.visual.proj.requires_grad_(True)

        self.feat_dim = self.visual.output_dim
        self.head = nn.Linear(self.feat_dim, num_classes, bias=False)
        nn.init.xavier_uniform_(self.head.weight)

        trainable = sum(p.numel() for p in self.visual.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.visual.parameters())
        print(f"[Model] CLIP ViT-L/14, trainable visual parameters: {trainable:,}/{total:,}")

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        dtype = next(self.visual.parameters()).dtype
        features = self.visual(images.to(dtype=dtype)).float()
        return F.normalize(features, dim=-1)

    def forward(self, images: torch.Tensor):
        features = self.encode(images)
        return self.head(features), features

    def freeze_visual(self) -> None:
        self.visual.requires_grad_(False)
