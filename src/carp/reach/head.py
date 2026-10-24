"""MRN reachability head over frozen state embeddings (method.tex, Eq. mrn).

d(s, g) = ||phi(z_s) - phi(z_g)||_2 / sqrt(m) + max_i [psi(z_s)_i - psi(z_g)_i]_+

The first term is a metric and the second a quasimetric, so d >= 0, d(s, s) = 0 and the triangle
inequality hold by construction while d(s, g) != d(g, s) is allowed. Argument order is source, target.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class HeadConfig:
    input_dim: int = 4096
    hidden_dim: int = 1024
    latent_dim: int = 64


def _mlp(config: HeadConfig) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(config.input_dim, config.hidden_dim),
        nn.LayerNorm(config.hidden_dim),
        nn.GELU(),
        nn.Linear(config.hidden_dim, config.latent_dim),
    )


class MRNHead(nn.Module):
    def __init__(self, config: HeadConfig | None = None) -> None:
        super().__init__()
        config = config or HeadConfig()
        self.config = config
        self.phi = _mlp(config)
        self.psi = _mlp(config)

    def encode(self, z: torch.Tensor) -> torch.Tensor:
        """Concatenated latent [phi; psi] of shape (..., 2m)."""
        return torch.cat([self.phi(z), self.psi(z)], dim=-1)

    def distance_encoded(self, source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Elementwise (broadcast) distance between encoded sources and targets."""
        m = self.config.latent_dim
        sym = torch.linalg.vector_norm(source[..., :m] - target[..., :m], dim=-1) / math.sqrt(m)
        asym = torch.relu((source[..., m:] - target[..., m:]).amax(dim=-1))
        return sym + asym

    def forward(self, source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.distance_encoded(self.encode(source), self.encode(target))

    @torch.no_grad()
    def pairwise_encoded(
        self,
        sources: torch.Tensor,
        targets: torch.Tensor,
        *,
        max_elements: int = 1 << 26,
    ) -> torch.Tensor:
        """Full (len(sources), len(targets)) distance matrix d(source_i -> target_j), computed in blocks."""
        m = self.config.latent_dim
        if sources.shape[0] == 0 or targets.shape[0] == 0:
            return sources.new_zeros((sources.shape[0], targets.shape[0]))
        block = max(1, max_elements // max(1, targets.shape[0] * m))
        phi_t, psi_t = targets[:, :m], targets[:, m:]
        rows = []
        for start in range(0, sources.shape[0], block):
            chunk = sources[start : start + block]
            # Exact differences (no |a|^2 + |b|^2 - 2ab shortcut) so that d(s, s) == 0.
            sym = torch.cdist(chunk[:, :m], phi_t, compute_mode="donot_use_mm_for_euclid_dist") / math.sqrt(m)
            asym = torch.relu((chunk[:, None, m:] - psi_t[None, :, :]).amax(dim=-1))
            rows.append(sym + asym)
        return torch.cat(rows, dim=0)

    def checkpoint(self) -> dict:
        return {"config": asdict(self.config), "state_dict": self.state_dict()}

    @classmethod
    def from_checkpoint(cls, payload: dict, *, map_location: str | torch.device = "cpu") -> MRNHead:
        head = cls(HeadConfig(**payload["config"]))
        head.load_state_dict(payload["state_dict"])
        return head.to(map_location).eval()


def load_head(path, *, device: str | torch.device = "cpu") -> MRNHead:
    payload = torch.load(path, map_location=device, weights_only=False)
    return MRNHead.from_checkpoint(payload["head"] if "head" in payload else payload, map_location=device)
