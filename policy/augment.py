"""Image augmentation for visual ACT training (torch only, applied to the batch, train split only).

Each transform is an approximation of a nuisance the real or simulated camera could change. None of
them is a substitute for varying the simulator itself (lighting, textures, camera pose); that is a
separate, untested option listed in docs/visual_policy_experiments.md.

  lighting       brightness, contrast and saturation jitter, plus a per-channel gain (colour cast)
  camera         random translation and a small rotation / scale (an affine warp of the image),
                 standing in for a camera that is slightly moved
  distractors    a few small random-colour rectangles, standing in for background clutter; kept small
                 so they rarely hide the cube. They can, so this is noise, not a clean transform
  noise          additive Gaussian pixel noise

Object position is varied by the data (spawn region), not by an image transform: shifting the picture
would move the cube in the image without moving it in the robot frame and would corrupt the labels.
Images are (B, C, H, W) floats in [0, 1]. The same random parameters are drawn independently per
image of the batch and per camera.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

IMAGE_PREFIX = "observation.images."


@dataclass
class AugmentConfig:
    brightness: float = 0.0  # +-fraction
    contrast: float = 0.0
    saturation: float = 0.0
    color_gain: float = 0.0  # +-fraction per channel
    shift_px: float = 0.0  # max translation, pixels
    rotate_deg: float = 0.0
    scale: float = 0.0  # +-fraction
    distractors: int = 0  # number of rectangles
    distractor_max_frac: float = 0.12  # max rectangle side, fraction of image side
    noise_std: float = 0.0
    keys: list[str] = field(default_factory=list)  # empty = every image key

    @classmethod
    def from_dict(cls, d: dict | None) -> AugmentConfig:
        d = dict(d or {})
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown augmentation options {sorted(unknown)}")
        return cls(**d)

    @property
    def enabled(self) -> bool:
        return any(
            [self.brightness, self.contrast, self.saturation, self.color_gain, self.shift_px, self.rotate_deg, self.scale, self.distractors, self.noise_std]
        )


def _u(n: int, lo: float, hi: float, gen: torch.Generator | None, device) -> torch.Tensor:
    return lo + (hi - lo) * torch.rand(n, generator=gen, device=device)


def augment_images(x: torch.Tensor, cfg: AugmentConfig, gen: torch.Generator | None = None) -> torch.Tensor:
    """Augment one camera's batch (B, C, H, W) in [0, 1]."""
    if not cfg.enabled:
        return x
    b, c, h, w = x.shape
    dev = x.device
    out = x
    if cfg.brightness:
        out = out * _u(b, 1 - cfg.brightness, 1 + cfg.brightness, gen, dev).view(b, 1, 1, 1)
    if cfg.contrast:
        mean = out.mean(dim=(1, 2, 3), keepdim=True)
        out = (out - mean) * _u(b, 1 - cfg.contrast, 1 + cfg.contrast, gen, dev).view(b, 1, 1, 1) + mean
    if cfg.saturation and c == 3:
        gray = (0.299 * out[:, 0:1] + 0.587 * out[:, 1:2] + 0.114 * out[:, 2:3]).expand(-1, 3, -1, -1)
        out = (out - gray) * _u(b, 1 - cfg.saturation, 1 + cfg.saturation, gen, dev).view(b, 1, 1, 1) + gray
    if cfg.color_gain and c == 3:
        gain = 1 + (torch.rand(b, 3, generator=gen, device=dev) * 2 - 1) * cfg.color_gain
        out = out * gain.view(b, 3, 1, 1)
    if cfg.shift_px or cfg.rotate_deg or cfg.scale:
        ang = _u(b, -cfg.rotate_deg, cfg.rotate_deg, gen, dev) * torch.pi / 180
        sc = _u(b, 1 - cfg.scale, 1 + cfg.scale, gen, dev)
        tx = _u(b, -cfg.shift_px, cfg.shift_px, gen, dev) * 2 / w  # normalised coordinates span 2
        ty = _u(b, -cfg.shift_px, cfg.shift_px, gen, dev) * 2 / h
        cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
        theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
        grid = F.affine_grid(theta, list(out.shape), align_corners=False)
        out = F.grid_sample(out, grid, mode="bilinear", padding_mode="border", align_corners=False)
    if cfg.distractors:
        out = out.clone()
        for _ in range(cfg.distractors):
            rh = (_u(b, 0.3, 1.0, gen, dev) * cfg.distractor_max_frac * h).long().clamp(min=1)
            rw = (_u(b, 0.3, 1.0, gen, dev) * cfg.distractor_max_frac * w).long().clamp(min=1)
            y0 = (torch.rand(b, generator=gen, device=dev) * (h - rh)).long()
            x0 = (torch.rand(b, generator=gen, device=dev) * (w - rw)).long()
            col = torch.rand(b, c, generator=gen, device=dev)
            for i in range(b):
                out[i, :, y0[i] : y0[i] + rh[i], x0[i] : x0[i] + rw[i]] = col[i].view(c, 1, 1)
    if cfg.noise_std:
        out = out + torch.randn(out.shape, generator=gen, device=dev) * cfg.noise_std
    return out.clamp(0.0, 1.0)


def augment_batch(batch: dict, cfg: AugmentConfig, gen: torch.Generator | None = None) -> dict:
    """Shallow copy of `batch` with every selected image tensor augmented."""
    if not cfg.enabled:
        return batch
    out = dict(batch)
    for k, v in batch.items():
        if not k.startswith(IMAGE_PREFIX) or not torch.is_tensor(v):
            continue
        if cfg.keys and k.removeprefix(IMAGE_PREFIX) not in cfg.keys:
            continue
        out[k] = augment_images(v, cfg, gen)
    return out
