"""Matched masked-patch reconstruction pretraining for the EEG encoder."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from eeg_slm.models.encoder import EEGEncoder, EncoderConfig


class EEGMaskedPatchReconstruction(nn.Module):
    """Reconstruct exactly masked raw EEG patches with a disposable linear decoder."""

    def __init__(self, encoder_cfg: EncoderConfig, mask_ratio: float = 0.25) -> None:
        super().__init__()
        if not 0 < mask_ratio < 1:
            raise ValueError("Mask ratio must lie strictly between zero and one.")
        self.encoder = EEGEncoder(encoder_cfg)
        self.cfg = encoder_cfg
        self.mask_ratio = float(mask_ratio)
        self.decoder = nn.Linear(
            encoder_cfg.embed_dim,
            encoder_cfg.n_channels * encoder_cfg.patch_size,
        )

    def _mask(self, batch: int, n_patches: int, device: torch.device) -> Tensor:
        n_masked = max(1, int(round(n_patches * self.mask_ratio)))
        if n_masked >= n_patches:
            raise ValueError("Mask ratio leaves no visible patches.")
        order = torch.rand(batch, n_patches, device=device).argsort(dim=1)
        mask = torch.zeros(batch, n_patches, dtype=torch.bool, device=device)
        mask.scatter_(1, order[:, :n_masked], True)
        return mask

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        if x.ndim != 3:
            raise ValueError("Expected input shape (batch, channels, samples).")
        batch, channels, samples = x.shape
        patch = self.cfg.patch_size
        if channels != self.cfg.n_channels or samples % patch != 0:
            raise ValueError("Input shape is incompatible with the encoder configuration.")
        n_patches = samples // patch
        target = x.reshape(batch, channels, n_patches, patch)
        mask = self._mask(batch, n_patches, x.device)
        masked = target.masked_fill(mask[:, None, :, None], 0).reshape(batch, channels, samples)
        embeddings = self.encoder(masked)
        reconstruction = self.decoder(embeddings).reshape(
            batch, n_patches, channels, patch
        ).permute(0, 2, 1, 3)
        expanded_mask = mask[:, None, :, None].expand_as(target)
        squared_error = (reconstruction.float() - target.float()).square()
        loss = squared_error.mul(expanded_mask).sum() / expanded_mask.sum().clamp_min(1)
        return {
            "embeddings": embeddings,
            "mask": mask,
            "reconstruction": reconstruction,
            "reconstruction_loss": loss,
            "total_loss": loss,
        }
