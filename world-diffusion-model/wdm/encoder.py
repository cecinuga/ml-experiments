"""The frozen encoder E: V-JEPA 2.1 ViT-B/16 from the facebookresearch/vjepa2 hub.

Needs torch (and ideally a GPU). It's the only neural network in Phase 1, and
it's never trained. `__call__` encodes without gradients (caching); `encode_t` keeps
them, for the content term of guided sampling (wdm.energy.d_content).

8 frames of 256x256 -> 4 tubelets x 16 x 16 = 1024 tokens of 768 dims, in
(time, row, column) order.
"""

from collections.abc import Sequence

import numpy as np

HUB_REPO = "facebookresearch/vjepa2"
HUB_NAME = "vjepa2_1_vit_base_384"
# ImageNet statistics, as in the repo's video transforms.
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class Encoder:
    def __init__(self, device: str | None = None, hub_repo: str = HUB_REPO, hub_name: str = HUB_NAME,
                 model=None):
        import torch

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if model is None:
            m = torch.hub.load(hub_repo, hub_name)
            # Some hub entries return (encoder, predictor): keep the encoder only.
            model = m[0] if isinstance(m, (tuple, list)) else m
        self.model = model.eval().to(self.device).requires_grad_(False)
        self.mean = torch.tensor(MEAN, device=self.device).view(1, 3, 1, 1, 1)
        self.std = torch.tensor(STD, device=self.device).view(1, 3, 1, 1, 1)

    def __call__(self, clips: Sequence[Sequence[np.ndarray]] | np.ndarray) -> np.ndarray:
        """clips: B clips of T RGB uint8 frames (T even). Returns (B, N, 768) float32."""
        torch = self.torch
        x = np.stack([np.stack(c) for c in clips])                  # (B, T, H, W, 3)
        if x.shape[1] % 2:
            raise ValueError("T must be even: V-JEPA tubelets span 2 frames")
        x = torch.from_numpy(x).to(self.device).permute(0, 4, 1, 2, 3).float().div(255)
        x = (x - self.mean) / self.std                               # (B, 3, T, H, W)
        with torch.no_grad(), torch.autocast(self.device.split(":")[0], dtype=torch.bfloat16,
                                             enabled=self.device.startswith("cuda")):
            z = self.model(x)
        return z.float().cpu().numpy()

    def encode_t(self, x):
        """The differentiable path, for guided sampling: x is a torch tensor [B, 3, T, H, W]
        in [0, 1]. Gradients flow back to x; the weights stay frozen. Returns [B, N, 768]."""
        torch = self.torch
        x = (x.to(self.device) - self.mean) / self.std
        with torch.autocast(self.device.split(":")[0], dtype=torch.bfloat16,
                            enabled=self.device.startswith("cuda")):
            z = self.model(x)
        return z.float()

    def image(self, img: np.ndarray) -> np.ndarray:
        """A still image as a static 2-frame clip, so its tokens share the video distribution."""
        return self([[img, img]])[0]


def expected_tokens(T: int, size: int = 256, patch: int = 16, tubelet: int = 2) -> int:
    return (T // tubelet) * (size // patch) ** 2
