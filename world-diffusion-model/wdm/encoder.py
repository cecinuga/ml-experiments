"""The frozen encoder E: V-JEPA 2.1 ViT-B/16 from the facebookresearch/vjepa2 hub.

Needs torch (and ideally a GPU). It's the only neural network in Phase 1, and
it's never trained. `__call__` encodes without gradients (caching); `encode_t` keeps
them, for the content term of guided sampling (wdm.energy.d_content).

8 frames of 256x256 -> 4 tubelets x 16 x 16 = 1024 tokens of 768 dims, in
(time, row, column) order.
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np

HUB_REPO = "facebookresearch/vjepa2"
HUB_NAME = "vjepa2_1_vit_base_384"
# Where the hub entries' weights live. The hub code in facebookresearch/vjepa2 currently
# points its downloads at http://localhost:8300 (a testing setting left in upstream), so
# the checkpoint is fetched from Meta's server into torch.hub's cache first; torch.hub then
# finds it there by file name and never asks localhost.
CHECKPOINT_BASE = "https://dl.fbaipublicfiles.com/vjepa2"
CHECKPOINTS = {"vjepa2_1_vit_base_384": "vjepa2_1_vitb_dist_vitG_384.pt"}   # about 1.7 GB
# ImageNet statistics, as in the repo's video transforms.
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class Encoder:
    """The frozen V-JEPA encoder on `device` (CUDA when available, else CPU).

    Without `model` it loads the hub entry, downloading the checkpoint (about 1.7 GB) the
    first time; `model` can be any module mapping [B, 3, T, H, W] to [B, N, 768].
    """

    def __init__(self, device: str | None = None, hub_repo: str = HUB_REPO, hub_name: str = HUB_NAME,
                 model=None):
        import torch

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if model is None:
            ensure_checkpoint(hub_name)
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


def ensure_checkpoint(hub_name: str) -> Path | None:
    """Download the hub entry's checkpoint into torch.hub's cache if it isn't there yet.
    Returns its path, or None for an entry not listed in CHECKPOINTS."""
    import torch

    name = CHECKPOINTS.get(hub_name)
    if name is None:
        return None
    path = Path(torch.hub.get_dir()) / "checkpoints" / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {name} from {CHECKPOINT_BASE} into {path.parent} (about 1.7 GB, once)")
        torch.hub.download_url_to_file(f"{CHECKPOINT_BASE}/{name}", str(path), progress=True)
    return path


def expected_tokens(T: int, size: int = 256, patch: int = 16, tubelet: int = 2) -> int:
    return (T // tubelet) * (size // patch) ** 2
