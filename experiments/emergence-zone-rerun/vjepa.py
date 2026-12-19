"""Load V-JEPA 2 ViT-L (or the same network with random weights) and read every block's output, patch by patch."""

from __future__ import annotations

import numpy as np

NAME = "facebook/vjepa2-vitl-fpc64-256"
GRID = 16  # 256 pixels / 16-pixel patches; two frames make one time step


def load_vjepa(*, random_init: bool = False):
    import torch
    from transformers import AutoConfig, AutoModel, AutoVideoProcessor

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    processor = AutoVideoProcessor.from_pretrained(NAME)
    if random_init:
        torch.manual_seed(0)
        model = AutoModel.from_config(AutoConfig.from_pretrained(NAME), dtype=torch.float32)
    else:
        model = AutoModel.from_pretrained(NAME, dtype=torch.float32)
    return model.to(device).eval(), processor, device


def to_pixels(processor, rgb: np.ndarray):
    """No resize and no crop: the default would shift the ball against the patch grid."""
    return processor(list(rgb), return_tensors="pt", do_resize=False, do_center_crop=False)["pixel_values_videos"]


def capture_readouts(model, pixels) -> dict[str, np.ndarray]:
    """{"patches": layers x 256 x 1024}: each block's output, averaged over the 8 time steps."""
    import torch

    got: list = []
    hooks = [
        b.register_forward_hook(lambda _m, _i, o: got.append((o[0] if isinstance(o, tuple) else o)[0].float().cpu()))
        for b in model.encoder.layer
    ]
    try:
        with torch.no_grad():
            model(pixels.to(model.device), skip_predictor=True)
    finally:
        for h in hooks:
            h.remove()
    x = torch.stack(got).numpy()
    return {"patches": x.reshape(len(x), -1, GRID * GRID, x.shape[-1]).mean(1)}
