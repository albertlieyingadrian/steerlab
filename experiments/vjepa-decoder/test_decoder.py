"""CPU smoke test for decoder.py (no GPU, no Modal): the decoder and locator train for a few epochs on fake clips,
outputs have the right shapes and the blur helper is the identity at sigma 0 (locator accuracy is printed, not asserted). Run: .venv/bin/python experiments/vjepa-decoder/test_decoder.py"""

import numpy as np
import torch

import decoder as dc


def fake(n=12, d=1024, seed=0):
    g = np.random.default_rng(seed)
    cen = g.uniform(12, 52, (n, 16, 2)).astype(np.float32)
    yy, xx = np.mgrid[0:64, 0:64] + 0.5
    fr = np.zeros((n, 16, 64, 64, 3), np.uint8) + 60
    ms = np.zeros((n, 16, 64, 64), np.uint8)
    for i in range(n):
        for t in range(16):
            disk = (xx - cen[i, t, 0]) ** 2 + (yy - cen[i, t, 1]) ** 2 < 25
            fr[i, t][disk] = (220, 80, 40)
            ms[i, t][disk] = 255
    tok = torch.randn(n, 8, 256, d).half()
    return tok, torch.from_numpy(fr), torch.from_numpy(ms), torch.from_numpy(cen)


def main():
    tok, fr, ms, cen = fake()
    tr, dv = np.arange(8), np.arange(8, 12)
    model, hist = dc.train_decoder(tok, list(range(8)), fr, ms, tr, dv, epochs=2, batch=16)
    rgb, m = dc.decode_tokens(model, tok[:2], list(range(8)))
    assert rgb.shape == (2, 16, 3, 64, 64) and m.shape == (2, 16, 64, 64), (rgb.shape, m.shape)
    print("decoder ok", sum(p.numel() for p in model.parameters()) / 1e6, "M params", hist[-1])
    loc, lh = dc.train_locator(fr, cen, tr, dv, epochs=3, batch=64)
    P = dc.positions(loc, rgb, m)
    assert P["loc"].shape == (2, 16, 2)
    print("locator ok", lh[-1])
    x = fr[:1, 0].permute(0, 3, 1, 2).float() / 255
    uv, _ = dc.locate(loc, x)
    uv2, _ = dc.locate(loc, torch.roll(x, shifts=(0, 3), dims=(2, 3)))
    print("true", cen[0, 0].tolist(), "found", uv[0].tolist(), "rolled +3 col", (uv2 - uv)[0].tolist())
    b = dc.gaussian_blur(x, torch.tensor([0.0]))
    assert torch.allclose(b, x, atol=1e-4)


if __name__ == "__main__":
    main()
