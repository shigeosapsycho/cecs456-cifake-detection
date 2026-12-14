"""Test-time image modifications, applied at the native 32x32 resolution.

Every function maps a uint8 array (N, 32, 32, 3) to a new uint8 array of the same shape.
"""
import io

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


def jpeg(x, quality):
    out = np.empty_like(x)
    for i, image in enumerate(x):
        buffer = io.BytesIO()
        Image.fromarray(image).save(buffer, format="JPEG", quality=quality)
        out[i] = np.asarray(Image.open(buffer).convert("RGB"))
    return out


def blur(x, sigma):
    blurred = gaussian_filter(x.astype(np.float32), sigma=(0, sigma, sigma, 0), mode="nearest")
    return blurred.round().clip(0, 255).astype(np.uint8)


def noise(x, sigma, seed=0):
    """Additive Gaussian noise; `sigma` is on the 0-1 intensity scale."""
    rng = np.random.default_rng(seed)
    noisy = x + rng.normal(0, sigma * 255, x.shape)
    return noisy.round().clip(0, 255).astype(np.uint8)


# name -> (function, axis label, severity levels from mild to strong)
CORRUPTIONS = {
    "jpeg": (jpeg, "JPEG quality", (90, 75, 50, 30)),
    "blur": (blur, "Gaussian blur sigma (px)", (0.5, 1.0, 1.5)),
    "noise": (noise, "Gaussian noise sigma", (0.02, 0.05, 0.10)),
}
