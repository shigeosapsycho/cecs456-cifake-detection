"""CIFAKE download, caching, de-duplication and train/val/test splits.

Run `python -m cifake.data` to download the dataset and build the cache.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

HANDLE = "birdy654/cifake-real-and-ai-generated-synthetic-images"
CLASSES = ("REAL", "FAKE")  # label 0 = REAL, label 1 = FAKE (the positive class)
CACHE = Path("data/cifake.npz")
SEED = 0
VAL_FRACTION = 0.1


def _read_image(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def _read_split(root, split):
    files, labels = [], []
    for label, name in enumerate(CLASSES):
        found = sorted((root / split / name).iterdir())
        files += found
        labels += [label] * len(found)
    with ThreadPoolExecutor(16) as pool:
        images = np.stack(list(pool.map(_read_image, files)))
    return images, np.array(labels, dtype=np.int64)


def _drop_duplicates(x, y, forbidden=()):
    """Keep the first copy of each distinct image, and none that appear in `forbidden`."""
    seen, keep = set(forbidden), []
    for i, image in enumerate(x):
        key = image.tobytes()
        if key not in seen:
            seen.add(key)
            keep.append(i)
    return x[keep], y[keep]


def build_cache():
    import kagglehub

    root = Path(kagglehub.dataset_download(HANDLE))
    x_pool, y_pool = _read_split(root, "train")
    x_test, y_test = _read_split(root, "test")

    # Identical images must not straddle splits: the test set stays as published, and the
    # training pool loses its internal repeats plus anything that also appears in the test set.
    n_pool = len(x_pool)
    x_pool, y_pool = _drop_duplicates(x_pool, y_pool, {image.tobytes() for image in x_test})
    print(f"dropped {n_pool - len(x_pool)} duplicate images from the training pool")

    x_train, x_val, y_train, y_val = train_test_split(
        x_pool, y_pool, test_size=VAL_FRACTION, stratify=y_pool, random_state=SEED
    )
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        CACHE,
        x_train=x_train, y_train=y_train,
        x_val=x_val, y_val=y_val,
        x_test=x_test, y_test=y_test,
    )


def load():
    """Return a dict of uint8 image arrays (N, 32, 32, 3) and int64 label arrays."""
    if not CACHE.exists():
        build_cache()
    with np.load(CACHE) as cache:
        return dict(cache)


if __name__ == "__main__":
    for name, array in load().items():
        if name.startswith("y_"):
            counts = np.bincount(array)
            print(f"{name[2:]:5s} n={len(array):6d} REAL={counts[0]} FAKE={counts[1]}")
