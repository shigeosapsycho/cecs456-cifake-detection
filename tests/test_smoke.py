import numpy as np
import torch

from cifake.corruptions import CORRUPTIONS
from cifake.data import _drop_duplicates
from cifake.models import MODELS, predict
from cifake.train import augment, run_epoch


def _images(n=8):
    return np.random.default_rng(0).integers(0, 256, (n, 32, 32, 3), dtype=np.uint8)


def test_corruptions_keep_shape_and_dtype_and_change_pixels():
    x = _images()
    for function, _, levels in CORRUPTIONS.values():
        for level in levels:
            out = function(x, level)
            assert out.shape == x.shape and out.dtype == np.uint8
            assert not np.array_equal(out, x)


def test_drop_duplicates_removes_repeats_and_forbidden_images():
    x = _images(4)
    pool = np.concatenate([x, x[:2]])
    kept, labels = _drop_duplicates(pool, np.arange(6), forbidden={x[3].tobytes()})
    assert labels.tolist() == [0, 1, 2]
    assert np.array_equal(kept, x[:3])


def test_augment_keeps_shape_and_pixel_values():
    x = torch.rand(16, 3, 32, 32)
    out = augment(x)
    assert out.shape == x.shape
    # Flips and shifts only move pixels, so every output value already exists in its source image.
    assert all(torch.isin(o, i).all() for o, i in zip(out, x))


def test_training_epoch_runs_on_cpu_and_lowers_the_loss():
    torch.manual_seed(0)
    x = torch.from_numpy(_images(256))
    y = (x.float().mean((1, 2, 3)) > 127.5).float()  # a learnable rule: bright images are FAKE
    model = MODELS["cnn"]()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    losses = [run_epoch(model, x, y, optimizer, scheduler, scaler)[0] for _ in range(5)]
    assert losses[-1] < losses[0]


def test_models_return_one_probability_per_image():
    x = _images(4)
    for build in MODELS.values():
        probabilities = predict(build(), x)
        assert probabilities.shape == (4,)
        assert ((probabilities >= 0) & (probabilities <= 1)).all()
