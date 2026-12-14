# AI-Generated Image Detection on CIFAKE

CECS 456 final project (Project 1). Two CNN detectors separate real photographs (CIFAR-10) from
Stable Diffusion images, and are then tested on JPEG-compressed, blurred and noisy copies of the
test set.

| Model | Description |
|---|---|
| `cnn` | Custom 6-convolution CNN trained from scratch (288 K parameters) |
| `resnet18` | ImageNet-pretrained ResNet-18, all layers fine-tuned (11.2 M parameters) |

## Results

Test set: 20,000 images (10,000 REAL, 10,000 FAKE). FAKE is the positive class, threshold 0.5.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Custom CNN | 0.9766 | 0.9756 | 0.9775 | 0.9766 | 0.9975 |
| ResNet-18 (fine-tuned) | 0.9869 | 0.9868 | 0.9871 | 0.9870 | 0.9992 |

The same test images after JPEG re-compression, Gaussian blur and Gaussian noise
(`results/summary.md`, full detail in `results/metrics.json`):

| Test images | Custom CNN: acc / F1 / AUC | ResNet-18 (fine-tuned): acc / F1 / AUC |
|---|---|---|
| clean | 0.9766 / 0.9766 / 0.9975 | 0.9869 / 0.9870 / 0.9992 |
| jpeg 90 | 0.9756 / 0.9756 / 0.9972 | 0.9865 / 0.9865 / 0.9991 |
| jpeg 75 | 0.9766 / 0.9766 / 0.9975 | 0.9871 / 0.9872 / 0.9992 |
| jpeg 50 | 0.9538 / 0.9541 / 0.9918 | 0.9726 / 0.9724 / 0.9971 |
| jpeg 30 | 0.9135 / 0.9069 / 0.9860 | 0.9379 / 0.9346 / 0.9930 |
| blur 0.5 | 0.8228 / 0.7852 / 0.9860 | 0.8717 / 0.8531 / 0.9955 |
| blur 1.0 | 0.6443 / 0.4921 / 0.7627 | 0.6283 / 0.4636 / 0.7752 |
| blur 1.5 | 0.6651 / 0.6870 / 0.7460 | 0.6490 / 0.6898 / 0.7310 |
| noise 0.02 | 0.9698 / 0.9694 / 0.9966 | 0.9648 / 0.9638 / 0.9975 |
| noise 0.05 | 0.8983 / 0.8898 / 0.9801 | 0.9071 / 0.8993 / 0.9842 |
| noise 0.1 | 0.7457 / 0.6905 / 0.8575 | 0.7042 / 0.7588 / 0.8211 |

![Accuracy under each modification](results/robustness.png)

Both detectors survive JPEG compression and fail under light blur and moderate noise. The full
analysis is in [`report/report.pdf`](report/report.pdf). Other figures: `results/learning_curves.png`,
`results/confusion_matrices.png`, `results/examples_cnn.png`, `results/examples_resnet18.png`.

## Setup

Python 3.11 or newer (the install and tests were checked on 3.11 and 3.14; the pinned NumPy and
scikit-learn versions do not support 3.10). Training was run on one NVIDIA GPU. Without a GPU the
code runs on CPU, which is slow for ResNet-18.

```
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

The first line of `pip install` selects the CUDA 12.8 build of PyTorch. Skip it for a CPU-only
install.

## Data

```
python -m cifake.data
```

This downloads [CIFAKE](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images)
with `kagglehub` (a public dataset, no Kaggle account needed), reads the 120,000 images, and writes
`data/cifake.npz`. The split is fixed by seed 0:

| Split | Source | REAL | FAKE |
|---|---|---|---|
| train | 90% of the published `train/` folder | 45,000 | 43,831 |
| validation | 10% of the published `train/` folder | 5,000 | 4,871 |
| test | the published `test/` folder, unchanged | 10,000 | 10,000 |

The published training folder contains 1,298 FAKE images that are pixel-identical to another
training image (920) or to a test image (378). They are removed before splitting, so no image
appears in two splits.

## Train

```
python -m cifake.train --model cnn         # 30 epochs
python -m cifake.train --model resnet18    # 8 epochs
```

Each run saves the weights with the best validation accuracy to `checkpoints/<model>.pt` and the
per-epoch curves to `results/<model>_history.json`. Settings (`--epochs`, `--lr`, `--weight-decay`,
`--seed`) default to the values used for the reported results. Reproducibility was checked from a
fresh clone: running the data, train and evaluate steps again with the pinned versions on the same
GPU reproduced `results/metrics.json` exactly. A different GPU or PyTorch build can shift the
numbers slightly.

## Evaluate

```
python -m cifake.evaluate
```

Evaluates both checkpoints on the clean test set and on ten modified copies of it (JPEG quality
90/75/50/30, Gaussian blur sigma 0.5/1.0/1.5 px, Gaussian noise sigma 0.02/0.05/0.10). It writes
`results/metrics.json` (accuracy, F1, ROC-AUC, per-class recall and confusion matrix for every
condition), `results/summary.md`, and the figures in `results/`.

The trained checkpoints are committed, so this step runs without retraining.

## Tests

```
python -m pytest tests
```

## Files

| File | Purpose |
|---|---|
| `cifake/data.py` | download, duplicate removal, train/validation/test split |
| `cifake/models.py` | the two models and batched prediction |
| `cifake/train.py` | training loop, augmentation, checkpointing |
| `cifake/corruptions.py` | JPEG, blur and noise modifications |
| `cifake/evaluate.py` | metrics, robustness sweep, figures |
| `report/` | the project report |

## References

- J. J. Bird and A. Lotfi, "CIFAKE: Image Classification and Explainable Identification of
  AI-Generated Synthetic Images," IEEE Access, 2024. Dataset: Kaggle `birdy654/cifake-real-and-ai-generated-synthetic-images`.
- A. Krizhevsky, "Learning Multiple Layers of Features from Tiny Images," 2009 (CIFAR-10, the REAL class).
- K. He, X. Zhang, S. Ren and J. Sun, "Deep Residual Learning for Image Recognition," CVPR 2016.
  Pretrained weights: torchvision `ResNet18_Weights.IMAGENET1K_V1`.
