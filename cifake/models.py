"""The two detectors. Both take float images in [0, 1] shaped (N, 3, 32, 32) and return one
logit per image, where a positive logit means FAKE."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18


def _conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    """Custom CNN trained from scratch: three double-conv stages, then global pooling."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(_conv_block(3, 32), _conv_block(32, 64), _conv_block(64, 128))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 1))

    def forward(self, x):
        return self.head(self.features((x - 0.5) / 0.5)).squeeze(1)


class ResNet18FineTuned(nn.Module):
    """ImageNet-pretrained ResNet-18 with a new one-logit head; every layer is fine-tuned."""

    # ResNet-18 downsamples by 32, so a 32x32 input would reach the last stage as a single
    # pixel. Upsampling to 128 keeps a 4x4 final feature map at a fraction of the 224 cost.
    INPUT_SIZE = 128

    def __init__(self):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1
        self.net = resnet18(weights=weights)
        self.net.fc = nn.Linear(self.net.fc.in_features, 1)
        self.register_buffer("mean", torch.tensor(weights.transforms().mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(weights.transforms().std).view(1, 3, 1, 1))

    def forward(self, x):
        x = F.interpolate(x, size=self.INPUT_SIZE, mode="bilinear", align_corners=False)
        return self.net((x - self.mean) / self.std).squeeze(1)


MODELS = {"cnn": SmallCNN, "resnet18": ResNet18FineTuned}


def to_input(images):
    """uint8 tensor (N, 32, 32, 3) -> float tensor (N, 3, 32, 32) in [0, 1]."""
    return images.permute(0, 3, 1, 2).float() / 255


@torch.no_grad()
def predict(model, images, batch_size=1000):
    """P(FAKE) as a numpy array, for a uint8 numpy array of images (N, 32, 32, 3)."""
    device = next(model.parameters()).device
    model.eval()
    probabilities = []
    for start in range(0, len(images), batch_size):
        batch = to_input(torch.from_numpy(images[start:start + batch_size]).to(device))
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            probabilities.append(torch.sigmoid(model(batch).float()))
    return torch.cat(probabilities).cpu().numpy()
