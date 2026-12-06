"""CNN mask classifier (PyTorch). Input: 64x64 RGB face crop -> logit for 'with_mask'."""
import cv2
import numpy as np
import torch
import torch.nn as nn

from config import CNN_PATH, IMG_SIZE


class MaskCNN(nn.Module):
    def __init__(self):
        super().__init__()

        def block(i, o):  # conv -> batchnorm -> relu -> downsample x2
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                                 nn.ReLU(inplace=True), nn.MaxPool2d(2))

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128))   # 64 -> 8
        self.head = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.4),
            nn.Linear(128 * (IMG_SIZE // 8) ** 2, 128), nn.ReLU(inplace=True),
            nn.Dropout(0.3), nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)                    # raw logit, shape (B,)


def to_tensor(crops_bgr):
    """List/array of BGR uint8 crops -> float tensor (N, 3, H, W) in [0, 1], RGB order."""
    arr = np.stack([cv2.cvtColor(cv2.resize(c, (IMG_SIZE, IMG_SIZE)), cv2.COLOR_BGR2RGB)
                    for c in crops_bgr])
    return torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0


class CNNMaskClassifier:
    def __init__(self, path=CNN_PATH, device=None):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found - run: python train_cnn.py")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = MaskCNN().to(self.device)
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        self.model.eval()

    @torch.no_grad()
    def predict_mask_prob(self, crops):
        if len(crops) == 0:
            return np.zeros(0)
        logits = self.model(to_tensor(crops).to(self.device))
        return torch.sigmoid(logits).cpu().numpy()
