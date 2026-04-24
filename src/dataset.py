"""
PyTorch Dataset for APTOS 2019 Diabetic Retinopathy images.
Supports preprocessing pipeline: green channel, CLAHE, background subtraction.
"""

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image


def green_channel_extract(img_bgr):
    """Extract green channel — best contrast for retinal vessels."""
    return img_bgr[:, :, 1]


def apply_clahe(gray_img, clip_limit=2.0, tile_grid=(8, 8)):
    """Apply CLAHE to normalize local contrast."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    return clahe.apply(gray_img)


def background_subtraction(green_img, sigma=30):
    """Gaussian blur background subtraction to enhance microstructures."""
    blur = cv2.GaussianBlur(green_img, (0, 0), sigma)
    enhanced = cv2.addWeighted(green_img, 4, blur, -4, 128)
    return enhanced


def circle_crop(img, tol=10):
    """Apply circular mask to remove corner artifacts."""
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    center = (w // 2, h // 2)
    radius = min(h, w) // 2 - 2
    cv2.circle(mask, center, radius, 1, thickness=-1)
    if len(img.shape) == 3:
        mask = mask[:, :, np.newaxis]
    return img * mask


def preprocess_image(img_bgr, apply_green=True, apply_bg_sub=True,
                     apply_clahe_norm=True, apply_circle=True):
    """
    Full preprocessing pipeline. Returns a 3-channel uint8 image.
    Channel 0: original green channel
    Channel 1: CLAHE-enhanced green channel
    Channel 2: background-subtracted green channel
    """
    if apply_circle:
        img_bgr = circle_crop(img_bgr)

    green = green_channel_extract(img_bgr)

    if apply_clahe_norm:
        clahe_ch = apply_clahe(green)
    else:
        clahe_ch = green

    if apply_bg_sub:
        bg_sub_ch = background_subtraction(green)
    else:
        bg_sub_ch = green

    # Stack into 3-channel image for compatibility with pretrained models
    engineered = np.stack([green, clahe_ch, bg_sub_ch], axis=-1)
    return engineered


class APTOSDataset(Dataset):
    """
    PyTorch Dataset for APTOS retinal images.

    Args:
        df: DataFrame with 'file_path' and 'diagnosis' columns
        transform: torchvision transforms to apply
        preprocess: whether to apply feature engineering pipeline
        base_dir: base directory to resolve relative paths
    """

    def __init__(self, df, transform=None, preprocess=True, base_dir=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.preprocess = preprocess
        self.base_dir = base_dir

    def __len__(self):
        return len(self.df)

    def _resolve_path(self, path):
        if self.base_dir and not path.startswith('/'):
            import os
            return os.path.join(self.base_dir, path)
        return path

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = self._resolve_path(row['file_path'])
        label = int(row['diagnosis'])

        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            raise FileNotFoundError(f"Cannot read image: {img_path}")

        if self.preprocess:
            img = preprocess_image(img_bgr)
        else:
            img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        # Convert to PIL for torchvision transforms
        img_pil = Image.fromarray(img)

        if self.transform:
            img_pil = self.transform(img_pil)

        return img_pil, label
