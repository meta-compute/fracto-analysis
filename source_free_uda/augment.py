from __future__ import annotations

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF

from source_free_uda.config import UDAConfig


class AddGaussianNoise:
    def __init__(self, std: float = 0.02):
        self.std = std

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.std <= 0:
            return tensor
        noise = torch.randn_like(tensor) * self.std
        return (tensor + noise).clamp(0.0, 1.0)


def build_eval_transform(cfg: UDAConfig):
    return transforms.Compose(
        [
            transforms.Resize(
                (cfg.IMAGE_SIZE, cfg.IMAGE_SIZE),
                interpolation=transforms.InterpolationMode.BILINEAR,
            ),
            transforms.ToTensor(),
            transforms.Normalize(cfg.IMAGENET_MEAN, cfg.IMAGENET_STD),
        ]
    )


def build_weak_transform(cfg: UDAConfig):
    return transforms.Compose(
        [
            transforms.Resize(
                (cfg.IMAGE_SIZE, cfg.IMAGE_SIZE),
                interpolation=transforms.InterpolationMode.BILINEAR,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.ColorJitter(
                brightness=cfg.WEAK_BRIGHTNESS,
                contrast=cfg.WEAK_CONTRAST,
            ),
            transforms.ToTensor(),
            transforms.Normalize(cfg.IMAGENET_MEAN, cfg.IMAGENET_STD),
        ]
    )


def build_strong_transform(cfg: UDAConfig):
    return transforms.Compose(
        [
            transforms.Resize(
                (int(cfg.IMAGE_SIZE * 1.05), int(cfg.IMAGE_SIZE * 1.05)),
                interpolation=transforms.InterpolationMode.BILINEAR,
            ),
            transforms.RandomResizedCrop(
                cfg.IMAGE_SIZE,
                scale=cfg.STRONG_CROP_SCALE,
                ratio=(0.95, 1.05),
                interpolation=transforms.InterpolationMode.BILINEAR,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomAffine(
                degrees=8,
                translate=(0.02, 0.02),
                scale=(0.97, 1.03),
                interpolation=transforms.InterpolationMode.BILINEAR,
            ),
            transforms.ColorJitter(
                brightness=cfg.STRONG_BRIGHTNESS,
                contrast=cfg.STRONG_CONTRAST,
            ),
            transforms.ToTensor(),
            AddGaussianNoise(std=cfg.STRONG_NOISE_STD),
            transforms.Normalize(cfg.IMAGENET_MEAN, cfg.IMAGENET_STD),
        ]
    )


def denormalize(tensor: torch.Tensor, mean, std):
    image = tensor.detach().cpu().clone()
    for channel, m, s in zip(image, mean, std):
        channel.mul_(s).add_(m)
    return image.clamp(0, 1).permute(1, 2, 0).numpy()


class TwoViewSEMDataset(Dataset):
    """Returns (view1, view2, weak_view, path) for SimSiam + teacher consistency."""

    def __init__(
        self,
        image_paths: list,
        strong_transform,
        weak_transform,
    ):
        self.image_paths = [str(path) for path in image_paths]
        self.strong_transform = strong_transform
        self.weak_transform = weak_transform

    def __len__(self):
        return len(self.image_paths)

    def _load_rgb(self, path: str) -> Image.Image:
        with Image.open(path) as source:
            return source.convert("RGB")

    def __getitem__(self, index):
        path = self.image_paths[index]
        image = self._load_rgb(path)
        view1 = self.strong_transform(image)
        view2 = self.strong_transform(image)
        weak = self.weak_transform(image)
        return view1, view2, weak, path


class EvalSEMDataset(Dataset):
    def __init__(self, image_paths: list, transform):
        self.image_paths = [str(path) for path in image_paths]
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        path = self.image_paths[index]
        with Image.open(path) as source:
            image = source.convert("RGB")
        return self.transform(image), path
