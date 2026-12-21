from __future__ import annotations

import os
import random
import pickle
from typing import Tuple

import cv2
import lmdb
import numpy as np
import torch
from torch.utils.data import Dataset


def make_translation(tx: float, ty: float) -> np.ndarray:
    T = np.eye(3, dtype=np.float32)
    T[0, 2] = tx
    T[1, 2] = ty
    return T


def random_affine_matrix(
    height: int,
    width: int,
    rot_range: Tuple[float, float] = (-15.0, 15.0),
    scale_range: Tuple[float, float] = (0.95, 1.05),
    shear_range: Tuple[float, float] = (-0.01, 0.01),
    trans_range: Tuple[float, float] = (-10.0, 10.0),
) -> np.ndarray:
    """3×3 affine matrix: source pixel coordinates -> output pixel coordinates."""
    angle = np.deg2rad(np.random.uniform(*rot_range))
    scale = np.random.uniform(*scale_range)
    shear = np.random.uniform(*shear_range)

    tx = np.random.uniform(*trans_range)
    ty = np.random.uniform(*trans_range)

    R = np.array([
        [np.cos(angle), -np.sin(angle)],
        [np.sin(angle),  np.cos(angle)],
    ], dtype=np.float32)

    H = np.array([
        [1.0, shear],
        [0.0, 1.0],
    ], dtype=np.float32)

    A = R @ H * scale

    L = np.eye(3, dtype=np.float32)
    L[:2, :2] = A

    cx = (width - 1) * 0.5
    cy = (height - 1) * 0.5

    # Rotate/scale around image center, then translate.
    M = (
        make_translation(tx, ty)
        @ make_translation(cx, cy)
        @ L
        @ make_translation(-cx, -cy)
    )

    return M.astype(np.float32)


def numpy_to_tensor(image: np.ndarray) -> torch.Tensor:
    """Fast replacement for torchvision.transforms.ToTensor()."""
    if image.ndim == 2:
        image = image[..., None]

    image = np.ascontiguousarray(image.transpose(2, 0, 1))
    tensor = torch.from_numpy(image)

    if tensor.dtype == torch.uint8:
        return tensor.float().div_(255.0)

    return tensor.float()


class GFSTDataset(Dataset):
    def __init__(
        self,
        lmdb_path: str,
        crop_size: Tuple[int, int] = (224, 224),
        readahead: bool = False,
    ):
        super().__init__()

        if not os.path.exists(lmdb_path):
            raise FileNotFoundError(lmdb_path)

        self.lmdb_path = lmdb_path
        self.crop_h, self.crop_w = crop_size
        self.readahead = readahead

        # Important: do not create LMDB Environment here for Windows workers.
        self.env = None

        # Read database length only once.
        env = self._open_lmdb()
        with env.begin(write=False) as txn:
            self.length = txn.stat()["entries"]
        env.close()

    def _open_lmdb(self):
        return lmdb.open(
            self.lmdb_path,
            readonly=True,
            lock=False,
            readahead=self.readahead,
            meminit=False,
            max_readers=128,
            subdir=os.path.isdir(self.lmdb_path),
        )

    def _get_env(self):
        # Each DataLoader worker independently opens its own environment.
        if self.env is None:
            self.env = self._open_lmdb()
        return self.env

    def __getstate__(self):
        """Prevent lmdb.Environment from being pickled on Windows."""
        state = self.__dict__.copy()
        state["env"] = None
        return state

    def __len__(self):
        return self.length

    def _random_crop_pair(self, sar, opt):
        h, w = sar.shape[:2]

        if opt.shape[:2] != (h, w):
            raise ValueError(
                f"SAR and optical sizes differ: {sar.shape} vs {opt.shape}"
            )

        if h < self.crop_h or w < self.crop_w:
            raise ValueError(
                f"Crop {(self.crop_h, self.crop_w)} exceeds image {(h, w)}"
            )

        # if self.train:
        top = np.random.randint(0, h - self.crop_h + 1)
        left = np.random.randint(0, w - self.crop_w + 1)
        # else:
        #     top = (h - self.crop_h) // 2
        #     left = (w - self.crop_w) // 2

        sar = sar[top:top + self.crop_h, left:left + self.crop_w]
        opt = opt[top:top + self.crop_h, left:left + self.crop_w]

        return sar, opt

    def __getitem__(self, index):
        env = self._get_env()
        key = f"{index:08d}".encode("ascii")

        with env.begin(write=False) as txn:
            value = txn.get(key)

            if value is None:
                raise KeyError(f"Missing LMDB key: {key!r}")

            sample = pickle.loads(value)

        sar, opt, M12 = sample["sar"], sample["opt"], sample['H12']

        return {
            "sar": numpy_to_tensor(sar),
            "opt": numpy_to_tensor(opt),
            "M12": torch.from_numpy(M12.astype(np.float32)),
        }


def seed_worker(worker_id: int):
    """Avoid repeated NumPy augmentations and OpenCV thread oversubscription."""
    seed = torch.initial_seed() % (2 ** 32)

    random.seed(seed)
    np.random.seed(seed)

    # Prevent each worker from creating another full OpenCV thread pool.
    cv2.setNumThreads(0)
    torch.set_num_threads(1)