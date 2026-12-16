# SPDX-License-Identifier: LicenseRef-L2S-CTA-Research-1.0
# L2S-CTA licensing notice updated 2026-12-16. See LICENSE for scope and prior grants.
from pathlib import Path

import cv2
import numpy as np
import torch

from .base_dataset import BaseDataset


def window_normalize_hu(x, lo=-300, hi=500):
    x = np.clip(x, lo, hi)
    x = (x - lo) / (hi - lo + 1e-8)
    return x.astype(np.float32) * 2 - 1


class NCCTDataset(BaseDataset):
    @staticmethod
    def modify_commandline_options(parser, is_train=False):
        parser.add_argument("--npy_dict", action="store_true",
                            help="load trusted NumPy dictionaries with an NCCT key")
        return parser

    def __init__(self, opt):
        super().__init__(opt)
        self.cases = []
        for case_dir in sorted(Path(self.root).iterdir()):
            if case_dir.is_dir():
                paths = sorted(case_dir.glob("*.npy"))
                self.cases.extend(zip(paths, paths[1:], paths[2:]))
        if not self.cases:
            raise FileNotFoundError(f"Expected at least three .npy slices in a case folder under {self.root}")

    def __len__(self):
        return len(self.cases)

    def preprocessing(self, path):
        img = np.load(path, allow_pickle=self.opt.npy_dict)
        if self.opt.npy_dict:
            img = img.item()["NCCT"]
        if img.ndim != 2:
            raise ValueError(f"Expected a 2D NCCT slice in {path}, got {img.shape}")
        img = window_normalize_hu(img.astype(np.float32))
        img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_LINEAR)
        return torch.from_numpy(img).unsqueeze(0).repeat(3, 1, 1)

    def __getitem__(self, index):
        paths = self.cases[index]
        inputs = torch.stack([self.preprocessing(p) for p in paths])
        center = paths[1]
        return {"A": inputs, "A_paths": f"{center.parent.name}_{center.name}"}
