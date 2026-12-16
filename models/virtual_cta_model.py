# SPDX-License-Identifier: LicenseRef-L2S-CTA-Research-1.0
# L2S-CTA licensing notice updated 2026-12-16. See LICENSE for scope and prior grants.
import torch

from . import networks
from .base_model import BaseModel
from .seg_model import CorrFusionUNet


class VirtualCTAModel(BaseModel):
    @staticmethod
    def modify_commandline_options(parser, is_train=False):
        if is_train:
            raise ValueError("virtual_cta supports inference only")
        parser.set_defaults(
            name="virtual_cta", dataset_mode="ncct", netG="unet_256",
            norm="batch", eval=True, num_test=float("inf"),
        )
        return parser

    def __init__(self, opt):
        super().__init__(opt)
        self.model_names = ["G", "Seg"]
        self.visual_names = ["real_A", "fake_B", "localization"]
        self.netG = networks.define_G(
            opt.input_nc + 256, opt.output_nc, opt.ngf, opt.netG,
            opt.norm, not opt.no_dropout, opt.init_type, opt.init_gain,
        )
        self.netSeg = CorrFusionUNet(encoder_name="efficientnet-b6")
        self.upsampling = torch.nn.UpsamplingBilinear2d(scale_factor=4)

    def set_input(self, input):
        slices = input["A"].to(self.device)
        self.real_A = slices[:, 1]
        self.clip = slices[:, :, :1].contiguous()
        self.image_paths = input["A_paths"]

    def forward(self):
        logits, features = self.netSeg(self.clip)
        features = self.upsampling(features)
        self.mask = torch.sigmoid(logits)
        self.fake_B = self.netG(torch.cat((self.real_A, features), 1))

    def compute_visuals(self):
        self.localization = self.mask * 2 - 1

    def optimize_parameters(self):
        raise NotImplementedError
