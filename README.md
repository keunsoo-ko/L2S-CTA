# L2S-CTA

**[Localization-to-synthesis framework for virtual CT angiography](https://www.nature.com/articles/s41598-026-67278-3)**  
Keunsoo Ko\*, Jin Young Yoo\*, Moon Hyung Choi, Ilah Shin, Kyu-Jin Jung, and Jimin Kim†  
<sub>\* Equal contribution · † Corresponding author</sub>

*Scientific Reports* **16**, 38562 (2026) · [DOI](https://doi.org/10.1038/s41598-026-67278-3) · [Pretrained weights](#pretrained-weights) · [Cite this paper](#citation)

This repository provides the official PyTorch inference code for **L2S-CTA**, a two-stage method for synthesizing virtual CT angiography (vCTA) from non-contrast CT (NCCT) of the head and neck.

The localization network uses inter-slice local attention (ILA) to locate vessels across three consecutive axial slices. The synthesis network combines features from the localization network with the center NCCT slice to generate the corresponding vCTA image.

## Research license

The [L2S-CTA Noncommercial Research License v1.0](LICENSE) covers the three
original L2S-CTA modules listed there and the two pretrained checkpoints
offered below. You may reproduce the study, fine-tune the models, teach
and publish findings for noncommercial research and education.

Commercial product development, clinical use and redistribution require
separate written permission from the relevant rights holders unless you
already have an independent right to do so. For inquiries, contact the
[repository maintainer](https://github.com/keunsoo-ko). Please share the
repository link when directing others to the files.

These terms apply from this revision forward. They preserve all valid
earlier permissions, including those under [Apache 2.0](licenses/Apache-2.0.txt),
and grant no new patent license. The [pix2pix notices](LICENSE.pix2pix)
continue to apply to the upstream components.

## Setup

```bash
pip install -r requirements.txt
```

### Pretrained weights

Both checkpoints are offered under the [research license](LICENSE).
Download them from [Dropbox][weights] and place them in
`checkpoints/virtual_cta/` under the repository root.

```text
checkpoints/virtual_cta/
    latest_net_G.pth
    latest_net_Seg.pth
```

[weights]: https://www.dropbox.com/scl/fo/zbcw9seew3mccdr28j6xs/AHuWB13c3JkMJMBWzJxLyYY?rlkey=2hydwal7ced4j793nfd9ag24c&dl=0

## Inference

Store each axial slice as a 2D NumPy array in Hounsfield units. Use one folder per scan and zero-padded filenames in slice order. The loader clips values to [−300, 500] HU, normalizes them to [−1, 1] and resizes each slice to 256 × 256.

```text
datasets/ncct/
    case01/
        0000.npy
        0001.npy
        0002.npy
        0003.npy
```

```bash
python test.py --model virtual_cta --dataroot ./datasets/ncct
```

For trusted NumPy dictionaries containing an `NCCT` array, add `--npy_dict`.

The model predicts the center slice of each triplet. The example produces results for `0001` and `0002`. Open `results/virtual_cta/test_latest/index.html` to view the NCCT (`real_A`), virtual CTA (`fake_B`) and localization map (`localization`).

## Using an existing pix2pix project

For inference in [pytorch-CycleGAN-and-pix2pix](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/tree/2a7afba2895d52556dd5dfe07e8555ef657ced6f), copy `models/virtual_cta_model.py`, `models/seg_model.py` and `data/ncct_dataset.py` to the same paths in your project. Place the checkpoints as shown in [Setup](#setup) and install the additional dependencies.

```bash
pip install segmentation-models-pytorch==0.5.0 opencv-python-headless
```

For training, copy `models/seg_model.py` into your pix2pix project and reuse the network setup and forward pass from `models/virtual_cta_model.py` with `--netG unet_256 --norm batch`. Use your own paired data loader, losses and optimizer step.

## Citation

If you use L2S-CTA, our code, or the pretrained weights in your research, please cite our paper.

```bibtex
@article{ko2026l2scta,
  title   = {Localization-to-synthesis framework for virtual {CT} angiography},
  author  = {Ko, Keunsoo and Yoo, Jin Young and Choi, Moon Hyung and
             Shin, Ilah and Jung, Kyu-Jin and Kim, Jimin},
  journal = {Scientific Reports},
  volume  = {16},
  pages   = {38562},
  year    = {2026},
  doi     = {10.1038/s41598-026-67278-3}
}
```
