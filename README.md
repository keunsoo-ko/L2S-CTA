# Localization-to-Synthesis Framework for Virtual CT Angiography

PyTorch inference for virtual CTA synthesis from three consecutive NCCT slices.

## Setup

Place `Virtual-CTA-checkpoints.zip` next to `test.py` and run

```bash
pip install -r requirements.txt
python -m zipfile -e Virtual-CTA-checkpoints.zip .
```

```text
checkpoints/virtual_cta/
    latest_net_G.pth
    latest_net_Seg.pth
```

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

For inference in [pytorch-CycleGAN-and-pix2pix](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/tree/2a7afba2895d52556dd5dfe07e8555ef657ced6f), run these commands from the project root.

```bash
pip install segmentation-models-pytorch==0.5.0 opencv-python-headless
python -m zipfile -e Virtual-CTA-pix2pix.zip .
python -m zipfile -e Virtual-CTA-checkpoints.zip .
```

For training, copy `models/seg_model.py` into your pix2pix project and reuse the network setup and forward pass from `models/virtual_cta_model.py` with `--netG unet_256 --norm batch`. Use your own paired data loader, losses and optimizer step.
