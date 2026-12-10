# FATE

[Project page](https://chenglinh.github.io/FATE/) · [arXiv](https://arxiv.org/abs/2611.11738) · [Checkpoints](https://github.com/chenglinh/FATE/releases/tag/v0.1.0)

**Dense Flow from Adaptive Correspondence** · NeurIPS 2026

[Cheng-Lin Hsieh](https://chenglinh.github.io/) and [Stella X. Yu](https://web.eecs.umich.edu/~stellayu/)

FATE is a PyTorch implementation of adaptive correspondence units for optical flow.
It learns how pixels are grouped for matching and uses the same assignments to
aggregate features and map unit flow back to pixels. We provide training,
evaluation, and inference code with DINOv3 and Depth Anything V2 (DAv2) backbones.

## Installation

The code is tested on Linux with Python 3.12, PyTorch 2.9.0, and CUDA 12.8.

```bash
git clone https://github.com/chenglinh/FATE.git
cd FATE
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e .
```

An NVIDIA GPU is recommended. CPU inference is also supported; see
[additional usage](docs/usage.md#cpu-inference). xFormers is optional.

## Pretrained models

The checkpoints below are trained on FlyingChairs (50k steps) and FlyingThings3D
(100k steps), without fine-tuning on Sintel or KITTI. They include the visual
backbone, so inference requires only one checkpoint.

| Backbone | Checkpoint | Sintel Clean EPE | Sintel Final EPE | KITTI EPE | KITTI Fl (%) |
|---|---|---:|---:|---:|---:|
| DINOv3 ViT-S/16 | [fate_dinov3.pth](https://github.com/chenglinh/FATE/releases/download/v0.1.0/fate_dinov3.pth) | 1.0359 | 2.1036 | 3.1113 | 11.9844 |
| DAv2 ViT-S/14 | [fate_dav2.pth](https://github.com/chenglinh/FATE/releases/download/v0.1.0/fate_dav2.pth) | 0.9764 | 2.3219 | 2.9330 | 10.9658 |

Results use five refinement iterations at native image resolution. See
[evaluation details](docs/usage.md#evaluation-details) for the protocol.
Place checkpoints in `weights/`, or pass their location with `checkpoint=...`.
The [release](https://github.com/chenglinh/FATE/releases/tag/v0.1.0) includes
checksums, evaluation results, and checkpoint licenses.

## Inference

Estimate flow between two images:

```bash
python infer.py model=dinov3 checkpoint=weights/fate_dinov3.pth \
  image1=/path/to/frame_0001.png image2=/path/to/frame_0002.png \
  output_dir=outputs/pair
```

For an image sequence:

```bash
python infer.py model=dav2 checkpoint=weights/fate_dav2.pth \
  input_dir=/path/to/frames pattern='*.png' output_dir=outputs/sequence
```

The script saves a `.flo` file and a color visualization for each pair. Flow is
from the first image to the second, in original-image pixels. Images in a pair
must have the same size. Sequence frames are paired in filename order, so use
zero-padded names such as `frame_0001.png`. For DAv2, use `model=dav2` with its
checkpoint; add `device=cpu` to run on CPU. See also the
[Python API](docs/usage.md#python-api).

## Datasets

Download FlyingChairs and FlyingThings3D for training, and TartanAir for the
three-stage recipe. Evaluation uses the labeled Sintel and KITTI 2015 training
splits. See [dataset preparation](docs/datasets.md) for download links and layouts.

## Evaluation

```bash
python evaluate.py model=dinov3 checkpoint=weights/fate_dinov3.pth \
  dataset=sintel root=/data/sintel split=training rendering=clean \
  output_dir=outputs/evaluation/dinov3/sintel_clean

python evaluate.py model=dinov3 checkpoint=weights/fate_dinov3.pth \
  dataset=sintel root=/data/sintel split=training rendering=final \
  output_dir=outputs/evaluation/dinov3/sintel_final

python evaluate.py model=dinov3 checkpoint=weights/fate_dinov3.pth \
  dataset=kitti root=/data/kitti/2015 split=training \
  output_dir=outputs/evaluation/dinov3/kitti
```

For DAv2, change the model and checkpoint. Metrics are saved to `metrics.json` in
the output directory. Use `save_predictions=true` to save flow maps, or `limit=10`
for a quick check. To export test-set predictions for benchmark submission, see
[prediction export](docs/usage.md#prediction-export).

## Training

Download the pretrained weights for your chosen backbone:

| Backbone | Pretrained weights |
|---|---|
| DINOv3 ViT-S/16 | [DINOv3 LVD-1689M](https://github.com/facebookresearch/dinov3#pretrained-models): `dinov3_vits16_pretrain_lvd1689m-08c60483.pth` |
| DAv2 Small | [Depth Anything V2](https://huggingface.co/depth-anything/Depth-Anything-V2-Small/resolve/main/depth_anything_v2_vits.pth?download=true): `depth_anything_v2_vits.pth` |

The visual backbone is frozen during training. The refinement network is initialized
from timm's pretrained `vit_small_patch16_224`; its first use requires internet
access or cached weights.

| Recipe | TartanAir | FlyingChairs | FlyingThings3D |
|---|---:|---:|---:|
| `chairs_things` | — | 50k | 100k |
| `tar_chairs_things` | 200k | 50k | 200k |

Train the Chairs → Things recipe on eight GPUs:

```bash
torchrun --standalone --nproc_per_node=8 train.py model=dinov3 recipe=chairs_things \
  backbone_weights=weights/dinov3_vits16_pretrain_lvd1689m-08c60483.pth \
  datasets.chairs=/data/FlyingChairs datasets.things=/data/FlyingThings3D \
  output_dir=outputs/dinov3_ct
```

For TartanAir → Chairs → Things, use `recipe=tar_chairs_things` and also set
`datasets.tartanair=/data/TartanAir`. Stages run consecutively, carrying the model
weights forward and starting a new optimizer and schedule at each stage.

`batch_size` is the global batch size (default 32, four pairs per GPU above), and
`workers` is the number of DataLoader workers per process (default 8). For
single-GPU training, use `python train.py` with a smaller `batch_size`; see
[training options](docs/usage.md#training-options).

Training saves `config.yaml`, `train.jsonl`, `latest.pth` for resuming, and
per-stage model weights every 25k steps. The final weights are saved as `final.pth`.

To resume the run above:

```bash
torchrun --standalone --nproc_per_node=8 train.py model=dinov3 recipe=chairs_things \
  resume=outputs/dinov3_ct/latest.pth output_dir=outputs/dinov3_ct \
  datasets.chairs=/data/FlyingChairs datasets.things=/data/FlyingThings3D
```

Resume with the original training settings and number of GPUs. For weights-only
initialization, see [resuming and initialization](docs/usage.md#resuming-and-initialization).

All commands use Hydra `key=value` overrides; for example,
`python train.py recipe=chairs_things --cfg job` displays the configuration.
See [additional usage](docs/usage.md) for more options.

## Citation

If you use FATE in your research, please cite:

```bibtex
@misc{hsieh2026fate,
  title         = {Dense Flow from Adaptive Correspondence},
  author        = {Hsieh, Cheng-Lin and Yu, Stella X.},
  year          = {2026},
  eprint        = {2611.11738},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.11738}
}
```

## Acknowledgments

Our implementation builds on [WAFT](https://github.com/princeton-vl/WAFT) and
[SpixelFCN](https://github.com/fuy34/superpixel_fcn), and uses
[DINOv3](https://github.com/facebookresearch/dinov3),
[Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2), and
[timm](https://github.com/huggingface/pytorch-image-models).
We thank the authors for making their code and models available.
See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md) for
code and pretrained-weight terms.
