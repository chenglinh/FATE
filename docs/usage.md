# Additional usage

## Python API

```python
import torch
from fate.checkpoint import load_model
from fate.io import image_tensor

device = "cuda" if torch.cuda.is_available() else "cpu"
model = load_model("weights/fate_dinov3.pth", backbone="dinov3", device=device)
image1 = image_tensor("frame_0001.png").to(device)
image2 = image_tensor("frame_0002.png").to(device)
with torch.inference_mode():
    flow = model(image1, image2)["flow"]  # [batch, 2, height, width]
```

Inputs are equal-sized floating-point RGB tensors of shape `[B, 3, H, W]` with
values in `[0, 255]`; the model normalizes and pads them internally. The output
holds horizontal and vertical displacement in pixels, positive to the right and down.

## Evaluation details

The README table reports zero-shot results of the Chairs → Things checkpoints on all
1,041 pairs of each Sintel rendering and all 200 KITTI 2015 training pairs, using five
refinement iterations and batch size one at native resolution without tiling or
test-time augmentation.
EPE is averaged per image, then across images. KITTI uses `flow_occ`; Fl is the
percentage of valid pixels with error above both 3 pixels and 5% of the ground-truth
magnitude. Results were measured on an NVIDIA L40S with the dependencies in
`requirements.txt`.

## Prediction export

```bash
python evaluate.py model=dinov3 checkpoint=weights/fate_dinov3.pth \
  dataset=sintel root=/data/sintel split=test rendering=final \
  output_dir=outputs/submissions/sintel_final

python evaluate.py model=dav2 checkpoint=weights/fate_dav2.pth \
  dataset=kitti root=/data/kitti/2015 split=testing \
  output_dir=outputs/submissions/kitti
```

For unlabeled splits, `.flo` files and visualizations are saved under `predictions/`
in the output directory. KITTI submission PNGs are saved in `predictions/kitti/`.

## Training options

Single-GPU DAv2 training:

```bash
python train.py model=dav2 recipe=chairs_things \
  backbone_weights=weights/depth_anything_v2_vits.pth \
  datasets.chairs=/data/FlyingChairs datasets.things=/data/FlyingThings3D \
  batch_size=1 workers=2 output_dir=outputs/dav2_ct
```

`batch_size` is global and must be divisible by the number of processes. Changing it
changes the training recipe, as there is no gradient accumulation. To reduce GPU
memory, set `checkpoint_grouping=true` for a stage, e.g.
`recipe.stages.1.checkpoint_grouping=true` for Things in `chairs_things`; this
recomputes activations without changing the objective. Other settings are in
[configs/train.yaml](../configs/train.yaml) and [configs/recipe/](../configs/recipe).

## Resuming and initialization

`resume=.../latest.pth` restores the full training state and requires the original
settings, including GPU and worker counts. Because of data-loader prefetching, a
resumed run may not be bitwise identical to an uninterrupted one.

`initialize=...` loads model weights only and starts a new optimizer schedule. For
example, to start Things from a DINOv3 Chairs checkpoint:

```bash
torchrun --standalone --nproc_per_node=8 train.py model=dinov3 recipe=chairs_things \
  initialize=outputs/dinov3_ct/chairs/050000.pth start_stage=things \
  datasets.things=/data/FlyingThings3D output_dir=outputs/dinov3_things
```

FATE checkpoints include the backbone, so neither option needs `backbone_weights`.

## CPU inference

Install the CPU build of PyTorch instead of the CUDA build in the README:

```bash
python -m pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cpu
```

Then add `device=cpu` to inference or evaluation commands.
