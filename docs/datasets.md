# Dataset preparation

Training uses FlyingChairs and FlyingThings3D, plus TartanAir for
`tar_chairs_things`. Evaluation uses Sintel and KITTI 2015. Replace `/data` below
with your storage path, keeping the structure under each root.

## Training datasets

### FlyingChairs

From the [official FlyingChairs page](https://lmb.informatik.uni-freiburg.de/resources/datasets/FlyingChairs.en.html),
download the original **FlyingChairs** dataset (not FlyingChairs2) and its
**train-validation split**, saved as `chairs_split.txt`:

```text
/data/FlyingChairs/
├── chairs_split.txt
└── FlyingChairs_release/
    └── data/
        ├── 00001_img1.ppm
        ├── 00001_img2.ppm
        ├── 00001_flow.flo
        └── ...
```

Set `datasets.chairs=/data/FlyingChairs` (22,232 training pairs).

### FlyingThings3D

From the [Scene Flow datasets page](https://lmb.informatik.uni-freiburg.de/resources/datasets/SceneFlowDatasets.en.html),
download the full FlyingThings3D (not the subset): **cleanpass** and **finalpass**
PNG images and **optical flow**. Extract them under one root:

```text
/data/FlyingThings3D/
├── frames_cleanpass/TRAIN/A/0000/left/0006.png
├── frames_finalpass/TRAIN/A/0000/left/0006.png
└── optical_flow/TRAIN/A/0000/
    ├── into_future/left/OpticalFlowIntoFuture_0006_L.pfm
    └── into_past/left/OpticalFlowIntoPast_0006_L.pfm
```

Set `datasets.things=/data/FlyingThings3D`. Training uses both renderings and flow
directions from the left camera of `TRAIN`. Keep complete sequences, including
flow files at the sequence endpoints.

### TartanAir

Download left RGB images, optical flow, and flow masks with
[TartanAir tools](https://github.com/castacks/tartanair_tools), keeping both `Easy`
and `Hard` trajectories:

```bash
git clone https://github.com/castacks/tartanair_tools.git
cd tartanair_tools
python -m pip install boto3 colorama
mkdir -p /data/TartanAir
python download_training.py --output-dir /data/TartanAir --rgb --flow --only-left --unzip
```

```text
/data/TartanAir/
└── environment/
    └── Easy/
        └── P000/
            ├── image_left/
            │   ├── 000000_left.png
            │   └── 000001_left.png
            └── flow/
                ├── 000000_000001_flow.npy
                └── 000000_000001_mask.npy
```

Set `datasets.tartanair=/data/TartanAir`. The downloader requires `unzip` and must
run from its own directory. Keep masks enabled, and return to the FATE checkout
before training.

## Evaluation datasets

### MPI Sintel

From the [Sintel downloads](https://sintel.is.tue.mpg.de/downloads), get the complete
optical-flow archive and extract it:

```text
/data/sintel/
└── training/
    ├── clean/alley_1/frame_0001.png
    ├── final/alley_1/frame_0001.png
    └── flow/alley_1/frame_0001.flo
```

Use `dataset=sintel root=/data/sintel split=training` (1,041 pairs) with
`rendering=clean` or `rendering=final`. For test-set export, use `split=test`.

### KITTI 2015

From the [KITTI 2015 flow benchmark](https://www.cvlibs.net/datasets/kitti/eval_scene_flow.php?benchmark=flow),
download the **color image pairs** and **training ground truth**, and extract them
together:

```text
/data/kitti/2015/
├── training/
│   ├── image_2/
│   │   ├── 000000_10.png
│   │   └── 000000_11.png
│   └── flow_occ/000000_10.png
└── testing/
    └── image_2/
        ├── 000000_10.png
        └── 000000_11.png
```

Use `dataset=kitti root=/data/kitti/2015 split=training` (200 pairs), or
`split=testing` for export.

## Check the loader

To check a dataset layout, run from the FATE checkout:

```python
from fate.data.datasets import evaluation_dataset

dataset = evaluation_dataset("sintel", "/data/sintel", "training", "final")
sample = dataset[0]
print(len(dataset), tuple(sample["image1"].shape), tuple(sample["flow"].shape))
```

Arguments for each dataset:

| Dataset | Root | Labeled splits | Rendering |
|---|---|---|---|
| `chairs` | `/data/FlyingChairs` | `training`, `validation` | Ignored |
| `things` | `/data/FlyingThings3D` | `TRAIN`, `TEST` | `clean`, `final` |
| `tartanair` | `/data/TartanAir` | `training` | Ignored |
| `sintel` | `/data/sintel` | `training` | `clean`, `final` |
| `kitti` | `/data/kitti/2015` | `training` | Ignored |
