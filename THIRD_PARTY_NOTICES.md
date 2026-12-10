# Third-party notices

| Component | Source | License |
|---|---|---|
| Iterative refinement, dense heads, augmentation, coordinate utilities | [WAFT, b152ff1](https://github.com/princeton-vl/WAFT/tree/b152ff1cad1af8c185ee7b141997c48ff3334c87) | BSD-3-Clause; [LICENSE](LICENSE) |
| Soft pooling and broadcasting | [SpixelFCN, ae81e17](https://github.com/fuy34/superpixel_fcn/tree/ae81e171a64dc9ed26a039a1a52b87b5fe744cf1) | MIT; [license](licenses/SpixelFCN.txt) |
| DINOv3 ViT runtime | [DINOv3, 6e50ab2](https://github.com/facebookresearch/dinov3/tree/6e50ab28b75133230b6cc3a846a8adc3c300b27d) | [DINOv3 License Agreement](licenses/DINOv3.txt) |
| DAv2/DINOv2 ViT runtime and patch embedding | [Depth Anything V2, a561b84](https://github.com/DepthAnything/Depth-Anything-V2/tree/a561b849ebae10a6f5ef49e26c83cbbcd36c71bf) | Apache-2.0; [license](licenses/DepthAnythingV2.txt) |
| Flow color visualization | [OpticalFlow_Visualization](https://github.com/tomrunia/OpticalFlow_Visualization) | MIT; [license](licenses/FlowVisualization.txt) |

WAFT components are adapted for learned pixel assignments, unit-space matching,
and shared-assignment dense readout. The dense head preserves odd-sized feature
grids. Pooling and broadcasting retain SpixelFCN's nine-neighbor convention and
operate on the input tensor's device. Augmentation transforms validity masks
along with flow during geometric flips.

Backbone runtime modules are packaged under `fate.backbones`. The DINOv3 code does
not modify global compiler settings at import. The DAv2 runtime uses
standard attention on CPU or when xFormers is unavailable. Original copyright
notices are preserved, including the MIT notice for flow visualization.

Pretrained weights remain subject to their providers' terms. DAv2 support here is
for the Small model. DINOv3 code and derived weights remain subject to the DINOv3
License Agreement. External dependencies retain their respective licenses.
