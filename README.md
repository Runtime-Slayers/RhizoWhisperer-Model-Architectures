# RhizoWhisperer-Model-Architectures

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python: 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![PyTorch: 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX-Runtime%20v1.16%2B-blue.svg)](https://onnxruntime.ai/)
[![Domain Application Repo](https://img.shields.io/badge/Domain%20Repo-RhizoWhisperer-green.svg)](https://github.com/Runtime-Slayers/RhizoWhisperer)

> **Architecture-defining repository** for **RHIZO-NET**: PyTorch implementations of all segmentation, graph-transformer, and multi-modal fusion models, the topology-preserving & physics-informed loss suite, ONNX export/parity tooling, and per-architecture technical PDFs.
>
> Looking for the domain application (dataset ingestion, GRSR gap repair, `skan` morphometrics, ISRIC SoilGrids, TNAU agronomic engine, CARRS climate simulation, RCS-Flux carbon ROI)? See the companion repository: [`Runtime-Slayers/RhizoWhisperer`](https://github.com/Runtime-Slayers/RhizoWhisperer).

---

## Architecture Suite

| Model | Package Class | Default Config | Key Mechanism |
|---|---|---|---|
| **RhizoUNet** | `rhizo_architectures.RhizoUNet` | `features=[16, 32, 64, 128, 256]` | ELU activations, `AvgPool2d`, additive residual skips, foreground-calibrated confidence |
| **RhizoAttentionNet** | `rhizo_architectures.RhizoAttentionNet` | `features=[24, 48, 96, 192, 384]`, `num_orientations=4`, `kernel_length=11` | Oriented Tubular Attention (`0°, 45°, 90°, 135°` directional ridge filters), MSRFP, RASE, deep supervision |
| **DualStreamRootNet** | `rhizo_architectures.DualStreamRootNet` | `features=[24, 48, 96, 192, 384]`, `scales=(1.0, 2.0, 4.0)` | Spatial RGB stream + Gaussian-initialized Frangi Hessian stream (magnitude-sorted eigenvalues), CSAF gating, dual seg/centerline heads |
| **RhizoHybridTransformer** | `rhizo_architectures.RhizoHybridTransformer` | `embed_dim=48, depth=2, window_size=8, num_queries=4` | Depthwise CNN stem, Topology-Guided PE, W-MSA/SW-MSA with relative position bias, 4 Root Query Tokens |
| **RhizoGraphFormer** | `rhizo_architectures.RhizoGraphFormer` | `in_channels=8, hidden_dim=64, out_channels=128, lpe_k=4` | Normalized Laplacian Positional Encoding (`L_sym`), edge-featured sparse graph attention, mean+max pooling |
| **RootGNNEncoder** | `rhizo_architectures.RootGNNEncoder` | `in_channels=8, hidden_channels=64, out_channels=128, pool="mean"` | PyG `GATConv`/`GCNConv` (plus pure-PyTorch fallback) with `LayerNorm` |
| **RhizoFusionNet** | `rhizo_architectures.RhizoFusionNet` | `num_numerical_features=17, num_classes=5` | Multi-token `CrossModalAttention` (8 feature groups), `LayerNorm`, clamped species/stage embeddings |

---

## Loss Suite (`rhizo_architectures.losses`)

- **`DiceLoss` & `BCEDiceLoss`**: Pixel + overlap loss for extreme foreground sparsity.
- **`FocalLoss`**: Boundary hard-example emphasis ($\alpha=0.25, \gamma=2.0$).
- **`clDiceLoss`**: Morphological min-pooling soft-skeletonization (`soft_skeletonize`) preserving tubular topology.
- **`PhysicsInformedEdaphicTransportLoss` (PIET-Loss)**: Penalizes interior xylem mass-flux divergence residual ($\nabla \cdot \mathbf{J} = -\nabla^2 \sigma(P)$) masked to root channels.
- **`TopologyAwareLoss`**: Composite loss with curriculum scaling factors (`cldice_scale`, `focal_scale`, `piet_scale`).

---

## Installation & Usage

```bash
pip install -e .
```

```python
import torch
from rhizo_architectures import create_model, TopologyAwareLoss

model = create_model("rhizo_attention_net")
x = torch.randn(1, 3, 256, 256)
logits = model(x)
```

### Export ONNX Binaries & Manifest
```bash
python scripts/export_all_onnx.py
```

### Run Unit Tests
```bash
python -m unittest discover -s tests -v
```

---

## Technical Documentation PDFs (`docs/`)
- [`01_Architecture_RhizoUNet.pdf`](docs/01_Architecture_RhizoUNet.pdf)
- [`02_Architecture_RhizoAttentionNet.pdf`](docs/02_Architecture_RhizoAttentionNet.pdf)
- [`03_Architecture_DualStreamRootNet.pdf`](docs/03_Architecture_DualStreamRootNet.pdf)
- [`04_Architecture_RhizoHybridTransformer.pdf`](docs/04_Architecture_RhizoHybridTransformer.pdf)
- [`05_Architecture_RhizoGraphFormer_and_Fusion.pdf`](docs/05_Architecture_RhizoGraphFormer_and_Fusion.pdf)
- [`06_Loss_Suite_and_ONNX_Export.pdf`](docs/06_Loss_Suite_and_ONNX_Export.pdf)

---

## License & Citation
Licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).

```bibtex
@software{sepas1609_architectures,
  title={Runtime-Slayers/RhizoWhisperer-Model-Architectures: RhizoWhisperer_Model_Architectures},
  author={sepas1609},
  publisher={Zenodo},
  doi={10.5281/zenodo.21532219},
  year={2026}
}
```
