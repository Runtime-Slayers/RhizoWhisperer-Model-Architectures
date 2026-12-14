#!/usr/bin/env python3
"""Export all RHIZO-NET segmentation models to ONNX and write model_manifest.json."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rhizo_architectures import (
    RhizoUNet,
    RhizoAttentionNet,
    DualStreamRootNet,
    RhizoHybridTransformer,
    count_parameters,
)
from rhizo_architectures.onnx_utils import export_model_to_onnx


def main():
    onnx_dir = ROOT / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    models = {
        "rhizo_unet": RhizoUNet(in_channels=3, out_channels=1),
        "rhizo_attention_net": RhizoAttentionNet(in_channels=3, out_channels=1),
        "dual_stream_root_net": DualStreamRootNet(in_channels=3, out_channels=1),
        "rhizo_hybrid_transformer": RhizoHybridTransformer(in_channels=3, out_channels=1, embed_dim=48, depth=2),
    }

    manifest = {"opset": 17, "input_normalization": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}, "models": {}}

    for name, model in models.items():
        out_file = onnx_dir / f"{name}.onnx"
        print(f"Exporting {name} ({count_parameters(model):,} params) -> {out_file}...")
        info = export_model_to_onnx(model, out_file, input_shape=(1, 3, 256, 256), opset_version=17)
        info["params"] = count_parameters(model)
        manifest["models"][name] = info
        print(f"  Done: {info['size_bytes'] / (1024*1024):.2f} MB | parity={info['parity_max_diff']}")

    manifest_path = onnx_dir / "model_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Manifest written to {manifest_path}")


if __name__ == "__main__":
    main()
