"""ONNX export utilities, single-output wrappers, SHA256 manifest, and ORT parity checks."""

import hashlib
import json
from pathlib import Path
from typing import Dict, Any, Tuple

import torch
import torch.nn as nn


class SingleOutputSegmentationWrapper(nn.Module):
    """Ensures models with optional auxiliary outputs emit a single logit tensor for ONNX."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(x)
        if isinstance(out, tuple):
            return out[0]
        return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def export_model_to_onnx(
    model: nn.Module,
    output_path: Path,
    input_shape: Tuple[int, int, int, int] = (1, 3, 256, 256),
    opset_version: int = 17,
) -> Dict[str, Any]:
    """Export a segmentation model to ONNX and verify with ONNX Runtime if available."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    wrapped = SingleOutputSegmentationWrapper(model).eval()
    dummy_input = torch.randn(*input_shape)

    torch.onnx.export(
        wrapped,
        dummy_input,
        str(output_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input_image"],
        output_names=["segmentation_mask"],
        dynamic_axes={
            "input_image": {0: "batch_size", 2: "height", 3: "width"},
            "segmentation_mask": {0: "batch_size", 2: "height", 3: "width"},
        },
    )

    parity_max_diff = None
    try:
        import onnxruntime as ort
        import numpy as np

        with torch.no_grad():
            ref = wrapped(dummy_input).cpu().numpy()
        sess = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
        ort_out = sess.run(None, {"input_image": dummy_input.cpu().numpy()})[0]
        parity_max_diff = float(np.max(np.abs(ref - ort_out)))
    except ImportError:
        pass

    return {
        "file": output_path.name,
        "size_bytes": output_path.stat().st_size,
        "sha256": sha256_file(output_path),
        "opset_version": opset_version,
        "input_shape_example": list(input_shape),
        "parity_max_diff": parity_max_diff,
    }
