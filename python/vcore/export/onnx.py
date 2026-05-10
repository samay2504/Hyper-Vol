from __future__ import annotations

from pathlib import Path

import onnx
import torch

from vcore.export.manifest import ModelManifest, save_manifest

__all__ = ["export_model_to_onnx"]


def export_model_to_onnx(
    model: torch.nn.Module,
    sample_input: torch.Tensor,
    *,
    output_path: Path,
    manifest: ModelManifest | None = None,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    torch.onnx.export(
        model,
        sample_input,
        output_path,
        input_names=["features"],
        output_names=["predicted_volatility"],
        opset_version=18,
        dynamic_axes={
            "features": {0: "batch_size", 1: "sequence_length"},
            "predicted_volatility": {0: "batch_size"},
        },
    )
    exported = onnx.load(output_path)
    onnx.checker.check_model(exported)
    if manifest is not None:
        save_manifest(output_path.with_suffix(".json"), manifest)
