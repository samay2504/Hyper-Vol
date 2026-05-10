from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import torch

from vcore.config import ExportConfig
from vcore.export.manifest import build_manifest, load_manifest
from vcore.export.onnx import export_model_to_onnx
from vcore.models.tcn import VolatilityTCN


def test_tcn_forward_shape_and_positivity() -> None:
    model = VolatilityTCN(input_dim=15, hidden_channels=16, num_levels=2, kernel_size=3, dropout=0.0)
    inputs = torch.randn(3, 8, 15)
    outputs = model(inputs)
    assert outputs.shape == (3,)
    assert torch.all(outputs > 0)


def test_export_to_onnx(tmp_path: Path) -> None:
    model = VolatilityTCN(input_dim=15, hidden_channels=16, num_levels=2, kernel_size=3, dropout=0.0)
    sample = torch.zeros((1, 8, 15), dtype=torch.float32)
    manifest = build_manifest(
        model_name="volatility_tcn",
        version="0.1.0",
        data_source="sample.csv",
        feature_names=tuple(f"f{i}" for i in range(15)),
        hyperparameters={"hidden_channels": 16},
        target_definition="realized_vol",
        export_config=ExportConfig(),
    )
    output_path = tmp_path / "model.onnx"
    export_model_to_onnx(model, sample, output_path=output_path, manifest=manifest)
    assert output_path.exists()
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    manifest_path = output_path.with_suffix(".json")
    loaded = load_manifest(manifest_path)
    assert loaded.model_name == "volatility_tcn"
