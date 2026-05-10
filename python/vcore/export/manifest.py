from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import json
import subprocess

from vcore.config import ExportConfig

__all__ = ["ModelManifest", "build_manifest", "load_manifest", "save_manifest"]


@dataclass(slots=True, frozen=True)
class ModelManifest:
    model_name: str
    version: str
    trained_at: str
    data_source: str
    feature_names: tuple[str, ...]
    hyperparameters: dict[str, object]
    target_definition: str
    git_commit: str | None
    export_format_version: int

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["feature_names"] = list(self.feature_names)

        def _serialize(obj):
            # Convert pathlib.Path (including WindowsPath) to strings so JSON can encode
            if isinstance(obj, Path):
                return str(obj)
            if isinstance(obj, dict):
                return {k: _serialize(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [_serialize(v) for v in obj]
            return obj

        return _serialize(payload)


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return None
    return result.stdout.strip() or None


def build_manifest(
    *,
    model_name: str,
    version: str,
    data_source: str,
    feature_names: tuple[str, ...],
    hyperparameters: dict[str, object],
    target_definition: str,
    export_config: ExportConfig,
) -> ModelManifest:
    return ModelManifest(
        model_name=model_name,
        version=version,
        trained_at=datetime.now(tz=timezone.utc).isoformat(),
        data_source=data_source,
        feature_names=feature_names,
        hyperparameters=hyperparameters,
        target_definition=target_definition,
        git_commit=_git_commit(),
        export_format_version=export_config.export_format_version,
    )


def save_manifest(path: Path, manifest: ModelManifest) -> None:
    path.write_text(json.dumps(manifest.to_dict(), indent=2), encoding="utf-8")


def load_manifest(path: Path) -> ModelManifest:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return ModelManifest(
        model_name=payload["model_name"],
        version=payload["version"],
        trained_at=payload["trained_at"],
        data_source=payload["data_source"],
        feature_names=tuple(payload["feature_names"]),
        hyperparameters=dict(payload["hyperparameters"]),
        target_definition=payload["target_definition"],
        git_commit=payload.get("git_commit"),
        export_format_version=int(payload["export_format_version"]),
    )
