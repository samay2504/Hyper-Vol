from pathlib import Path
from vcore.export.manifest import build_manifest, save_manifest
from vcore.config import ExportConfig, TrainingConfig
from vcore.training.runner import build_lightning_trainer

# Build manifest with a Path inside hyperparameters
m = build_manifest(
    model_name="m",
    version="0.1",
    data_source="ds",
    feature_names=("a","b"),
    hyperparameters={"path": Path(r"C:\\temp\\test"), "list": [Path(r"C:\\x"), 1]},
    target_definition="t",
    export_config=ExportConfig(),
)
print('manifest dict:', m.to_dict())
# Ensure artifacts dir exists
Path('artifacts').mkdir(exist_ok=True)
save_manifest(Path('artifacts/test_manifest.json'), m)
print('saved manifest to artifacts/test_manifest.json')

# Test trainer max_epochs cast
cfg = TrainingConfig()
# ensure non-default
cfg = TrainingConfig(max_epochs=5)
trainer = build_lightning_trainer(cfg, checkpoint_dir=Path('artifacts'))
print('trainer.max_epochs =', getattr(trainer, 'max_epochs', None))
print('Done')
