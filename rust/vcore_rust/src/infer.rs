use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactMetadata {
    pub model_name: String,
    pub version: String,
    pub trained_at: String,
    pub data_source: String,
    pub feature_names: Vec<String>,
    pub hyperparameters: serde_json::Value,
    pub target_definition: String,
    pub git_commit: Option<String>,
    pub export_format_version: u32,
}

#[derive(Debug, Clone)]
pub struct ArtifactSummary {
    pub manifest_path: PathBuf,
    pub onnx_path: PathBuf,
    pub metadata: ArtifactMetadata,
}

impl ArtifactSummary {
    pub fn load(manifest_path: impl AsRef<Path>, onnx_path: impl AsRef<Path>) -> Result<Self> {
        let manifest_path = manifest_path.as_ref().to_path_buf();
        let onnx_path = onnx_path.as_ref().to_path_buf();
        let manifest = fs::read_to_string(&manifest_path)
            .with_context(|| format!("failed to read manifest {}", manifest_path.display()))?;
        let metadata: ArtifactMetadata = serde_json::from_str(&manifest)
            .with_context(|| format!("failed to parse manifest {}", manifest_path.display()))?;
        anyhow::ensure!(onnx_path.exists(), "onnx artifact does not exist: {}", onnx_path.display());
        Ok(Self { manifest_path, onnx_path, metadata })
    }
}

#[cfg(test)]
mod tests {
    use super::{ArtifactMetadata, ArtifactSummary};
    use std::fs;

    #[test]
    fn loads_manifest() {
        let dir = std::env::temp_dir().join("vcore_infer_test");
        let _ = fs::create_dir_all(&dir);
        let manifest_path = dir.join("manifest.json");
        let onnx_path = dir.join("model.onnx");
        fs::write(&onnx_path, b"onnx").expect("onnx");
        let metadata = ArtifactMetadata {
            model_name: "volatility_tcn".to_string(),
            version: "0.1.0".to_string(),
            trained_at: "2026-01-01T00:00:00Z".to_string(),
            data_source: "sample.csv".to_string(),
            feature_names: vec!["a".to_string()],
            hyperparameters: serde_json::json!({"hidden_channels": 64}),
            target_definition: "realized_vol".to_string(),
            git_commit: None,
            export_format_version: 1,
        };
        fs::write(&manifest_path, serde_json::to_string(&metadata).expect("json")).expect("manifest");
        let summary = ArtifactSummary::load(&manifest_path, &onnx_path).expect("summary");
        assert_eq!(summary.metadata.model_name, "volatility_tcn");
    }
}
