use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Context;
use axum::{
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use clap::Parser;
use serde::{Deserialize, Serialize};
use tracing::{error, info};
use tracing_subscriber::EnvFilter;
use vcore_rust::metrics::InferenceMetrics;
use vcore_rust::{size_position, ArtifactSummary, SizingConfig};

#[derive(Debug, Parser)]
struct Args {
    #[arg(long, default_value = "127.0.0.1:8080")]
    bind: SocketAddr,
    #[arg(long)]
    manifest: Option<PathBuf>,
    #[arg(long)]
    onnx: Option<PathBuf>,
}

#[derive(Clone)]
struct AppState {
    metrics: Arc<InferenceMetrics>,
    artifact: Option<ArtifactSummary>,
}

#[derive(Debug, Deserialize)]
struct InferenceRequest {
    predicted_vol: f64,
    target_vol: Option<f64>,
    min_weight: Option<f64>,
    max_weight: Option<f64>,
    rounding_decimals: Option<u32>,
    kelly_fraction: Option<f64>,
    fixed_point_scale: Option<i64>,
}

#[derive(Debug, Serialize)]
struct InferenceResponse {
    predicted_vol: f64,
    raw_weight: f64,
    bounded_weight: f64,
    rounded_weight: f64,
    fixed_point_weight: i64,
}

#[derive(Debug, Serialize)]
struct HealthResponse {
    status: &'static str,
}

#[derive(Debug, Serialize)]
struct ArtifactResponse {
    model_name: String,
    version: String,
    feature_names: Vec<String>,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env().add_directive("info".parse().expect("filter")))
        .compact()
        .init();
    let args = Args::parse();
    let loaded_artifact = match (&args.manifest, &args.onnx) {
        (Some(manifest), Some(onnx)) => Some(ArtifactSummary::load(manifest, onnx).context("load artifact")?),
        _ => None,
    };
    let app_state = AppState {
        metrics: Arc::new(InferenceMetrics::new()),
        artifact: loaded_artifact,
    };
    let app = Router::new()
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/artifact", get(artifact))
        .route("/infer", post(infer))
        .with_state(app_state);
    info!(bind = %args.bind, "starting vcore service");
    let listener = tokio::net::TcpListener::bind(args.bind).await?;
    axum::serve(listener, app).await?;
    Ok(())
}

async fn health() -> impl IntoResponse {
    Json(HealthResponse { status: "ok" })
}

async fn metrics(State(state): State<AppState>) -> impl IntoResponse {
    (StatusCode::OK, state.metrics.encode())
}

async fn artifact(State(state): State<AppState>) -> Response {
    match &state.artifact {
        Some(artifact) => {
            let response = ArtifactResponse {
                model_name: artifact.metadata.model_name.clone(),
                version: artifact.metadata.version.clone(),
                feature_names: artifact.metadata.feature_names.clone(),
            };
            Json(response).into_response()
        }
        None => (StatusCode::NOT_FOUND, "artifact not loaded").into_response(),
    }
}

async fn infer(State(state): State<AppState>, Json(request): Json<InferenceRequest>) -> Response {
    let start = std::time::Instant::now();
    let config = SizingConfig {
        target_vol: request.target_vol.unwrap_or(0.10),
        min_weight: request.min_weight.unwrap_or(0.0),
        max_weight: request.max_weight.unwrap_or(2.0),
        rounding_decimals: request.rounding_decimals.unwrap_or(4),
        kelly_fraction: request.kelly_fraction.unwrap_or(1.0),
        fixed_point_scale: request.fixed_point_scale.unwrap_or(10_000),
    };
    match size_position(request.predicted_vol, &config) {
        Ok(decision) => {
            state.metrics.record_inference(start.elapsed().as_secs_f64());
            info!(
                predicted_vol = request.predicted_vol,
                raw_weight = decision.raw_weight,
                bounded_weight = decision.bounded_weight,
                rounded_weight = decision.rounded_weight,
                fixed_point_weight = decision.fixed_point_weight,
                "inference decision"
            );
            Json(InferenceResponse {
                predicted_vol: decision.predicted_vol,
                raw_weight: decision.raw_weight,
                bounded_weight: decision.bounded_weight,
                rounded_weight: decision.rounded_weight,
                fixed_point_weight: decision.fixed_point_weight,
            })
            .into_response()
        }
        Err(err) => {
            state.metrics.record_failure();
            error!(error = %err, "inference failed");
            (StatusCode::BAD_REQUEST, err.to_string()).into_response()
        }
    }
}
