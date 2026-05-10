use anyhow::{bail, ensure, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SizingConfig {
    pub target_vol: f64,
    pub min_weight: f64,
    pub max_weight: f64,
    pub rounding_decimals: u32,
    pub kelly_fraction: f64,
    pub fixed_point_scale: i64,
}

impl Default for SizingConfig {
    fn default() -> Self {
        Self {
            target_vol: 0.10,
            min_weight: 0.0,
            max_weight: 2.0,
            rounding_decimals: 4,
            kelly_fraction: 1.0,
            fixed_point_scale: 10_000,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SizingDecision {
    pub predicted_vol: f64,
    pub raw_weight: f64,
    pub bounded_weight: f64,
    pub rounded_weight: f64,
    pub fixed_point_weight: i64,
}

pub fn size_position(predicted_vol: f64, config: &SizingConfig) -> Result<SizingDecision> {
    ensure!(predicted_vol.is_finite(), "predicted volatility must be finite");
    ensure!(predicted_vol > 0.0, "predicted volatility must be positive");
    ensure!(config.target_vol.is_finite() && config.target_vol > 0.0, "target volatility must be positive");
    ensure!(config.kelly_fraction.is_finite() && config.kelly_fraction > 0.0, "kelly fraction must be positive");
    ensure!(config.max_weight >= config.min_weight, "max_weight must be >= min_weight");
    if !config.fixed_point_scale.is_positive() {
        bail!("fixed_point_scale must be positive");
    }
    let raw_weight = (config.target_vol / predicted_vol) * config.kelly_fraction;
    let bounded_weight = raw_weight.clamp(config.min_weight, config.max_weight);
    let rounded_weight = round_to_decimals(bounded_weight, config.rounding_decimals);
    let fixed_point_weight = (rounded_weight * config.fixed_point_scale as f64).round() as i64;
    Ok(SizingDecision {
        predicted_vol,
        raw_weight,
        bounded_weight,
        rounded_weight,
        fixed_point_weight,
    })
}

fn round_to_decimals(value: f64, decimals: u32) -> f64 {
    let factor = 10_f64.powi(decimals.min(12) as i32);
    (value * factor).round() / factor
}

#[cfg(test)]
mod tests {
    use super::{size_position, SizingConfig};

    #[test]
    fn halves_weight_when_vol_doubles() {
        let config = SizingConfig::default();
        let low = size_position(0.10, &config).expect("low");
        let high = size_position(0.20, &config).expect("high");
        assert!(low.rounded_weight > high.rounded_weight);
        assert!((high.rounded_weight - low.rounded_weight / 2.0).abs() < 1e-4);
    }

    #[test]
    fn clamps_and_rounds_deterministically() {
        let config = SizingConfig {
            target_vol: 0.10,
            min_weight: 0.25,
            max_weight: 1.50,
            rounding_decimals: 2,
            kelly_fraction: 1.0,
            fixed_point_scale: 100,
        };
        let decision = size_position(0.01, &config).expect("decision");
        assert_eq!(decision.rounded_weight, 1.50);
        assert_eq!(decision.fixed_point_weight, 150);
    }
}
