use prometheus::{Encoder, Histogram, HistogramOpts, IntCounter, Registry, TextEncoder};

#[derive(Debug)]
pub struct InferenceMetrics {
    registry: Registry,
    inference_counter: IntCounter,
    failure_counter: IntCounter,
    fallback_counter: IntCounter,
    latency_seconds: Histogram,
}

impl InferenceMetrics {
    pub fn new() -> Self {
        let registry = Registry::new();
        let inference_counter = IntCounter::new("vcore_inference_total", "Total inference decisions").expect("counter");
        let failure_counter = IntCounter::new("vcore_inference_failures_total", "Failed inference decisions").expect("counter");
        let fallback_counter = IntCounter::new("vcore_inference_fallbacks_total", "Fallback inference decisions").expect("counter");
        let latency_seconds = Histogram::with_opts(HistogramOpts::new("vcore_inference_latency_seconds", "Inference latency in seconds")).expect("histogram");
        registry.register(Box::new(inference_counter.clone())).expect("register counter");
        registry.register(Box::new(failure_counter.clone())).expect("register counter");
        registry.register(Box::new(fallback_counter.clone())).expect("register counter");
        registry.register(Box::new(latency_seconds.clone())).expect("register histogram");
        Self {
            registry,
            inference_counter,
            failure_counter,
            fallback_counter,
            latency_seconds,
        }
    }

    pub fn record_inference(&self, latency_seconds: f64) {
        self.inference_counter.inc();
        self.latency_seconds.observe(latency_seconds);
    }

    pub fn record_failure(&self) {
        self.failure_counter.inc();
    }

    pub fn record_fallback(&self) {
        self.fallback_counter.inc();
    }

    pub fn encode(&self) -> String {
        let metric_families = self.registry.gather();
        let mut buffer = Vec::new();
        TextEncoder::new().encode(&metric_families, &mut buffer).expect("encode metrics");
        String::from_utf8(buffer).expect("utf8")
    }
}
