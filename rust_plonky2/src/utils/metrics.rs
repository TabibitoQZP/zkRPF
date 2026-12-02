use crate::prelude::*;
use std::fs;

#[derive(Debug, Clone)]
pub struct ProofMetrics {
    pub backend: &'static str,
    pub proof: &'static str,
    pub records: usize,
    pub batch_size: Option<usize>,
    pub slots: Option<usize>,
    pub dim: usize,
    pub raw_dim: Option<usize>,
    pub reduced_dim: Option<usize>,
    pub depth: Option<usize>,
    pub bind_reduced_vectors: Option<bool>,
    pub synthesis_ms: f64,
    pub build_ms: f64,
    pub prove_ms: f64,
    pub compress_ms: f64,
    pub verify_ms: f64,
    pub proof_bytes: usize,
    pub verified: bool,
    pub public_inputs: usize,
    pub logical_gates: usize,
    pub degree_bits: usize,
    pub rss_kb: u64,
    pub peak_rss_kb: u64,
}

pub fn time<T, E>(work: impl FnOnce() -> result::Result<T, E>) -> result::Result<(T, f64), E> {
    let start = Instant::now();
    let value = work()?;
    Ok((value, start.elapsed().as_secs_f64() * 1000.0))
}

pub fn time_value<T>(work: impl FnOnce() -> T) -> (T, f64) {
    let start = Instant::now();
    let value = work();
    (value, start.elapsed().as_secs_f64() * 1000.0)
}

pub fn current_rss_kb() -> u64 {
    read_proc_status_kb("VmRSS:")
}

pub fn peak_rss_kb() -> u64 {
    read_proc_status_kb("VmHWM:")
}

fn read_proc_status_kb(key: &str) -> u64 {
    let Ok(status) = fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix(key) {
            let mut parts = rest.split_whitespace();
            return parts
                .next()
                .and_then(|value| value.parse::<u64>().ok())
                .unwrap_or(0);
        }
    }
    0
}
