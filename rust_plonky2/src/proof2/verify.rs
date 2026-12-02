//! Ordinary verifier checks on authenticated P2 public inputs, outside the ZK circuit.
use crate::prelude::*;
use anyhow::ensure;

/// Expected occupancy under recursive floor-left / ceil-right balanced splits.
pub fn expected_leaf_count(mut records: u64, route: &[u64]) -> Result<u64> {
    for &bit in route {
        ensure!(bit <= 1, "invalid route bit");
        let left = records / 2;
        records = if bit == 0 { left } else { records - left };
    }
    Ok(records)
}

pub struct RawBucketStatement {
    pub records: u64,               // total records in the accepted raw snapshot
    pub routes: Vec<Vec<u64>>,      // selected leaf addresses, (B,H)
    pub projections: Vec<Vec<u64>>, // accepted projection digests for those paths, (B,H)
    pub dummy_payload: u64,
    pub alpha: u64,
    pub betas: Vec<u64>,
}

pub struct BucketOutputs {
    pub parameters: Vec<u64>, // H(A,theta,p) for each node on path
    pub product: F,
    pub bucket_hash: u64,
}

impl RawBucketStatement {
    /// Caller also verifies the SNARK, coverage, shared nodes and per-tree product equality.
    pub fn check_public_inputs(&self, inputs: &[F]) -> Result<Vec<BucketOutputs>> {
        ensure!(!self.routes.is_empty(), "empty bucket batch");
        let h = self.routes[0].len();
        let b = self.routes.len();
        ensure!(
            self.routes.iter().all(|r| r.len() == h),
            "inconsistent route depth"
        );
        ensure!(
            self.projections.len() == b && self.projections.iter().all(|p| p.len() == h),
            "projection shape mismatch"
        );
        let prefix = b * h + 2 + self.betas.len();
        ensure!(
            inputs.len() == prefix + b * (2 * h + 3),
            "unexpected raw P2 input layout"
        );
        let public: Vec<u64> = inputs.iter().map(|x| x.to_canonical_u64()).collect();
        let mut expected: Vec<u64> = self.routes.iter().flatten().copied().collect();
        expected.extend([self.dummy_payload, self.alpha]);
        expected.extend_from_slice(&self.betas);
        ensure!(
            public[..prefix] == expected,
            "route/challenge/snapshot mismatch"
        );
        let mut outputs = Vec::new();
        for bucket in 0..b {
            let start = prefix + bucket * (2 * h + 3);
            let mut parameters = Vec::new();
            for level in 0..h {
                ensure!(
                    public[start + 2 * level] == self.projections[bucket][level],
                    "projection setup mismatch"
                );
                parameters.push(public[start + 2 * level + 1]);
            }
            ensure!(
                public[start + 2 * h] == expected_leaf_count(self.records, &self.routes[bucket])?,
                "unbalanced leaf count"
            );
            outputs.push(BucketOutputs {
                parameters,
                product: inputs[start + 2 * h + 1],
                bucket_hash: public[start + 2 * h + 2],
            });
        }
        Ok(outputs)
    }
}
