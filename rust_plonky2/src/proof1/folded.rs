use super::proof::RawChunkStatement;
use crate::{pca::PcaModel, prelude::*};
use anyhow::ensure;
use plonky2::field::types::Field64;

/// Derived by each verifier from its accepted public model and original P1/P2
/// transcript challenges. Reuse the result across all chunks of that construction.
pub struct FoldedPcaChallenge {
    alpha: u64,
    weights: Vec<u64>,
    intercept: u64,
}

impl FoldedPcaChallenge {
    pub fn derive(model: &PcaModel, accepted_model: u64, alpha: u64, betas: &[u64]) -> Result<Self> {
        ensure!(model.commitment()? == accepted_model, "accepted PCA model mismatch");
        let dx = model.mean.len();
        ensure!(betas.len() == dx + model.w.len(), "PCA challenge dimension mismatch");
        ensure!(alpha < F::ORDER && betas.iter().all(|&v| v < F::ORDER), "noncanonical PCA challenge");
        let (beta_x, beta_z) = betas.split_at(dx);
        let mut transpose_product = vec![F::ZERO; dx];
        for (row, &coefficient) in model.w.iter().zip(beta_z) {
            let coefficient = F::from_canonical_u64(coefficient);
            for (out, &w) in transpose_product.iter_mut().zip(row) {
                *out += coefficient * signed_to_field(w);
            }
        }
        let intercept = transpose_product.iter().zip(&model.mean)
            .fold(F::ONE, |c, (&t, &mu)| c + t * signed_to_field(mu));
        let weights = transpose_product.into_iter().zip(beta_x)
            .map(|(t, &b)| (t + F::from_canonical_u64(b)).to_canonical_u64()).collect();
        Ok(Self { alpha, weights, intercept: intercept.to_canonical_u64() })
    }

    pub fn weights(&self) -> &[u64] { &self.weights }
    pub fn intercept(&self) -> u64 { self.intercept }

    pub fn check_chunk(&self, public: &[F], snapshot_id: u64, chunk_id: u64,
                       records: usize, accepted_chunk: u64) -> Result<F> {
        let (intercept, raw_public) = public.split_last().ok_or_else(|| anyhow::anyhow!("empty P1 statement"))?;
        ensure!(intercept.to_canonical_u64() == self.intercept, "PCA intercept mismatch");
        RawChunkStatement { snapshot_id, chunk_id, records, dim: self.weights.len(),
            commitment: accepted_chunk, alpha: self.alpha, betas: self.weights.clone() }
            .check_public_inputs(raw_public)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_intercept_and_authenticated_statement() -> Result<()> {
        let model = PcaModel { w: vec![vec![-1, 2]], mean: vec![1, 0] };
        let digest = model.commitment()?;
        let folded = FoldedPcaChallenge::derive(&model, digest, 3, &[7, 11, 1])?;
        assert_eq!(folded.intercept(), 0);
        assert_eq!(folded.weights(), &[6, 13]);
        let z = model.project(&[2, -3])?;
        let reference = 1 - 3 * 4 - 7 * 2 + 11 * 3 - z[0];
        let public = [3, 6, 13, reference as u64, 10, 2, 1, 2, 77, 0].map(F::from_canonical_u64);
        assert_eq!(folded.check_chunk(&public, 10, 2, 1, 77)?, signed_to_field(reference));
        for i in [0, 1, 2, 4, 5, 6, 7, 8, 9] {
            let mut wrong = public;
            wrong[i] += F::ONE;
            assert!(folded.check_chunk(&wrong, 10, 2, 1, 77).is_err());
        }
        assert!(FoldedPcaChallenge::derive(&model, digest ^ 1, 3, &[7, 11, 1]).is_err());
        let other = FoldedPcaChallenge::derive(&model, digest, 3, &[7, 11, 2])?;
        assert!(other.check_chunk(&public, 10, 2, 1, 77).is_err());
        Ok(())
    }
}
