//! Exact encoded centered linear map. No floating point PCA fitting or rounding is claimed.
use crate::prelude::*;
use anyhow::ensure;

pub const MODEL_DOMAIN: u64 = 0x56495354415043;
pub const ENCODING_VERSION: u64 = 1;

#[derive(Clone)]
pub struct PcaModel {
    pub w: Vec<Vec<i64>>,
    pub mean: Vec<i64>,
}

impl PcaModel {
    pub fn validate(&self) -> Result<()> {
        ensure!(!self.mean.is_empty() && !self.w.is_empty(), "empty PCA model");
        ensure!(self.w.iter().all(|r| r.len() == self.mean.len()), "ragged PCA model");
        Ok(())
    }

    pub fn commitment(&self) -> Result<u64> {
        self.validate()?;
        let mut fields = vec![MODEL_DOMAIN, ENCODING_VERSION, self.mean.len() as u64, self.w.len() as u64]
            .into_iter().map(F::from_canonical_u64).collect::<Vec<_>>();
        fields.extend(self.mean.iter().chain(self.w.iter().flatten()).copied().map(signed_to_field));
        Ok(PoseidonHash::hash_no_pad(&fields).elements[0].to_canonical_u64())
    }

    /// Integer numerator representation z = W(x-mu), without division/rounding.
    /// Reject values outside the signed range before mapping into the field.
    pub fn project(&self, x: &[i64]) -> Result<Vec<i64>> {
        self.validate()?;
        ensure!(x.len() == self.mean.len(), "PCA input dimension mismatch");
        self.w.iter().map(|row| {
            let mut sum = 0i128;
            for ((&a, &v), &mu) in row.iter().zip(x).zip(&self.mean) {
                sum = sum.checked_add((a as i128) * ((v as i128) - (mu as i128)))
                    .ok_or_else(|| anyhow::anyhow!("PCA accumulator overflow"))?;
            }
            ensure!(sum.abs() < (1i128 << 62), "PCA output outside signed encoding bound");
            Ok(sum as i64)
        }).collect()
    }
}

/// Accepted public model and roots come from the construction certificate, not the prover.
pub struct PcaQueryStatement {
    pub model: PcaModel,
    pub model_commitment: u64,
    pub query: Vec<i64>,
    pub pad_distance: u64,
    pub roots: Vec<[u64; 2]>, // [bucket root, routing root] for each accepted tree
}

impl PcaQueryStatement {
    pub fn check_public_inputs(&self, public: &[F]) -> Result<Vec<u64>> {
        ensure!(self.model.commitment()? == self.model_commitment, "accepted PCA model mismatch");
        let zq = self.model.project(&self.query)?;
        let mut expected = self.query.iter().chain(&zq).copied().map(signed_to_field).collect::<Vec<_>>();
        expected.push(F::from_canonical_u64(self.model_commitment));
        expected.push(F::from_canonical_u64(self.pad_distance));
        let prefix = expected.len();
        ensure!(public.len() == prefix + 3 * self.roots.len(), "PCA query statement shape mismatch");
        ensure!(public[..prefix] == expected, "query/model/reduced query mismatch");
        let mut results = Vec::new();
        for (i, roots) in self.roots.iter().enumerate() {
            let start = prefix + i * 3;
            ensure!(public[start].to_canonical_u64() == roots[0]
                && public[start + 1].to_canonical_u64() == roots[1], "accepted index roots mismatch");
            results.push(public[start + 2].to_canonical_u64());
        }
        Ok(results)
    }
}
