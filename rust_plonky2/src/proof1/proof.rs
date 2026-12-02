use super::gadgets::{proof1_pca_gadget, proof1_vector_gadget};
use super::gadgets::{CHUNK_DOMAIN, CHUNK_SALT_FIELDS};
use crate::prelude::*;
use crate::utils::input::{add_i64_matrix, add_u64_target, add_u64_vec};
use crate::utils::metrics::{current_rss_kb, peak_rss_kb, time, time_value, ProofMetrics};
use plonky2::field::types::Field64;

/// Accepted owner statement, fixed before alpha/beta are sampled.
pub struct RawChunkStatement {
    pub snapshot_id: u64,
    pub chunk_id: u64,
    pub records: usize,
    pub dim: usize,
    pub commitment: u64,
    pub alpha: u64,
    pub betas: Vec<u64>,
}

impl RawChunkStatement {
    pub fn check_public_inputs(&self, public: &[F]) -> Result<F> {
        anyhow::ensure!(
            self.dim == self.betas.len() && public.len() == self.dim + 7,
            "chunk statement shape mismatch"
        );
        let mut expected = vec![self.alpha];
        expected.extend_from_slice(&self.betas);
        let actual: Vec<u64> = public.iter().map(|v| v.to_canonical_u64()).collect();
        anyhow::ensure!(
            actual[..self.dim + 1] == expected,
            "chunk challenge mismatch"
        );
        anyhow::ensure!(
            actual[self.dim + 2..]
                == [
                    self.snapshot_id,
                    self.chunk_id,
                    self.records as u64,
                    self.dim as u64,
                    self.commitment
                ],
            "accepted chunk commitment/metadata mismatch"
        );
        Ok(public[self.dim + 1])
    }
}

/// Owner-side commitment; invoke before choosing fingerprint challenges.
/// Fixed encoding: domain, snapshot, chunk, count, dimension, four salt fields,
/// followed by (payload, coordinates...) for each record. Digest element zero.
pub fn chunk_commitment(
    xs: &[Vec<i64>],
    pis: &[u64],
    snapshot_id: u64,
    chunk_id: u64,
    salt: &[u64],
) -> Result<u64> {
    validate_chunk(xs, pis, snapshot_id, chunk_id, salt)?;
    let mut fields = vec![
        CHUNK_DOMAIN,
        snapshot_id,
        chunk_id,
        xs.len() as u64,
        xs[0].len() as u64,
    ]
    .into_iter()
    .map(F::from_canonical_u64)
    .collect::<Vec<_>>();
    fields.extend(salt.iter().copied().map(F::from_canonical_u64));
    for (pi, x) in pis.iter().zip(xs) {
        fields.push(F::from_canonical_u64(*pi));
        fields.extend(x.iter().copied().map(signed_to_field));
    }
    Ok(PoseidonHash::hash_no_pad(&fields).elements[0].to_canonical_u64())
}

pub(crate) fn validate_chunk(
    xs: &[Vec<i64>],
    pis: &[u64],
    snapshot_id: u64,
    chunk_id: u64,
    salt: &[u64],
) -> Result<()> {
    anyhow::ensure!(
        !xs.is_empty() && !xs[0].is_empty() && xs.len() == pis.len(),
        "empty or mismatched chunk"
    );
    anyhow::ensure!(xs.iter().all(|x| x.len() == xs[0].len()), "ragged chunk");
    anyhow::ensure!(
        salt.len() == CHUNK_SALT_FIELDS,
        "chunk salt requires four field elements"
    );
    anyhow::ensure!(
        [snapshot_id, chunk_id]
            .iter()
            .chain(pis)
            .chain(salt)
            .all(|v| *v < F::ORDER),
        "noncanonical chunk field"
    );
    Ok(())
}

// Proof 1A: vector binding。
//
// shape参数列表:
// N_c: 当前 chunk 内的记录数量。
// K:   当前被绑定向量的维度；可以是原始 x，也可以是外部预处理后的 concat(x,z)。
//
// 证明关系:
// product = prod_i (1 - alpha * pi_i - <betas, xs_i>)。
pub fn proof1_vector_proof(
    xs: Vec<Vec<i64>>, // (N_c,K), 被绑定向量
    pis: Vec<u64>,     // (N_c,), payload / pi
    alpha: u64,        // (1,), 挑战 alpha
    betas: Vec<u64>,   // (K,), 挑战 beta
    snapshot_id: u64,
    chunk_id: u64,
    salt: Vec<u64>,
    commitment: u64, // Verifier's independently accepted owner digest.
) -> Result<ProofMetrics> {
    validate_chunk(&xs, &pis, snapshot_id, chunk_id, &salt)?;
    anyhow::ensure!(betas.len() == xs[0].len(), "challenge dimension mismatch");
    anyhow::ensure!(
        [alpha, commitment]
            .iter()
            .chain(&betas)
            .all(|v| *v < F::ORDER),
        "noncanonical public field"
    );
    let records = xs.len(); // (1,), N_c
    let dim = betas.len(); // (1,), K
    let statement = RawChunkStatement {
        snapshot_id,
        chunk_id,
        records,
        dim,
        commitment,
        alpha,
        betas: betas.clone(),
    };

    run_proof(
        "proof1_vector",
        records,
        dim,
        None,
        None,
        |public| statement.check_public_inputs(public).map(|_| ()),
        || {
            let mut builder = make_builder();
            let mut witness = PartialWitness::new();

            let xs = add_i64_matrix(&mut builder, &mut witness, &xs)?; // (N_c,K), 私有向量 targets
            let pis = add_u64_vec(&mut builder, &mut witness, &pis)?; // (N_c,), 私有 pi targets
            let alpha = add_u64_target(&mut builder, &mut witness, alpha)?; // (1,), 挑战 target，由gadget公开
            let betas = add_u64_vec(&mut builder, &mut witness, &betas)?; // (K,), 挑战 targets，由gadget公开

            let snapshot = add_u64_target(&mut builder, &mut witness, snapshot_id)?;
            let chunk = add_u64_target(&mut builder, &mut witness, chunk_id)?;
            let salt = add_u64_vec(&mut builder, &mut witness, &salt)?;
            let commitment = add_u64_target(&mut builder, &mut witness, commitment)?;
            proof1_vector_gadget(
                &mut builder,
                &xs,
                &pis,
                alpha,
                &betas,
                snapshot,
                chunk,
                &salt,
                commitment,
            );
            Ok((builder, witness))
        },
    )
}

// Proof 1B: PCA relation + vector binding。
//
// shape参数列表:
// N_c: 当前 chunk 内的记录数量。
// D_x: 原始向量维度。
// D_z: 降维 / routing-space 向量维度。
//
// 证明关系:
// - 在电路内计算 z_i = W x_i。
// - product = prod_i (1 - alpha * pi_i - <betas, concat(x_i,z_i)>)。
pub fn proof1_pca_proof(
    xs: Vec<Vec<i64>>, // (N_c,D_x), 原始向量 x
    pis: Vec<u64>,     // (N_c,), payload / pi
    w: Vec<Vec<i64>>,  // (D_z,D_x), 公开降维矩阵 W
    alpha: u64,        // (1,), 挑战 alpha
    betas: Vec<u64>,   // (D_x+D_z,), 挑战 beta
) -> Result<ProofMetrics> {
    let records = xs.len(); // (1,), N_c
    let raw_dim = xs[0].len(); // (1,), D_x
    let reduced_dim = w.len(); // (1,), D_z

    run_proof(
        "proof1_pca",
        records,
        raw_dim + reduced_dim,
        Some(raw_dim),
        Some(reduced_dim),
        |_| Ok(()), // Legacy linear-map microbenchmark, not the hash-bound raw P1.
        || {
            let mut builder = make_builder();
            let mut witness = PartialWitness::new();

            let xs = add_i64_matrix(&mut builder, &mut witness, &xs)?; // (N_c,D_x), 私有 x targets
            let pis = add_u64_vec(&mut builder, &mut witness, &pis)?; // (N_c,), 私有 pi targets
            let w = add_i64_matrix(&mut builder, &mut witness, &w)?; // (D_z,D_x), W targets，由gadget公开
            let alpha = add_u64_target(&mut builder, &mut witness, alpha)?; // (1,), 挑战 target，由gadget公开
            let betas = add_u64_vec(&mut builder, &mut witness, &betas)?; // (D_x+D_z,), 挑战 targets，由gadget公开

            proof1_pca_gadget(&mut builder, &xs, &pis, &w, alpha, &betas);
            Ok((builder, witness))
        },
    )
}

#[derive(Clone)]
pub struct PcaChunkStatement {
    pub snapshot_id: u64, pub chunk_id: u64, pub records: usize,
    pub raw_dim: usize, pub reduced_dim: usize, pub commitment: u64,
    pub model_commitment: u64, pub alpha: u64, pub betas: Vec<u64>,
}

impl PcaChunkStatement {
    pub fn check_public_inputs(&self, public: &[F]) -> Result<F> {
        let k = self.raw_dim + self.reduced_dim;
        anyhow::ensure!(self.betas.len() == k && public.len() == k + 9, "PCA chunk shape mismatch");
        let actual: Vec<_> = public.iter().map(|v| v.to_canonical_u64()).collect();
        let mut prefix = vec![self.alpha]; prefix.extend_from_slice(&self.betas);
        anyhow::ensure!(actual[..k+1] == prefix, "PCA chunk challenge mismatch");
        anyhow::ensure!(actual[k+2..] == [self.snapshot_id, self.chunk_id, self.records as u64,
            self.raw_dim as u64, self.commitment, self.reduced_dim as u64, self.model_commitment],
            "accepted PCA chunk/model mismatch");
        Ok(public[k+1])
    }
}

fn validate_pca_chunk(
    xs: &[Vec<i64>], pis: &[u64], model: &crate::pca::PcaModel,
    salt: &[u64], statement: &PcaChunkStatement,
) -> Result<()> {
    validate_chunk(xs, pis, statement.snapshot_id, statement.chunk_id, salt)?;
    model.validate()?;
    anyhow::ensure!(xs.len() == statement.records && xs[0].len() == statement.raw_dim
        && model.mean.len() == statement.raw_dim && model.w.len() == statement.reduced_dim
        && statement.betas.len() == statement.raw_dim + statement.reduced_dim, "PCA shape mismatch");
    anyhow::ensure!([statement.alpha, statement.commitment, statement.model_commitment].iter()
        .chain(&statement.betas).all(|v| *v < F::ORDER), "noncanonical PCA field");
    Ok(())
}

// The exact integer encoding requires each projected coordinate to fit in 62 signed magnitude bits.
// Most chunks (including uint8 GIST) can discharge this check without computing any z.
fn check_folded_projection_range(xs: &[Vec<i64>], model: &crate::pca::PcaModel) -> Result<()> {
    let max_x = xs.iter().flatten().map(|v| v.unsigned_abs()).max().unwrap_or(0);
    let max_mean = model.mean.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
    let centered_bound = u128::from(max_x) + u128::from(max_mean);
    let fits = model.w.iter().all(|row| {
        let norm: u128 = row.iter().map(|v| u128::from(v.unsigned_abs())).sum();
        norm.saturating_mul(centered_bound) < (1u128 << 62)
    });
    if !fits {
        // Preserve exact validation for unusual inputs with large, canceling terms.
        for x in xs { model.project(x)?; }
    }
    Ok(())
}

pub fn proof1_pca_bound_proof(
    xs: Vec<Vec<i64>>, pis: Vec<u64>, model: crate::pca::PcaModel,
    salt: Vec<u64>, statement: PcaChunkStatement,
) -> Result<ProofMetrics> {
    validate_pca_chunk(&xs, &pis, &model, &salt, &statement)?;
    for x in &xs { model.project(x)?; }
    run_proof("proof1_pca_bound", xs.len(), statement.betas.len(), Some(statement.raw_dim),
        Some(statement.reduced_dim), |public| statement.check_public_inputs(public).map(|_| ()), || {
            let mut b = make_builder(); let mut pw = PartialWitness::new();
            let x = add_i64_matrix(&mut b, &mut pw, &xs)?;
            let pi = add_u64_vec(&mut b, &mut pw, &pis)?;
            let w = add_i64_matrix(&mut b, &mut pw, &model.w)?;
            let mean = crate::utils::input::add_i64_vec(&mut b, &mut pw, &model.mean)?;
            let alpha = add_u64_target(&mut b, &mut pw, statement.alpha)?;
            let beta = add_u64_vec(&mut b, &mut pw, &statement.betas)?;
            let snapshot = add_u64_target(&mut b, &mut pw, statement.snapshot_id)?;
            let chunk = add_u64_target(&mut b, &mut pw, statement.chunk_id)?;
            let salt = add_u64_vec(&mut b, &mut pw, &salt)?;
            let cb = add_u64_target(&mut b, &mut pw, statement.commitment)?;
            let ct = add_u64_target(&mut b, &mut pw, statement.model_commitment)?;
            super::gadgets::proof1_pca_bound_gadget(&mut b, &x, &pi, &w, &mean, alpha,
                &beta, snapshot, chunk, &salt, cb, ct);
            Ok((b, pw))
        })
}

/// Fold the accepted public PCA model into the original transcript challenges.
pub fn proof1_pca_folded_proof(
    xs: Vec<Vec<i64>>, pis: Vec<u64>, model: crate::pca::PcaModel,
    salt: Vec<u64>, statement: PcaChunkStatement,
) -> Result<ProofMetrics> {
    validate_pca_chunk(&xs, &pis, &model, &salt, &statement)?;
    check_folded_projection_range(&xs, &model)?;
    let coefficients = super::folded::FoldedPcaChallenge::derive(
        &model, statement.model_commitment, statement.alpha, &statement.betas)?;
    run_proof("proof1_pca_folded", xs.len(), statement.betas.len(), Some(statement.raw_dim),
        Some(statement.reduced_dim),
        |public| coefficients.check_chunk(public, statement.snapshot_id, statement.chunk_id,
            statement.records, statement.commitment).map(|_| ()),
        || {
            let mut b = make_builder();
            let mut pw = PartialWitness::new();
            let x = add_i64_matrix(&mut b, &mut pw, &xs)?;
            let pi = add_u64_vec(&mut b, &mut pw, &pis)?;
            let alpha = add_u64_target(&mut b, &mut pw, statement.alpha)?;
            let weights = add_u64_vec(&mut b, &mut pw, coefficients.weights())?;
            let snapshot = add_u64_target(&mut b, &mut pw, statement.snapshot_id)?;
            let chunk = add_u64_target(&mut b, &mut pw, statement.chunk_id)?;
            let salt = add_u64_vec(&mut b, &mut pw, &salt)?;
            let cb = add_u64_target(&mut b, &mut pw, statement.commitment)?;
            let intercept = add_u64_target(&mut b, &mut pw, coefficients.intercept())?;
            super::gadgets::proof1_pca_folded_gadget(&mut b, &x, &pi, alpha, &weights,
                intercept, snapshot, chunk, &salt, cb);
            Ok((b, pw))
        })
}

/* ==================== 证明运行与 benchmark 辅助，不属于核心约束 ==================== */

// build_circuit 是一次性闭包，用来把具体输入映射成电路和 witness。
fn run_proof(
    proof: &'static str,
    records: usize,
    dim: usize,
    raw_dim: Option<usize>,
    reduced_dim: Option<usize>,
    check_statement: impl FnOnce(&[F]) -> Result<()>,
    build_circuit: impl FnOnce() -> Result<(CircuitBuilder<F, D>, PartialWitness<F>)>,
) -> Result<ProofMetrics> {
    let ((builder, witness), synthesis_ms) = time(build_circuit)?;
    let logical_gates = builder.num_gates(); // (1,), Plonky2 逻辑 gate 数

    let (circuit, build_ms) = time_value(|| builder.build::<C>());
    let public_inputs = circuit.common.num_public_inputs; // (1,), public input 个数
    let degree_bits = circuit.common.degree_bits(); // (1,), padded circuit size 的 log2

    let (proof_value, prove_ms) = time(|| circuit.prove(witness))?;
    let checked_public = proof_value.public_inputs.clone();
    let ((compressed, proof_bytes), compress_ms) = time(|| {
        let compressed = circuit.compress(proof_value)?;
        let proof_bytes = compressed.to_bytes().len();
        Ok::<_, anyhow::Error>((compressed, proof_bytes))
    })?;
    let (_, verify_ms) = time(|| {
        circuit.verify_compressed(compressed)?;
        check_statement(&checked_public)
    })?;

    Ok(ProofMetrics {
        backend: "plonky2",
        proof,
        records,
        batch_size: None,
        slots: None,
        dim,
        raw_dim,
        reduced_dim,
        depth: None,
        bind_reduced_vectors: None,
        synthesis_ms,
        build_ms,
        prove_ms,
        compress_ms,
        verify_ms,
        proof_bytes,
        verified: true,
        public_inputs,
        logical_gates,
        degree_bits,
        rss_kb: current_rss_kb(),
        peak_rss_kb: peak_rss_kb(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folded_integer_range_handles_bounds_and_cancellation() -> Result<()> {
        let model = crate::pca::PcaModel { mean: vec![0, 0], w: vec![vec![1, -1]] };
        check_folded_projection_range(&[vec![253, 255]], &model)?;
        check_folded_projection_range(&[vec![i64::MAX, i64::MAX]], &model)?;
        assert!(check_folded_projection_range(&[vec![1i64 << 62, 0]], &model).is_err());
        Ok(())
    }

    #[test]
    fn proof1_vector_runs() -> Result<()> {
        let xs = vec![vec![1, -2], vec![3, 4]]; // (N_c=2,K=2), 被绑定向量
        let pis = vec![7, 11]; // (N_c=2,), payload / pi
        let alpha = 5; // (1,), 挑战 alpha
        let betas = vec![13, 17]; // (K=2,), 挑战 beta

        let salt = vec![21, 22, 23, 24];
        let commitment = chunk_commitment(&xs, &pis, 101, 3, &salt)?;
        let metrics = proof1_vector_proof(xs, pis, alpha, betas, 101, 3, salt, commitment)?;
        assert_eq!(metrics.backend, "plonky2");
        assert_eq!(metrics.proof, "proof1_vector");
        assert_eq!(metrics.records, 2);
        assert_eq!(metrics.dim, 2);
        assert_eq!(metrics.public_inputs, 9);
        Ok(())
    }

    #[test]
    fn chunk_hash_rejects_changed_openings() -> Result<()> {
        let original_x = vec![vec![1, -2], vec![3, 4]];
        let original_p = vec![7, 11];
        let original_salt = vec![21, 22, 23, 24];
        let c = chunk_commitment(&original_x, &original_p, 101, 3, &original_salt)?;
        for case in 0..7 {
            let (mut xs, mut pis, mut salt) = (
                original_x.clone(),
                original_p.clone(),
                original_salt.clone(),
            );
            let (mut snapshot, mut chunk, mut digest) = (101, 3, c);
            match case {
                0 => xs[0][0] += 1,
                1 => pis[0] += 1,
                2 => salt[0] += 1,
                3 => snapshot += 1,
                4 => chunk += 1,
                5 => {
                    xs.swap(0, 1);
                    pis.swap(0, 1);
                }
                _ => digest ^= 1,
            }
            // Exercise the circuit directly: no native hash equality precheck.
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                proof1_vector_proof(xs, pis, 5, vec![13, 17], snapshot, chunk, salt, digest)
            }));
            assert!(
                !matches!(result, Ok(Ok(_))),
                "tampered opening accepted: {case}"
            );
        }
        Ok(())
    }

    #[test]
    fn chunk_statement_rejects_substitution_and_replay() -> Result<()> {
        let mut statement = RawChunkStatement {
            snapshot_id: 101,
            chunk_id: 3,
            records: 2,
            dim: 2,
            commitment: 123,
            alpha: 5,
            betas: vec![13, 17],
        };
        let public: Vec<F> = [5, 13, 17, 42, 101, 3, 2, 2, 123]
            .into_iter()
            .map(F::from_canonical_u64)
            .collect();
        assert_eq!(
            statement.check_public_inputs(&public)?,
            F::from_canonical_u64(42)
        );
        for index in [0, 1, 2, 4, 5, 6, 7, 8] {
            let mut changed = public.clone();
            changed[index] += F::ONE;
            assert!(statement.check_public_inputs(&changed).is_err());
        }
        statement.commitment += 1;
        assert!(statement.check_public_inputs(&public).is_err());
        assert!(chunk_commitment(&[], &[], 101, 3, &[1, 2, 3, 4]).is_err());
        assert!(chunk_commitment(&[vec![1]], &[F::ORDER], 101, 3, &[1, 2, 3, 4]).is_err());
        Ok(())
    }

    #[test]
    fn proof1_pca_runs() -> Result<()> {
        let xs = vec![vec![1, 2], vec![3, 4]]; // (N_c=2,D_x=2), 原始向量 x
        let w = vec![vec![2, 1], vec![1, -1]]; // (D_z=2,D_x=2), 降维矩阵 W
        let pis = vec![7, 11]; // (N_c=2,), payload / pi
        let alpha = 5; // (1,), 挑战 alpha
        let betas = vec![13, 17, 19, 23]; // (D_x+D_z=4,), 挑战 beta

        let metrics = proof1_pca_proof(xs, pis, w, alpha, betas)?;
        assert_eq!(metrics.backend, "plonky2");
        assert_eq!(metrics.proof, "proof1_pca");
        assert_eq!(metrics.records, 2);
        assert_eq!(metrics.raw_dim, Some(2));
        assert_eq!(metrics.reduced_dim, Some(2));
        assert_eq!(metrics.public_inputs, 10);
        Ok(())
    }
}
