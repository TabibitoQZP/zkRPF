use super::gadgets::{
    proof2_hash_pca_gadget, proof2_hash_raw_gadget, proof2_hybrid_pca_gadget,
    proof2_hybrid_raw_gadget,
};
use crate::prelude::*;
use crate::utils::input::{add_i64_matrix, add_u64_matrix, add_u64_target, add_u64_vec};
use crate::utils::metrics::{current_rss_kb, peak_rss_kb, time, time_value, ProofMetrics};

// Proof 2G-A: hash/raw bucket construction。
//
// shape参数列表:
// B: 当前 proof 同时证明的 bucket 数量。
// S: 每个 bucket 的固定 slot 数。
// D: 原始向量维度，同时也是 routing 维度。
// H: bucket route 深度。
#[allow(clippy::too_many_arguments)]
pub fn proof2_hash_raw_proof(
    valids: Vec<Vec<u64>>,                  // (B,S), valid bit
    payloads: Vec<Vec<u64>>,                // (B,S), payload / pi
    raw_vectors: Vec<Vec<Vec<i64>>>,        // (B,S,D), 原始向量 x
    projection_vectors: Vec<Vec<Vec<i64>>>, // (B,H,D), path 投影向量
    thresholds: Vec<Vec<i64>>,              // (B,H), path 阈值
    threshold_payloads: Vec<Vec<u64>>,      // threshold key payload, same shape as thresholds
    route_bits: Vec<Vec<u64>>,              // (B,H), 公开 bucket route bits
    dummy_payload: u64,                     // (1,), dummy payload
    alpha: u64,                             // (1,), 挑战 alpha
    betas: Vec<u64>,                        // (D,), 挑战 beta
) -> Result<ProofMetrics> {
    let batch_size = valids.len(); // (1,), B
    let slots = valids[0].len(); // (1,), S
    let dim = betas.len(); // (1,), D
    let depth = route_bits[0].len(); // (1,), H

    run_proof(
        "proof2_hash_raw",
        batch_size,
        slots,
        dim,
        None,
        None,
        depth,
        None,
        || {
            let mut builder = make_builder();
            let mut witness = PartialWitness::new();

            let valids = add_u64_matrix(&mut builder, &mut witness, &valids)?; // (B,S), valid targets
            let payloads = add_u64_matrix(&mut builder, &mut witness, &payloads)?; // (B,S), payload targets
            let raw_vectors = add_i64_tensor3(&mut builder, &mut witness, &raw_vectors)?; // (B,S,D), x targets
            let projection_vectors =
                add_i64_tensor3(&mut builder, &mut witness, &projection_vectors)?; // (B,H,D), projection targets
            let thresholds = add_i64_matrix(&mut builder, &mut witness, &thresholds)?; // (B,H), threshold targets
            let threshold_payloads =
                add_u64_matrix(&mut builder, &mut witness, &threshold_payloads)?; // (B,H), threshold targets
            let route_bits = add_u64_matrix(&mut builder, &mut witness, &route_bits)?; // (B,H), route targets，由gadget公开
            let dummy_payload = add_u64_target(&mut builder, &mut witness, dummy_payload)?; // (1,), 由gadget公开
            let alpha = add_u64_target(&mut builder, &mut witness, alpha)?; // (1,), 由gadget公开
            let betas = add_u64_vec(&mut builder, &mut witness, &betas)?; // (D,), 由gadget公开

            proof2_hash_raw_gadget(
                &mut builder,
                &valids,
                &payloads,
                &raw_vectors,
                &projection_vectors,
                &thresholds,
                &threshold_payloads,
                &route_bits,
                dummy_payload,
                alpha,
                &betas,
            );
            Ok((builder, witness))
        },
    )
}

// Proof 2G-B: hash/PCA bucket construction。
//
// shape参数列表:
// B: 当前 proof 同时证明的 bucket 数量。
// S: 每个 bucket 的固定 slot 数。
// D_x: 原始向量维度。
// D_z: routing-space / 降维向量维度。
// H: bucket route 深度。
#[allow(clippy::too_many_arguments)]
pub fn proof2_hash_pca_proof(
    valids: Vec<Vec<u64>>,                  // (B,S), valid bit
    payloads: Vec<Vec<u64>>,                // (B,S), payload / pi
    raw_vectors: Vec<Vec<Vec<i64>>>,        // (B,S,D_x), 原始向量 x
    reduced_vectors: Vec<Vec<Vec<i64>>>,    // (B,S,D_z), materialized routing 向量 z
    bind_reduced_vectors: bool,             // (host bool), 是否把 z 纳入 bucket_hash
    projection_vectors: Vec<Vec<Vec<i64>>>, // (B,H,D_z), path 投影向量
    thresholds: Vec<Vec<i64>>,              // (B,H), path 阈值
    threshold_payloads: Vec<Vec<u64>>,      // threshold key payload, same shape as thresholds
    route_bits: Vec<Vec<u64>>,              // (B,H), 公开 bucket route bits
    dummy_payload: u64,                     // (1,), dummy payload
    alpha: u64,                             // (1,), 挑战 alpha
    betas: Vec<u64>,                        // (D_x+D_z,), 挑战 beta
) -> Result<ProofMetrics> {
    let batch_size = valids.len(); // (1,), B
    let slots = valids[0].len(); // (1,), S
    let raw_dim = raw_vectors[0][0].len(); // (1,), D_x
    let reduced_dim = reduced_vectors[0][0].len(); // (1,), D_z
    let depth = route_bits[0].len(); // (1,), H

    run_proof(
        if bind_reduced_vectors {
            "proof2_hash_pca_bind_z"
        } else {
            "proof2_hash_pca_raw_hash"
        },
        batch_size,
        slots,
        raw_dim + reduced_dim,
        Some(raw_dim),
        Some(reduced_dim),
        depth,
        Some(bind_reduced_vectors),
        || {
            let mut builder = make_builder();
            let mut witness = PartialWitness::new();

            let valids = add_u64_matrix(&mut builder, &mut witness, &valids)?; // (B,S), valid targets
            let payloads = add_u64_matrix(&mut builder, &mut witness, &payloads)?; // (B,S), payload targets
            let raw_vectors = add_i64_tensor3(&mut builder, &mut witness, &raw_vectors)?; // (B,S,D_x), x targets
            let reduced_vectors = add_i64_tensor3(&mut builder, &mut witness, &reduced_vectors)?; // (B,S,D_z), z targets
            let projection_vectors =
                add_i64_tensor3(&mut builder, &mut witness, &projection_vectors)?; // (B,H,D_z), projection targets
            let thresholds = add_i64_matrix(&mut builder, &mut witness, &thresholds)?; // (B,H), threshold targets
            let threshold_payloads =
                add_u64_matrix(&mut builder, &mut witness, &threshold_payloads)?; // (B,H), threshold targets
            let route_bits = add_u64_matrix(&mut builder, &mut witness, &route_bits)?; // (B,H), route targets，由gadget公开
            let dummy_payload = add_u64_target(&mut builder, &mut witness, dummy_payload)?; // (1,), 由gadget公开
            let alpha = add_u64_target(&mut builder, &mut witness, alpha)?; // (1,), 由gadget公开
            let betas = add_u64_vec(&mut builder, &mut witness, &betas)?; // (D_x+D_z,), 由gadget公开

            proof2_hash_pca_gadget(
                &mut builder,
                &valids,
                &payloads,
                &raw_vectors,
                &reduced_vectors,
                &projection_vectors,
                &thresholds,
                &threshold_payloads,
                &route_bits,
                dummy_payload,
                alpha,
                &betas,
                bind_reduced_vectors,
            );
            Ok((builder, witness))
        },
    )
}

// Proof 2H-A: hybrid/raw bucket construction。
//
// shape参数列表:
// B: 当前 proof 同时证明的 bucket 数量。
// S: 每个 bucket 的固定 slot 数。
// D: 原始向量维度，同时也是 routing 维度。
// H: bucket route 深度。
#[allow(clippy::too_many_arguments)]
pub fn proof2_hybrid_raw_proof(
    valids: Vec<Vec<u64>>,                  // (B,S), valid bit
    payloads: Vec<Vec<u64>>,                // (B,S), payload / pi
    raw_vectors: Vec<Vec<Vec<i64>>>,        // (B,S,D), 原始向量 x
    projection_vectors: Vec<Vec<Vec<i64>>>, // (B,H,D), path 投影向量
    thresholds: Vec<Vec<i64>>,              // (B,H), path 阈值
    threshold_payloads: Vec<Vec<u64>>,      // threshold key payload, same shape as thresholds
    route_bits: Vec<Vec<u64>>,              // (B,H), 公开 bucket route bits
    dummy_payload: u64,                     // (1,), dummy payload
    alpha: u64,                             // (1,), 挑战 alpha
    betas: Vec<u64>,                        // (D,), 挑战 beta
) -> Result<ProofMetrics> {
    let batch_size = valids.len(); // (1,), B
    let slots = valids[0].len(); // (1,), S
    let dim = betas.len(); // (1,), D
    let depth = route_bits[0].len(); // (1,), H

    run_proof(
        "proof2_hybrid_raw",
        batch_size,
        slots,
        dim,
        None,
        None,
        depth,
        None,
        || {
            let mut builder = make_builder();
            let mut witness = PartialWitness::new();

            let valids = add_u64_matrix(&mut builder, &mut witness, &valids)?; // (B,S), valid targets
            let payloads = add_u64_matrix(&mut builder, &mut witness, &payloads)?; // (B,S), payload targets
            let raw_vectors = add_i64_tensor3(&mut builder, &mut witness, &raw_vectors)?; // (B,S,D), x targets
            let projection_vectors =
                add_i64_tensor3(&mut builder, &mut witness, &projection_vectors)?; // (B,H,D), projection targets
            let thresholds = add_i64_matrix(&mut builder, &mut witness, &thresholds)?; // (B,H), threshold targets
            let threshold_payloads =
                add_u64_matrix(&mut builder, &mut witness, &threshold_payloads)?; // (B,H), threshold targets
            let route_bits = add_u64_matrix(&mut builder, &mut witness, &route_bits)?; // (B,H), route targets，由gadget公开
            let dummy_payload = add_u64_target(&mut builder, &mut witness, dummy_payload)?; // (1,), 由gadget公开
            let alpha = add_u64_target(&mut builder, &mut witness, alpha)?; // (1,), 由gadget公开
            let betas = add_u64_vec(&mut builder, &mut witness, &betas)?; // (D,), 由gadget公开

            proof2_hybrid_raw_gadget(
                &mut builder,
                &valids,
                &payloads,
                &raw_vectors,
                &projection_vectors,
                &thresholds,
                &threshold_payloads,
                &route_bits,
                dummy_payload,
                alpha,
                &betas,
            );
            Ok((builder, witness))
        },
    )
}

// Proof 2H-B: hybrid/PCA bucket construction。
//
// shape参数列表:
// B: 当前 proof 同时证明的 bucket 数量。
// S: 每个 bucket 的固定 slot 数。
// D_x: 原始向量维度。
// D_z: routing-space / 降维向量维度。
// H: bucket route 深度。
#[allow(clippy::too_many_arguments)]
pub fn proof2_hybrid_pca_proof(
    valids: Vec<Vec<u64>>,                  // (B,S), valid bit
    payloads: Vec<Vec<u64>>,                // (B,S), payload / pi
    raw_vectors: Vec<Vec<Vec<i64>>>,        // (B,S,D_x), 原始向量 x
    reduced_vectors: Vec<Vec<Vec<i64>>>,    // (B,S,D_z), materialized routing 向量 z
    projection_vectors: Vec<Vec<Vec<i64>>>, // (B,H,D_z), path 投影向量
    thresholds: Vec<Vec<i64>>,              // (B,H), path 阈值
    threshold_payloads: Vec<Vec<u64>>,      // threshold key payload, same shape as thresholds
    route_bits: Vec<Vec<u64>>,              // (B,H), 公开 bucket route bits
    dummy_payload: u64,                     // (1,), dummy payload
    alpha: u64,                             // (1,), 挑战 alpha
    betas: Vec<u64>,                        // (D_x+D_z,), 挑战 beta
) -> Result<ProofMetrics> {
    let batch_size = valids.len(); // (1,), B
    let slots = valids[0].len(); // (1,), S
    let raw_dim = raw_vectors[0][0].len(); // (1,), D_x
    let reduced_dim = reduced_vectors[0][0].len(); // (1,), D_z
    let depth = route_bits[0].len(); // (1,), H

    run_proof(
        "proof2_hybrid_pca",
        batch_size,
        slots,
        raw_dim + reduced_dim,
        Some(raw_dim),
        Some(reduced_dim),
        depth,
        None,
        || {
            let mut builder = make_builder();
            let mut witness = PartialWitness::new();

            let valids = add_u64_matrix(&mut builder, &mut witness, &valids)?; // (B,S), valid targets
            let payloads = add_u64_matrix(&mut builder, &mut witness, &payloads)?; // (B,S), payload targets
            let raw_vectors = add_i64_tensor3(&mut builder, &mut witness, &raw_vectors)?; // (B,S,D_x), x targets
            let reduced_vectors = add_i64_tensor3(&mut builder, &mut witness, &reduced_vectors)?; // (B,S,D_z), z targets
            let projection_vectors =
                add_i64_tensor3(&mut builder, &mut witness, &projection_vectors)?; // (B,H,D_z), projection targets
            let thresholds = add_i64_matrix(&mut builder, &mut witness, &thresholds)?; // (B,H), threshold targets
            let threshold_payloads =
                add_u64_matrix(&mut builder, &mut witness, &threshold_payloads)?; // (B,H), threshold targets
            let route_bits = add_u64_matrix(&mut builder, &mut witness, &route_bits)?; // (B,H), route targets，由gadget公开
            let dummy_payload = add_u64_target(&mut builder, &mut witness, dummy_payload)?; // (1,), 由gadget公开
            let alpha = add_u64_target(&mut builder, &mut witness, alpha)?; // (1,), 由gadget公开
            let betas = add_u64_vec(&mut builder, &mut witness, &betas)?; // (D_x+D_z,), 由gadget公开

            proof2_hybrid_pca_gadget(
                &mut builder,
                &valids,
                &payloads,
                &raw_vectors,
                &reduced_vectors,
                &projection_vectors,
                &thresholds,
                &threshold_payloads,
                &route_bits,
                dummy_payload,
                alpha,
                &betas,
            );
            Ok((builder, witness))
        },
    )
}

/* ==================== 证明运行与 benchmark 辅助，不属于核心约束 ==================== */

fn run_proof(
    proof: &'static str,
    batch_size: usize,
    slots: usize,
    dim: usize,
    raw_dim: Option<usize>,
    reduced_dim: Option<usize>,
    depth: usize,
    bind_reduced_vectors: Option<bool>,
    build_circuit: impl FnOnce() -> Result<(CircuitBuilder<F, D>, PartialWitness<F>)>,
) -> Result<ProofMetrics> {
    let ((builder, witness), synthesis_ms) = time(build_circuit)?;
    let logical_gates = builder.num_gates(); // (1,), Plonky2 逻辑 gate 数

    let (circuit, build_ms) = time_value(|| builder.build::<C>());
    let public_inputs = circuit.common.num_public_inputs; // (1,), public input 个数
    let degree_bits = circuit.common.degree_bits(); // (1,), padded circuit size 的 log2

    let (proof_value, prove_ms) = time(|| circuit.prove(witness))?;
    let ((compressed, proof_bytes), compress_ms) = time(|| {
        let compressed = circuit.compress(proof_value)?;
        let proof_bytes = compressed.to_bytes().len();
        Ok::<_, anyhow::Error>((compressed, proof_bytes))
    })?;
    let (_, verify_ms) = time(|| circuit.verify_compressed(compressed))?;

    Ok(ProofMetrics {
        backend: "plonky2",
        proof,
        records: batch_size * slots,
        batch_size: Some(batch_size),
        slots: Some(slots),
        dim,
        raw_dim,
        reduced_dim,
        depth: Some(depth),
        bind_reduced_vectors,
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

fn add_i64_tensor3(
    builder: &mut CircuitBuilder<F, D>,
    witness: &mut PartialWitness<F>,
    values: &[Vec<Vec<i64>>],
) -> Result<Vec<Vec<Vec<Target>>>> {
    values
        .iter()
        .map(|matrix| add_i64_matrix(builder, witness, matrix))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    type RawCase = (
        Vec<Vec<u64>>,
        Vec<Vec<u64>>,
        Vec<Vec<Vec<i64>>>,
        Vec<Vec<Vec<i64>>>,
        Vec<Vec<i64>>,
        Vec<Vec<u64>>,
        Vec<Vec<u64>>,
        u64,
        u64,
        Vec<u64>,
    );

    type PcaCase = (
        Vec<Vec<u64>>,
        Vec<Vec<u64>>,
        Vec<Vec<Vec<i64>>>,
        Vec<Vec<Vec<i64>>>,
        Vec<Vec<Vec<i64>>>,
        Vec<Vec<i64>>,
        Vec<Vec<u64>>,
        Vec<Vec<u64>>,
        u64,
        u64,
        Vec<u64>,
    );

    fn raw_case() -> RawCase {
        (
            vec![vec![1, 0]],                   // (B=1,S=2), valid bits
            vec![vec![7, 99]],                  // (B=1,S=2), payloads
            vec![vec![vec![1, 2], vec![0, 0]]], // (B=1,S=2,D=2), raw vectors
            vec![vec![vec![1, 0]]],             // (B=1,H=1,D=2), projections
            vec![vec![10]],                     // (B=1,H=1), thresholds
            vec![vec![0]],                      // threshold payloads
            vec![vec![0]],                      // (B=1,H=1), left route
            99,                                 // dummy payload
            5,                                  // alpha
            vec![13, 17],                       // betas
        )
    }

    fn pca_case() -> PcaCase {
        (
            vec![vec![1, 0]],                   // (B=1,S=2), valid bits
            vec![vec![7, 99]],                  // (B=1,S=2), payloads
            vec![vec![vec![1, 2], vec![0, 0]]], // (B=1,S=2,D_x=2), raw vectors
            vec![vec![vec![3, 4], vec![0, 0]]], // (B=1,S=2,D_z=2), reduced vectors
            vec![vec![vec![1, 0]]],             // (B=1,H=1,D_z=2), projections
            vec![vec![10]],                     // (B=1,H=1), thresholds
            vec![vec![0]],                      // threshold payloads
            vec![vec![0]],                      // (B=1,H=1), left route
            99,                                 // dummy payload
            5,                                  // alpha
            vec![13, 17, 19, 23],               // betas over concat(x,z)
        )
    }

    #[test]
    fn proof2_hash_raw_runs() -> Result<()> {
        let (
            valids,
            payloads,
            raw,
            proj,
            thresholds,
            threshold_payloads,
            route,
            dummy,
            alpha,
            betas,
        ) = raw_case();
        let metrics = proof2_hash_raw_proof(
            valids,
            payloads,
            raw,
            proj,
            thresholds,
            threshold_payloads,
            route,
            dummy,
            alpha,
            betas,
        )?;
        assert_eq!(metrics.proof, "proof2_hash_raw");
        assert_eq!(metrics.batch_size, Some(1));
        assert_eq!(metrics.slots, Some(2));
        Ok(())
    }

    #[test]
    fn proof2_hash_pca_runs() -> Result<()> {
        let (
            valids,
            payloads,
            raw,
            reduced,
            proj,
            thresholds,
            threshold_payloads,
            route,
            dummy,
            alpha,
            betas,
        ) = pca_case();
        let metrics = proof2_hash_pca_proof(
            valids,
            payloads,
            raw,
            reduced,
            false,
            proj,
            thresholds,
            threshold_payloads,
            route,
            dummy,
            alpha,
            betas,
        )?;
        assert_eq!(metrics.proof, "proof2_hash_pca_raw_hash");
        assert_eq!(metrics.raw_dim, Some(2));
        assert_eq!(metrics.reduced_dim, Some(2));
        assert_eq!(metrics.bind_reduced_vectors, Some(false));
        Ok(())
    }

    #[test]
    fn proof2_hash_pca_bind_z_runs() -> Result<()> {
        let (
            valids,
            payloads,
            raw,
            reduced,
            proj,
            thresholds,
            threshold_payloads,
            route,
            dummy,
            alpha,
            betas,
        ) = pca_case();
        let metrics = proof2_hash_pca_proof(
            valids,
            payloads,
            raw,
            reduced,
            true,
            proj,
            thresholds,
            threshold_payloads,
            route,
            dummy,
            alpha,
            betas,
        )?;
        assert_eq!(metrics.proof, "proof2_hash_pca_bind_z");
        assert_eq!(metrics.bind_reduced_vectors, Some(true));
        Ok(())
    }

    #[test]
    fn proof2_hybrid_raw_runs() -> Result<()> {
        let (
            valids,
            payloads,
            raw,
            proj,
            thresholds,
            threshold_payloads,
            route,
            dummy,
            alpha,
            betas,
        ) = raw_case();
        let metrics = proof2_hybrid_raw_proof(
            valids,
            payloads,
            raw,
            proj,
            thresholds,
            threshold_payloads,
            route,
            dummy,
            alpha,
            betas,
        )?;
        assert_eq!(metrics.proof, "proof2_hybrid_raw");
        assert_eq!(metrics.batch_size, Some(1));
        assert_eq!(metrics.slots, Some(2));
        Ok(())
    }

    #[test]
    fn proof2_hybrid_pca_runs() -> Result<()> {
        let (
            valids,
            payloads,
            raw,
            reduced,
            proj,
            thresholds,
            threshold_payloads,
            route,
            dummy,
            alpha,
            betas,
        ) = pca_case();
        let metrics = proof2_hybrid_pca_proof(
            valids,
            payloads,
            raw,
            reduced,
            proj,
            thresholds,
            threshold_payloads,
            route,
            dummy,
            alpha,
            betas,
        )?;
        assert_eq!(metrics.proof, "proof2_hybrid_pca");
        assert_eq!(metrics.raw_dim, Some(2));
        assert_eq!(metrics.reduced_dim, Some(2));
        Ok(())
    }
}
