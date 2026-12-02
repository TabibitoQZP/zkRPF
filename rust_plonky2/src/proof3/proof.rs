use super::gadgets::{
    proof3_hash_pca_gadget, proof3_hash_raw_gadget, proof3_hybrid_pca_gadget,
    proof3_hybrid_raw_gadget,
};
use crate::prelude::*;
use crate::utils::input::{add_i64_matrix, add_i64_vec, add_u64_matrix, add_u64_target};
use crate::utils::metrics::{current_rss_kb, peak_rss_kb, time, time_value, ProofMetrics};

// Proof 3G-A: hash/raw query bucket。
//
// shape参数列表:
// B: 当前 proof 同时证明的 selected bucket 数量。
// S: 每个 selected bucket 的固定 slot 数。
// D: 原始向量维度，同时也是 routing 维度。
// H: routing tree depth。
#[allow(clippy::too_many_arguments)]
pub fn proof3_hash_raw_proof(
    query: Vec<i64>,                        // (D,), 公开 query
    valids: Vec<Vec<u64>>,                  // (B,S), valid bit
    payloads: Vec<Vec<u64>>,                // (B,S), payload / pi
    raw_vectors: Vec<Vec<Vec<i64>>>,        // (B,S,D), 原始向量 x
    projection_vectors: Vec<Vec<Vec<i64>>>, // (B,H,D), path 投影向量
    thresholds: Vec<Vec<i64>>,              // (B,H), path 阈值
    threshold_payloads: Vec<Vec<u64>>,      // threshold key payload, same shape as thresholds
    path_bits: Vec<Vec<u64>>,               // (B,H), hidden selected path
    route_siblings: Vec<Vec<u64>>,          // (B,H), routing tree siblings
    bucket_siblings: Vec<Vec<u64>>,         // (B,H), bucket table siblings
    pad_distance: u64,                      // (1,), invalid slot 距离
) -> Result<ProofMetrics> {
    let batch_size = valids.len(); // (1,), B
    let slots = valids[0].len(); // (1,), S
    let dim = query.len(); // (1,), D
    let depth = path_bits[0].len(); // (1,), H

    run_proof(
        "proof3_hash_raw",
        batch_size,
        slots,
        dim,
        None,
        depth,
        None,
        || {
            let mut builder = make_builder();
            let mut witness = PartialWitness::new();

            let query = add_i64_vec(&mut builder, &mut witness, &query)?; // (D,), query targets
            let valids = add_u64_matrix(&mut builder, &mut witness, &valids)?; // (B,S), valid targets
            let payloads = add_u64_matrix(&mut builder, &mut witness, &payloads)?; // (B,S), payload targets
            let raw_vectors = add_i64_tensor3(&mut builder, &mut witness, &raw_vectors)?; // (B,S,D), x targets
            let projection_vectors =
                add_i64_tensor3(&mut builder, &mut witness, &projection_vectors)?; // (B,H,D), projection targets
            let thresholds = add_i64_matrix(&mut builder, &mut witness, &thresholds)?; // (B,H), threshold targets
            let threshold_payloads =
                add_u64_matrix(&mut builder, &mut witness, &threshold_payloads)?; // (B,H), threshold targets
            let path_bits = add_u64_matrix(&mut builder, &mut witness, &path_bits)?; // (B,H), path targets
            let route_siblings = add_u64_matrix(&mut builder, &mut witness, &route_siblings)?; // (B,H), route sibling targets
            let bucket_siblings = add_u64_matrix(&mut builder, &mut witness, &bucket_siblings)?; // (B,H), bucket sibling targets
            let pad_distance = add_u64_target(&mut builder, &mut witness, pad_distance)?; // (1,), 由gadget公开

            proof3_hash_raw_gadget(
                &mut builder,
                &query,
                &valids,
                &payloads,
                &raw_vectors,
                &projection_vectors,
                &thresholds,
                &threshold_payloads,
                &path_bits,
                &route_siblings,
                &bucket_siblings,
                pad_distance,
            );
            Ok((builder, witness))
        },
    )
}

// Proof 3G-B: hash/PCA query bucket。
//
// shape参数列表:
// B: 当前 proof 同时证明的 selected bucket 数量。
// S: 每个 selected bucket 的固定 slot 数。
// D_x: 原始向量维度。
// D_z: routing-space / 降维 query 维度。
// H: routing tree depth。
#[allow(clippy::too_many_arguments)]
pub fn proof3_hash_pca_proof(
    query: Vec<i64>,                        // (D_x,), 公开 query
    pca_matrix: Vec<Vec<i64>>,              // (D_z,D_x), 公开 routing-space 映射 W
    valids: Vec<Vec<u64>>,                  // (B,S), valid bit
    payloads: Vec<Vec<u64>>,                // (B,S), payload / pi
    raw_vectors: Vec<Vec<Vec<i64>>>,        // (B,S,D_x), 原始向量 x
    reduced_vector_hashes: Vec<Vec<u64>>,   // (B,S), H(z)，仅 bind_reduced_vectors=true 时使用
    bind_reduced_vectors: bool,             // (host bool), bucket hash 是否包含 H(z)
    projection_vectors: Vec<Vec<Vec<i64>>>, // (B,H,D_z), path 投影向量
    thresholds: Vec<Vec<i64>>,              // (B,H), path 阈值
    threshold_payloads: Vec<Vec<u64>>,      // threshold key payload, same shape as thresholds
    path_bits: Vec<Vec<u64>>,               // (B,H), hidden selected path
    route_siblings: Vec<Vec<u64>>,          // (B,H), routing tree siblings
    bucket_siblings: Vec<Vec<u64>>,         // (B,H), bucket table siblings
    pad_distance: u64,                      // (1,), invalid slot 距离
) -> Result<ProofMetrics> {
    let batch_size = valids.len(); // (1,), B
    let slots = valids[0].len(); // (1,), S
    let raw_dim = query.len(); // (1,), D_x
    let reduced_dim = pca_matrix.len(); // (1,), D_z
    let depth = path_bits[0].len(); // (1,), H

    run_proof(
        if bind_reduced_vectors {
            "proof3_hash_pca_bind_z"
        } else {
            "proof3_hash_pca_raw_hash"
        },
        batch_size,
        slots,
        raw_dim,
        Some(reduced_dim),
        depth,
        Some(bind_reduced_vectors),
        || {
            let mut builder = make_builder();
            let mut witness = PartialWitness::new();

            let query = add_i64_vec(&mut builder, &mut witness, &query)?; // (D_x,), query targets
            let pca_matrix = add_i64_matrix(&mut builder, &mut witness, &pca_matrix)?; // (D_z,D_x), W targets
            let valids = add_u64_matrix(&mut builder, &mut witness, &valids)?; // (B,S), valid targets
            let payloads = add_u64_matrix(&mut builder, &mut witness, &payloads)?; // (B,S), payload targets
            let raw_vectors = add_i64_tensor3(&mut builder, &mut witness, &raw_vectors)?; // (B,S,D_x), x targets
            let reduced_vector_hashes =
                add_u64_matrix(&mut builder, &mut witness, &reduced_vector_hashes)?; // (B,S), H(z) targets
            let projection_vectors =
                add_i64_tensor3(&mut builder, &mut witness, &projection_vectors)?; // (B,H,D_z), projection targets
            let thresholds = add_i64_matrix(&mut builder, &mut witness, &thresholds)?; // (B,H), threshold targets
            let threshold_payloads =
                add_u64_matrix(&mut builder, &mut witness, &threshold_payloads)?; // (B,H), threshold targets
            let path_bits = add_u64_matrix(&mut builder, &mut witness, &path_bits)?; // (B,H), path targets
            let route_siblings = add_u64_matrix(&mut builder, &mut witness, &route_siblings)?; // (B,H), route sibling targets
            let bucket_siblings = add_u64_matrix(&mut builder, &mut witness, &bucket_siblings)?; // (B,H), bucket sibling targets
            let pad_distance = add_u64_target(&mut builder, &mut witness, pad_distance)?; // (1,), 由gadget公开

            proof3_hash_pca_gadget(
                &mut builder,
                &query,
                &pca_matrix,
                &valids,
                &payloads,
                &raw_vectors,
                &reduced_vector_hashes,
                bind_reduced_vectors,
                &projection_vectors,
                &thresholds,
                &threshold_payloads,
                &path_bits,
                &route_siblings,
                &bucket_siblings,
                pad_distance,
            );
            Ok((builder, witness))
        },
    )
}

// Proof 3H-A: hybrid/raw query bucket。
#[allow(clippy::too_many_arguments)]
pub fn proof3_hybrid_raw_proof(
    query: Vec<i64>,                        // (D,), 公开 query
    valids: Vec<Vec<u64>>,                  // (B,S), valid bit
    payloads: Vec<Vec<u64>>,                // (B,S), payload / pi
    raw_vectors: Vec<Vec<Vec<i64>>>,        // (B,S,D), 原始向量 x
    projection_vectors: Vec<Vec<Vec<i64>>>, // (B,H,D), path 投影向量
    thresholds: Vec<Vec<i64>>,              // (B,H), path 阈值
    threshold_payloads: Vec<Vec<u64>>,      // threshold key payload, same shape as thresholds
    path_bits: Vec<Vec<u64>>,               // (B,H), 公开 selected path
    pad_distance: u64,                      // (1,), invalid slot 距离
) -> Result<ProofMetrics> {
    let batch_size = valids.len(); // (1,), B
    let slots = valids[0].len(); // (1,), S
    let dim = query.len(); // (1,), D
    let depth = path_bits[0].len(); // (1,), H

    run_proof(
        "proof3_hybrid_raw",
        batch_size,
        slots,
        dim,
        None,
        depth,
        None,
        || {
            let mut builder = make_builder();
            let mut witness = PartialWitness::new();

            let query = add_i64_vec(&mut builder, &mut witness, &query)?; // (D,), query targets
            let valids = add_u64_matrix(&mut builder, &mut witness, &valids)?; // (B,S), valid targets
            let payloads = add_u64_matrix(&mut builder, &mut witness, &payloads)?; // (B,S), payload targets
            let raw_vectors = add_i64_tensor3(&mut builder, &mut witness, &raw_vectors)?; // (B,S,D), x targets
            let projection_vectors =
                add_i64_tensor3(&mut builder, &mut witness, &projection_vectors)?; // (B,H,D), projection targets
            let thresholds = add_i64_matrix(&mut builder, &mut witness, &thresholds)?; // (B,H), threshold targets
            let threshold_payloads =
                add_u64_matrix(&mut builder, &mut witness, &threshold_payloads)?; // (B,H), threshold targets
            let path_bits = add_u64_matrix(&mut builder, &mut witness, &path_bits)?; // (B,H), path targets，由gadget公开
            let pad_distance = add_u64_target(&mut builder, &mut witness, pad_distance)?; // (1,), 由gadget公开

            proof3_hybrid_raw_gadget(
                &mut builder,
                &query,
                &valids,
                &payloads,
                &raw_vectors,
                &projection_vectors,
                &thresholds,
                &threshold_payloads,
                &path_bits,
                pad_distance,
            );
            Ok((builder, witness))
        },
    )
}

// Proof 3H-B: hybrid/PCA query bucket。
#[allow(clippy::too_many_arguments)]
pub fn proof3_hybrid_pca_proof(
    query: Vec<i64>,                        // (D_x,), 公开 query
    pca_matrix: Vec<Vec<i64>>,              // (D_z,D_x), 公开 routing-space 映射 W
    valids: Vec<Vec<u64>>,                  // (B,S), valid bit
    payloads: Vec<Vec<u64>>,                // (B,S), payload / pi
    raw_vectors: Vec<Vec<Vec<i64>>>,        // (B,S,D_x), 原始向量 x
    projection_vectors: Vec<Vec<Vec<i64>>>, // (B,H,D_z), path 投影向量
    thresholds: Vec<Vec<i64>>,              // (B,H), path 阈值
    threshold_payloads: Vec<Vec<u64>>,      // threshold key payload, same shape as thresholds
    path_bits: Vec<Vec<u64>>,               // (B,H), 公开 selected path
    pad_distance: u64,                      // (1,), invalid slot 距离
) -> Result<ProofMetrics> {
    let batch_size = valids.len(); // (1,), B
    let slots = valids[0].len(); // (1,), S
    let raw_dim = query.len(); // (1,), D_x
    let reduced_dim = pca_matrix.len(); // (1,), D_z
    let depth = path_bits[0].len(); // (1,), H

    run_proof(
        "proof3_hybrid_pca",
        batch_size,
        slots,
        raw_dim,
        Some(reduced_dim),
        depth,
        None,
        || {
            let mut builder = make_builder();
            let mut witness = PartialWitness::new();

            let query = add_i64_vec(&mut builder, &mut witness, &query)?; // (D_x,), query targets
            let pca_matrix = add_i64_matrix(&mut builder, &mut witness, &pca_matrix)?; // (D_z,D_x), W targets
            let valids = add_u64_matrix(&mut builder, &mut witness, &valids)?; // (B,S), valid targets
            let payloads = add_u64_matrix(&mut builder, &mut witness, &payloads)?; // (B,S), payload targets
            let raw_vectors = add_i64_tensor3(&mut builder, &mut witness, &raw_vectors)?; // (B,S,D_x), x targets
            let projection_vectors =
                add_i64_tensor3(&mut builder, &mut witness, &projection_vectors)?; // (B,H,D_z), projection targets
            let thresholds = add_i64_matrix(&mut builder, &mut witness, &thresholds)?; // (B,H), threshold targets
            let threshold_payloads =
                add_u64_matrix(&mut builder, &mut witness, &threshold_payloads)?; // (B,H), threshold targets
            let path_bits = add_u64_matrix(&mut builder, &mut witness, &path_bits)?; // (B,H), path targets，由gadget公开
            let pad_distance = add_u64_target(&mut builder, &mut witness, pad_distance)?; // (1,), 由gadget公开

            proof3_hybrid_pca_gadget(
                &mut builder,
                &query,
                &pca_matrix,
                &valids,
                &payloads,
                &raw_vectors,
                &projection_vectors,
                &thresholds,
                &threshold_payloads,
                &path_bits,
                pad_distance,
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
        raw_dim: reduced_dim.map(|_| dim),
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
        Vec<i64>,
        Vec<Vec<u64>>,
        Vec<Vec<u64>>,
        Vec<Vec<Vec<i64>>>,
        Vec<Vec<Vec<i64>>>,
        Vec<Vec<i64>>,
        Vec<Vec<u64>>,
        Vec<Vec<u64>>,
        Vec<Vec<u64>>,
        Vec<Vec<u64>>,
        u64,
    );

    type PcaCase = (
        Vec<i64>,
        Vec<Vec<i64>>,
        Vec<Vec<u64>>,
        Vec<Vec<u64>>,
        Vec<Vec<Vec<i64>>>,
        Vec<Vec<u64>>,
        Vec<Vec<Vec<i64>>>,
        Vec<Vec<i64>>,
        Vec<Vec<u64>>,
        Vec<Vec<u64>>,
        Vec<Vec<u64>>,
        Vec<Vec<u64>>,
        u64,
    );

    fn raw_case() -> RawCase {
        (
            vec![1, 2],                         // (D=2,), query
            vec![vec![1, 0]],                   // (B=1,S=2), valid bits
            vec![vec![7, 99]],                  // (B=1,S=2), payloads
            vec![vec![vec![1, 2], vec![0, 0]]], // (B=1,S=2,D=2), raw vectors
            vec![vec![vec![1, 0]]],             // (B=1,H=1,D=2), projections
            vec![vec![10]],                     // (B=1,H=1), thresholds
            vec![vec![0]],                      // threshold payloads
            vec![vec![0]],                      // (B=1,H=1), left route
            vec![vec![17]],                     // (B=1,H=1), route siblings
            vec![vec![23]],                     // (B=1,H=1), bucket siblings
            1000,                               // pad distance
        )
    }

    fn pca_case() -> PcaCase {
        (
            vec![1, 2],                         // (D_x=2,), query
            vec![vec![1, 0], vec![0, 1]],       // (D_z=2,D_x=2), W
            vec![vec![1, 0]],                   // (B=1,S=2), valid bits
            vec![vec![7, 99]],                  // (B=1,S=2), payloads
            vec![vec![vec![1, 2], vec![0, 0]]], // (B=1,S=2,D_x=2), raw vectors
            vec![vec![31, 37]],                 // (B=1,S=2), H(z) placeholders
            vec![vec![vec![1, 0]]],             // (B=1,H=1,D_z=2), projections
            vec![vec![10]],                     // (B=1,H=1), thresholds
            vec![vec![0]],                      // threshold payloads
            vec![vec![0]],                      // (B=1,H=1), left route
            vec![vec![17]],                     // (B=1,H=1), route siblings
            vec![vec![23]],                     // (B=1,H=1), bucket siblings
            1000,                               // pad distance
        )
    }

    #[test]
    fn proof3_hash_raw_runs() -> Result<()> {
        let (
            query,
            valids,
            payloads,
            raw,
            proj,
            thresholds,
            threshold_payloads,
            path,
            route_sib,
            bucket_sib,
            pad,
        ) = raw_case();
        let metrics = proof3_hash_raw_proof(
            query,
            valids,
            payloads,
            raw,
            proj,
            thresholds,
            threshold_payloads,
            path,
            route_sib,
            bucket_sib,
            pad,
        )?;
        assert_eq!(metrics.proof, "proof3_hash_raw");
        assert_eq!(metrics.batch_size, Some(1));
        Ok(())
    }

    #[test]
    fn proof3_hash_pca_raw_hash_runs() -> Result<()> {
        let (
            query,
            w,
            valids,
            payloads,
            raw,
            reduced_hashes,
            proj,
            thresholds,
            threshold_payloads,
            path,
            route_sib,
            bucket_sib,
            pad,
        ) = pca_case();
        let metrics = proof3_hash_pca_proof(
            query,
            w,
            valids,
            payloads,
            raw,
            reduced_hashes,
            false,
            proj,
            thresholds,
            threshold_payloads,
            path,
            route_sib,
            bucket_sib,
            pad,
        )?;
        assert_eq!(metrics.proof, "proof3_hash_pca_raw_hash");
        assert_eq!(metrics.bind_reduced_vectors, Some(false));
        Ok(())
    }

    #[test]
    fn proof3_hash_pca_bind_z_runs() -> Result<()> {
        let (
            query,
            w,
            valids,
            payloads,
            raw,
            reduced_hashes,
            proj,
            thresholds,
            threshold_payloads,
            path,
            route_sib,
            bucket_sib,
            pad,
        ) = pca_case();
        let metrics = proof3_hash_pca_proof(
            query,
            w,
            valids,
            payloads,
            raw,
            reduced_hashes,
            true,
            proj,
            thresholds,
            threshold_payloads,
            path,
            route_sib,
            bucket_sib,
            pad,
        )?;
        assert_eq!(metrics.proof, "proof3_hash_pca_bind_z");
        assert_eq!(metrics.bind_reduced_vectors, Some(true));
        Ok(())
    }

    #[test]
    fn proof3_hybrid_raw_runs() -> Result<()> {
        let (query, valids, payloads, raw, proj, thresholds, threshold_payloads, path, _, _, pad) =
            raw_case();
        let metrics = proof3_hybrid_raw_proof(
            query,
            valids,
            payloads,
            raw,
            proj,
            thresholds,
            threshold_payloads,
            path,
            pad,
        )?;
        assert_eq!(metrics.proof, "proof3_hybrid_raw");
        Ok(())
    }

    #[test]
    fn proof3_hybrid_pca_runs() -> Result<()> {
        let (
            query,
            w,
            valids,
            payloads,
            raw,
            _,
            proj,
            thresholds,
            threshold_payloads,
            path,
            _,
            _,
            pad,
        ) = pca_case();
        let metrics = proof3_hybrid_pca_proof(
            query,
            w,
            valids,
            payloads,
            raw,
            proj,
            thresholds,
            threshold_payloads,
            path,
            pad,
        )?;
        assert_eq!(metrics.proof, "proof3_hybrid_pca");
        assert_eq!(metrics.raw_dim, Some(2));
        assert_eq!(metrics.reduced_dim, Some(2));
        Ok(())
    }
}
