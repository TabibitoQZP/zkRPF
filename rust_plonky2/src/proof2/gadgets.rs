use crate::gadgets::comparison::signed_geq_gadget;
use crate::gadgets::hash::hash_scalar_gadget;
use crate::gadgets::public::{register_public_matrix_gadget, register_public_vec_gadget};
use crate::prelude::*;

// Proof 2G-A: hash/raw bucket construction。
//
// shape参数列表:
// B: 当前 proof 同时证明的 bucket 数量。
// S: 每个 bucket 的固定 slot 数。
// D: 原始向量维度，同时也是 routing 维度。
// H: bucket route 深度。
//
// 证明关系:
// - 每个 bucket 的 path parameters hash 后作为 public output。
// - valid bits 为 0/1，valid count 作为 public output。
// - invalid slot 是 canonical dummy。
// - 每个 valid raw vector x 满足公开 route_bits。
// - product = prod Phi(valid,pi,x)，作为 public output。
// - bucket_hash = H(valid,pi,x)，作为 public output。
#[allow(clippy::too_many_arguments)]
pub fn proof2_hash_raw_gadget(
    builder: &mut CircuitBuilder<F, D>,
    valids: &[Vec<Target>],                  // (B,S), valid bit
    payloads: &[Vec<Target>],                // (B,S), payload / pi
    raw_vectors: &[Vec<Vec<Target>>],        // (B,S,D), 原始向量 x
    projection_vectors: &[Vec<Vec<Target>>], // (B,H,D), path 投影向量
    thresholds: &[Vec<Target>],              // (B,H), path 阈值
    threshold_payloads: &[Vec<Target>],      // threshold key payload, same shape as thresholds
    route_bits: &[Vec<Target>],              // (B,H), 公开 bucket route bits
    dummy_payload: Target,                   // (1,), 公开 dummy payload
    alpha: Target,                           // (1,), 公开挑战 alpha
    betas: &[Target],                        // (D,), 公开挑战 beta
) {
    register_public_matrix_gadget(builder, route_bits);
    builder.register_public_input(dummy_payload);
    builder.register_public_input(alpha);
    register_public_vec_gadget(builder, betas);

    for b in 0..valids.len() {
        let (product, bucket_hash) = constrain_hash_raw_bucket_gadget(
            builder,
            &valids[b],
            &payloads[b],
            &raw_vectors[b],
            &projection_vectors[b],
            &thresholds[b],
            &threshold_payloads[b],
            &route_bits[b],
            dummy_payload,
            alpha,
            betas,
        );
        builder.register_public_input(product);
        builder.register_public_input(bucket_hash);
    }
}

// Proof 2G-B: hash/PCA bucket construction。
//
// shape参数列表:
// B: 当前 proof 同时证明的 bucket 数量。
// S: 每个 bucket 的固定 slot 数。
// D_x: 原始向量维度。
// D_z: routing-space / 降维向量维度。
// H: bucket route 深度。
//
// 证明关系:
// - routing 使用 materialized z。
// - product = prod Phi(valid,pi,concat(x,z))。
// - bind_reduced_vectors=false 时，bucket_hash 只绑定 (valid,pi,x)。
// - bind_reduced_vectors=true 时，bucket_hash 绑定 (valid,pi,x,z)。
#[allow(clippy::too_many_arguments)]
pub fn proof2_hash_pca_gadget(
    builder: &mut CircuitBuilder<F, D>,
    valids: &[Vec<Target>],                  // (B,S), valid bit
    payloads: &[Vec<Target>],                // (B,S), payload / pi
    raw_vectors: &[Vec<Vec<Target>>],        // (B,S,D_x), 原始向量 x
    reduced_vectors: &[Vec<Vec<Target>>],    // (B,S,D_z), materialized routing 向量 z
    projection_vectors: &[Vec<Vec<Target>>], // (B,H,D_z), path 投影向量
    thresholds: &[Vec<Target>],              // (B,H), path 阈值
    threshold_payloads: &[Vec<Target>],      // threshold key payload, same shape as thresholds
    route_bits: &[Vec<Target>],              // (B,H), 公开 bucket route bits
    dummy_payload: Target,                   // (1,), 公开 dummy payload
    alpha: Target,                           // (1,), 公开挑战 alpha
    betas: &[Target],                        // (D_x+D_z,), 公开挑战 beta
    bind_reduced_vectors: bool,              // (host bool), 是否把 z 纳入 bucket_hash
) {
    register_public_matrix_gadget(builder, route_bits);
    builder.register_public_input(dummy_payload);
    builder.register_public_input(alpha);
    register_public_vec_gadget(builder, betas);

    for b in 0..valids.len() {
        let (product, bucket_hash) = constrain_hash_pca_bucket_gadget(
            builder,
            &valids[b],
            &payloads[b],
            &raw_vectors[b],
            &reduced_vectors[b],
            &projection_vectors[b],
            &thresholds[b],
            &threshold_payloads[b],
            &route_bits[b],
            dummy_payload,
            alpha,
            betas,
            bind_reduced_vectors,
        );
        builder.register_public_input(product);
        builder.register_public_input(bucket_hash);
    }
}

// Proof 2H-A: hybrid/raw bucket construction。
//
// shape参数列表:
// B: 当前 proof 同时证明的 bucket 数量。
// S: 每个 bucket 的固定 slot 数。
// D: 原始向量维度，同时也是 routing 维度。
// H: bucket route 深度。
//
// 证明关系:
// - 与 hash/raw 相同，但不做电路内 bucket hash。
// - 理论边界中 bucket package 由外部 PC/commitment 固定。
#[allow(clippy::too_many_arguments)]
pub fn proof2_hybrid_raw_gadget(
    builder: &mut CircuitBuilder<F, D>,
    valids: &[Vec<Target>],                  // (B,S), valid bit
    payloads: &[Vec<Target>],                // (B,S), payload / pi
    raw_vectors: &[Vec<Vec<Target>>],        // (B,S,D), 原始向量 x
    projection_vectors: &[Vec<Vec<Target>>], // (B,H,D), path 投影向量
    thresholds: &[Vec<Target>],              // (B,H), path 阈值
    threshold_payloads: &[Vec<Target>],      // threshold key payload, same shape as thresholds
    route_bits: &[Vec<Target>],              // (B,H), 公开 bucket route bits
    dummy_payload: Target,                   // (1,), 公开 dummy payload
    alpha: Target,                           // (1,), 公开挑战 alpha
    betas: &[Target],                        // (D,), 公开挑战 beta
) {
    register_public_matrix_gadget(builder, route_bits);
    builder.register_public_input(dummy_payload);
    builder.register_public_input(alpha);
    register_public_vec_gadget(builder, betas);

    for b in 0..valids.len() {
        let product = constrain_hybrid_raw_bucket_gadget(
            builder,
            &valids[b],
            &payloads[b],
            &raw_vectors[b],
            &projection_vectors[b],
            &thresholds[b],
            &threshold_payloads[b],
            &route_bits[b],
            dummy_payload,
            alpha,
            betas,
        );
        builder.register_public_input(product);
    }
}

// Proof 2H-B: hybrid/PCA bucket construction。
//
// shape参数列表:
// B: 当前 proof 同时证明的 bucket 数量。
// S: 每个 bucket 的固定 slot 数。
// D_x: 原始向量维度。
// D_z: routing-space / 降维向量维度。
// H: bucket route 深度。
//
// 证明关系:
// - routing 使用 materialized z。
// - product = prod Phi(valid,pi,concat(x,z))。
// - 理论边界中 bucket package (valid,pi,x,z) 由外部 PC/commitment 固定。
#[allow(clippy::too_many_arguments)]
pub fn proof2_hybrid_pca_gadget(
    builder: &mut CircuitBuilder<F, D>,
    valids: &[Vec<Target>],                  // (B,S), valid bit
    payloads: &[Vec<Target>],                // (B,S), payload / pi
    raw_vectors: &[Vec<Vec<Target>>],        // (B,S,D_x), 原始向量 x
    reduced_vectors: &[Vec<Vec<Target>>],    // (B,S,D_z), materialized routing 向量 z
    projection_vectors: &[Vec<Vec<Target>>], // (B,H,D_z), path 投影向量
    thresholds: &[Vec<Target>],              // (B,H), path 阈值
    threshold_payloads: &[Vec<Target>],      // threshold key payload, same shape as thresholds
    route_bits: &[Vec<Target>],              // (B,H), 公开 bucket route bits
    dummy_payload: Target,                   // (1,), 公开 dummy payload
    alpha: Target,                           // (1,), 公开挑战 alpha
    betas: &[Target],                        // (D_x+D_z,), 公开挑战 beta
) {
    register_public_matrix_gadget(builder, route_bits);
    builder.register_public_input(dummy_payload);
    builder.register_public_input(alpha);
    register_public_vec_gadget(builder, betas);

    for b in 0..valids.len() {
        let product = constrain_hybrid_pca_bucket_gadget(
            builder,
            &valids[b],
            &payloads[b],
            &raw_vectors[b],
            &reduced_vectors[b],
            &projection_vectors[b],
            &thresholds[b],
            &threshold_payloads[b],
            &route_bits[b],
            dummy_payload,
            alpha,
            betas,
        );
        builder.register_public_input(product);
    }
}

#[allow(clippy::too_many_arguments)]
fn constrain_hash_raw_bucket_gadget(
    builder: &mut CircuitBuilder<F, D>,
    valids: &[Target],                  // (S,), valid bit
    payloads: &[Target],                // (S,), payload / pi
    raw_vectors: &[Vec<Target>],        // (S,D), 原始向量 x
    projection_vectors: &[Vec<Target>], // (H,D), path 投影向量
    thresholds: &[Target],              // (H,), path 阈值
    threshold_payloads: &[Target],      // threshold key payload, same shape as thresholds
    route_bits: &[Target],              // (H,), 公开 bucket route bits
    dummy_payload: Target,              // (1,), 公开 dummy payload
    alpha: Target,                      // (1,), 公开挑战 alpha
    betas: &[Target],                   // (D,), 公开挑战 beta
) -> (Target, Target) {
    public_parameter_hashes_gadget(builder, projection_vectors, thresholds, threshold_payloads);
    public_valid_count_gadget(builder, valids);
    constrain_valid_bits_gadget(builder, valids);
    constrain_dummy_vectors_gadget(builder, valids, payloads, raw_vectors, dummy_payload);
    constrain_routing_gadget(
        builder,
        valids,
        payloads,
        raw_vectors,
        projection_vectors,
        thresholds,
        threshold_payloads,
        route_bits,
    );
    let product = fingerprint_product_gadget(builder, valids, payloads, raw_vectors, alpha, betas);
    let bucket_hash = bucket_hash_raw_gadget(builder, valids, payloads, raw_vectors);
    (product, bucket_hash)
}

#[allow(clippy::too_many_arguments)]
fn constrain_hash_pca_bucket_gadget(
    builder: &mut CircuitBuilder<F, D>,
    valids: &[Target],                  // (S,), valid bit
    payloads: &[Target],                // (S,), payload / pi
    raw_vectors: &[Vec<Target>],        // (S,D_x), 原始向量 x
    reduced_vectors: &[Vec<Target>],    // (S,D_z), routing 向量 z
    projection_vectors: &[Vec<Target>], // (H,D_z), path 投影向量
    thresholds: &[Target],              // (H,), path 阈值
    threshold_payloads: &[Target],      // threshold key payload, same shape as thresholds
    route_bits: &[Target],              // (H,), 公开 bucket route bits
    dummy_payload: Target,              // (1,), 公开 dummy payload
    alpha: Target,                      // (1,), 公开挑战 alpha
    betas: &[Target],                   // (D_x+D_z,), 公开挑战 beta
    bind_reduced_vectors: bool,         // (host bool), 是否把 z 纳入 bucket_hash
) -> (Target, Target) {
    public_parameter_hashes_gadget(builder, projection_vectors, thresholds, threshold_payloads);
    public_valid_count_gadget(builder, valids);
    constrain_valid_bits_gadget(builder, valids);
    constrain_dummy_vectors_gadget(builder, valids, payloads, raw_vectors, dummy_payload);
    constrain_dummy_vectors_gadget(builder, valids, payloads, reduced_vectors, dummy_payload);
    constrain_routing_gadget(
        builder,
        valids,
        payloads,
        reduced_vectors,
        projection_vectors,
        thresholds,
        threshold_payloads,
        route_bits,
    );
    let bound_vectors = concat_vectors(raw_vectors, reduced_vectors);
    let product =
        fingerprint_product_gadget(builder, valids, payloads, &bound_vectors, alpha, betas);

    let bucket_hash = if bind_reduced_vectors {
        bucket_hash_with_reduced_gadget(builder, valids, payloads, raw_vectors, reduced_vectors)
    } else {
        bucket_hash_raw_gadget(builder, valids, payloads, raw_vectors)
    };
    (product, bucket_hash)
}

#[allow(clippy::too_many_arguments)]
fn constrain_hybrid_raw_bucket_gadget(
    builder: &mut CircuitBuilder<F, D>,
    valids: &[Target],                  // (S,), valid bit
    payloads: &[Target],                // (S,), payload / pi
    raw_vectors: &[Vec<Target>],        // (S,D), 原始向量 x
    projection_vectors: &[Vec<Target>], // (H,D), path 投影向量
    thresholds: &[Target],              // (H,), path 阈值
    threshold_payloads: &[Target],      // threshold key payload, same shape as thresholds
    route_bits: &[Target],              // (H,), 公开 bucket route bits
    dummy_payload: Target,              // (1,), 公开 dummy payload
    alpha: Target,                      // (1,), 公开挑战 alpha
    betas: &[Target],                   // (D,), 公开挑战 beta
) -> Target {
    public_parameter_hashes_gadget(builder, projection_vectors, thresholds, threshold_payloads);
    public_valid_count_gadget(builder, valids);
    constrain_valid_bits_gadget(builder, valids);
    constrain_dummy_vectors_gadget(builder, valids, payloads, raw_vectors, dummy_payload);
    constrain_routing_gadget(
        builder,
        valids,
        payloads,
        raw_vectors,
        projection_vectors,
        thresholds,
        threshold_payloads,
        route_bits,
    );
    fingerprint_product_gadget(builder, valids, payloads, raw_vectors, alpha, betas)
}

#[allow(clippy::too_many_arguments)]
fn constrain_hybrid_pca_bucket_gadget(
    builder: &mut CircuitBuilder<F, D>,
    valids: &[Target],                  // (S,), valid bit
    payloads: &[Target],                // (S,), payload / pi
    raw_vectors: &[Vec<Target>],        // (S,D_x), 原始向量 x
    reduced_vectors: &[Vec<Target>],    // (S,D_z), routing 向量 z
    projection_vectors: &[Vec<Target>], // (H,D_z), path 投影向量
    thresholds: &[Target],              // (H,), path 阈值
    threshold_payloads: &[Target],      // threshold key payload, same shape as thresholds
    route_bits: &[Target],              // (H,), 公开 bucket route bits
    dummy_payload: Target,              // (1,), 公开 dummy payload
    alpha: Target,                      // (1,), 公开挑战 alpha
    betas: &[Target],                   // (D_x+D_z,), 公开挑战 beta
) -> Target {
    public_parameter_hashes_gadget(builder, projection_vectors, thresholds, threshold_payloads);
    public_valid_count_gadget(builder, valids);
    constrain_valid_bits_gadget(builder, valids);
    constrain_dummy_vectors_gadget(builder, valids, payloads, raw_vectors, dummy_payload);
    constrain_dummy_vectors_gadget(builder, valids, payloads, reduced_vectors, dummy_payload);
    constrain_routing_gadget(
        builder,
        valids,
        payloads,
        reduced_vectors,
        projection_vectors,
        thresholds,
        threshold_payloads,
        route_bits,
    );
    let bound_vectors = concat_vectors(raw_vectors, reduced_vectors);
    fingerprint_product_gadget(builder, valids, payloads, &bound_vectors, alpha, betas)
}

fn public_parameter_hashes_gadget(
    builder: &mut CircuitBuilder<F, D>,
    projection_vectors: &[Vec<Target>], // (H,R), path 投影向量
    thresholds: &[Target],              // (H,), path 阈值
    threshold_payloads: &[Target],      // threshold key payload, same shape as thresholds
) {
    for level in 0..projection_vectors.len() {
        let projection_hash = hash_scalar_gadget(builder, &projection_vectors[level]); // (1,), H(a_t)
        let parameter_hash = hash_scalar_gadget(
            builder,
            &[
                projection_hash,
                thresholds[level],
                threshold_payloads[level],
            ],
        ); // (1,), H(a_t,theta_t)
        builder.register_public_input(projection_hash); // accepted setup digest
        builder.register_public_input(parameter_hash);
    }
}

fn public_valid_count_gadget(
    builder: &mut CircuitBuilder<F, D>,
    valids: &[Target], // (S,), valid bit
) {
    let mut count = builder.zero(); // (1,), sum(valid)
    for valid in valids {
        count = builder.add(count, *valid);
    }
    builder.register_public_input(count);
}

fn constrain_valid_bits_gadget(
    builder: &mut CircuitBuilder<F, D>,
    valids: &[Target], // (S,), valid bit
) {
    let zero = builder.zero(); // (1,), 常数0
    let one = builder.one(); // (1,), 常数1
    for valid in valids {
        let valid_minus_one = builder.sub(*valid, one); // (1,), valid-1
        let check = builder.mul(*valid, valid_minus_one); // (1,), valid(valid-1)
        builder.connect(check, zero);
    }
}

fn constrain_dummy_vectors_gadget(
    builder: &mut CircuitBuilder<F, D>,
    valids: &[Target],       // (S,), valid bit
    payloads: &[Target],     // (S,), payload / pi
    vectors: &[Vec<Target>], // (S,K), raw 或 reduced 向量
    dummy_payload: Target,   // (1,), dummy payload
) {
    let zero = builder.zero(); // (1,), 常数0
    let one = builder.one(); // (1,), 常数1
    for idx in 0..valids.len() {
        let is_dummy = builder.is_equal(payloads[idx], dummy_payload).target;
        let valid_dummy = builder.mul(valids[idx], is_dummy);
        builder.connect(valid_dummy, zero);
        let invalid = builder.sub(one, valids[idx]); // (1,), 1-valid
        let payload_diff = builder.sub(payloads[idx], dummy_payload); // (1,), pi-pi_dummy
        let payload_check = builder.mul(invalid, payload_diff); // (1,), invalid*(pi-pi_dummy)
        builder.connect(payload_check, zero);
        for coord in vectors[idx].iter() {
            let coord_check = builder.mul(invalid, *coord); // (1,), invalid*coord
            builder.connect(coord_check, zero);
        }
    }
}

fn constrain_routing_gadget(
    builder: &mut CircuitBuilder<F, D>,
    valids: &[Target],                  // (S,), valid bit
    payloads: &[Target],                // (S,), record identifiers
    routing_vectors: &[Vec<Target>],    // (S,R), 用于 routing 的向量
    projection_vectors: &[Vec<Target>], // (H,R), path 投影向量
    thresholds: &[Target],              // (H,), path 阈值
    threshold_payloads: &[Target],      // threshold key payload, same shape as thresholds
    route_bits: &[Target],              // (H,), 公开 bucket route bits
) {
    let zero = builder.zero(); // (1,), 常数0
    let one = builder.one(); // (1,), 常数1

    for route_bit in route_bits {
        let bit_minus_one = builder.sub(*route_bit, one); // (1,), route-1
        let bit_check = builder.mul(*route_bit, bit_minus_one); // (1,), route(route-1)
        builder.connect(bit_check, zero);
    }

    // IDs and cut IDs use nonnegative 31-bit integers; the signed difference is bounded.
    for payload in payloads.iter().chain(threshold_payloads.iter()) {
        builder.range_check(*payload, 31);
    }

    for slot in 0..routing_vectors.len() {
        for level in 0..projection_vectors.len() {
            let score =
                dot_product_gadget(builder, &projection_vectors[level], &routing_vectors[slot]); // (1,), <a_t,x>

            let score_ge = signed_geq_gadget(builder, score, thresholds[level]);
            let score_eq = builder.is_equal(score, thresholds[level]).target;
            let payload_ge = signed_geq_gadget(builder, payloads[slot], threshold_payloads[level]);
            let strict_score_gt = builder.sub(score_ge, score_eq);
            let right_ok = builder.mul_add(score_eq, payload_ge, strict_score_gt);
            let left_ok = builder.sub(one, right_ok);
            // Strict lexicographic split. The boundary need not be a real record.
            let route_ok = select_by_bit_gadget(builder, route_bits[level], left_ok, right_ok); // (1,), 当前层是否匹配
            let route_bad = builder.sub(one, route_ok); // (1,), 1-route_ok
            let violation = builder.mul(valids[slot], route_bad); // (1,), valid slot 必须匹配路径
            builder.connect(violation, zero);
        }
    }
}

fn fingerprint_product_gadget(
    builder: &mut CircuitBuilder<F, D>,
    valids: &[Target],       // (S,), valid bit
    payloads: &[Target],     // (S,), payload / pi
    vectors: &[Vec<Target>], // (S,K), 被绑定向量
    alpha: Target,           // (1,), 挑战 alpha
    betas: &[Target],        // (K,), 挑战 beta
) -> Target {
    let mut product = builder.one(); // (1,), bucket product
    for idx in 0..valids.len() {
        let factor = record_fingerprint_factor_gadget(
            builder,
            valids[idx],
            payloads[idx],
            &vectors[idx],
            alpha,
            betas,
        );
        product = builder.mul(product, factor);
    }
    product
}

fn record_fingerprint_factor_gadget(
    builder: &mut CircuitBuilder<F, D>,
    valid: Target,     // (1,), valid bit
    payload: Target,   // (1,), payload / pi
    vector: &[Target], // (K,), 被绑定向量
    alpha: Target,     // (1,), 挑战 alpha
    betas: &[Target],  // (K,), 挑战 beta
) -> Target {
    let mut linear = builder.mul(alpha, payload); // (1,), alpha*pi + <betas,vector>
    for j in 0..vector.len() {
        linear = builder.mul_add(betas[j], vector[j], linear); // (1,), linear += beta_j*vector_j
    }
    let one = builder.one(); // (1,), 常数1
    let valid_factor = builder.sub(one, linear); // (1,), valid slot 的因子
    let diff = builder.sub(valid_factor, one); // (1,), valid_factor-1
    builder.mul_add(valid, diff, one) // (1,), invalid 为1，valid 为 valid_factor
}

fn bucket_hash_raw_gadget(
    builder: &mut CircuitBuilder<F, D>,
    valids: &[Target],           // (S,), valid bit
    payloads: &[Target],         // (S,), payload / pi
    raw_vectors: &[Vec<Target>], // (S,D_x), 原始向量 x
) -> Target {
    let mut record_hashes = Vec::with_capacity(valids.len()); // (S,), record hashes
    for idx in 0..valids.len() {
        let raw_hash = hash_scalar_gadget(builder, &raw_vectors[idx]); // (1,), H(x)
        let record_hash = hash_scalar_gadget(builder, &[valids[idx], payloads[idx], raw_hash]);
        // (1,), H(valid,pi,H(x))
        record_hashes.push(record_hash);
    }
    hash_scalar_gadget(builder, &record_hashes)
}

fn bucket_hash_with_reduced_gadget(
    builder: &mut CircuitBuilder<F, D>,
    valids: &[Target],               // (S,), valid bit
    payloads: &[Target],             // (S,), payload / pi
    raw_vectors: &[Vec<Target>],     // (S,D_x), 原始向量 x
    reduced_vectors: &[Vec<Target>], // (S,D_z), routing 向量 z
) -> Target {
    let mut record_hashes = Vec::with_capacity(valids.len()); // (S,), record hashes
    for idx in 0..valids.len() {
        let raw_hash = hash_scalar_gadget(builder, &raw_vectors[idx]); // (1,), H(x)
        let reduced_hash = hash_scalar_gadget(builder, &reduced_vectors[idx]); // (1,), H(z)
        let record_hash = hash_scalar_gadget(
            builder,
            &[valids[idx], payloads[idx], raw_hash, reduced_hash],
        ); // (1,), H(valid,pi,H(x),H(z))
        record_hashes.push(record_hash);
    }
    hash_scalar_gadget(builder, &record_hashes)
}

fn concat_vectors(
    raw_vectors: &[Vec<Target>],     // (S,D_x), 原始向量 x
    reduced_vectors: &[Vec<Target>], // (S,D_z), routing 向量 z
) -> Vec<Vec<Target>> {
    raw_vectors
        .iter()
        .zip(reduced_vectors.iter())
        .map(|(raw, reduced)| {
            let mut out = Vec::with_capacity(raw.len() + reduced.len()); // (D_x+D_z,), concat(x,z)
            out.extend_from_slice(raw);
            out.extend_from_slice(reduced);
            out
        })
        .collect()
}

fn dot_product_gadget(
    builder: &mut CircuitBuilder<F, D>,
    left: &[Target],  // (K,), 左向量
    right: &[Target], // (K,), 右向量
) -> Target {
    let mut acc = builder.zero(); // (1,), 内积累加器
    for j in 0..left.len() {
        acc = builder.mul_add(left[j], right[j], acc); // (1,), acc += left_j*right_j
    }
    acc
}

fn select_by_bit_gadget(
    builder: &mut CircuitBuilder<F, D>,
    bit: Target,       // (1,), selector
    when_zero: Target, // (1,), bit=0
    when_one: Target,  // (1,), bit=1
) -> Target {
    let diff = builder.sub(when_one, when_zero); // (1,), when_one-when_zero
    builder.mul_add(bit, diff, when_zero)
}
