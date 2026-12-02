use crate::gadgets::comparison::signed_geq_gadget;
use crate::gadgets::hash::{hash_scalar_gadget, merkle_parent_gadget};
use crate::gadgets::public::{register_public_matrix_gadget, register_public_vec_gadget};
use crate::prelude::*;

// Proof 3G-A: hash/raw query bucket。
//
// shape参数列表:
// B: 当前 proof 同时证明的 selected bucket 数量。
// S: 每个 selected bucket 的固定 slot 数。
// D: 原始向量维度，同时也是 routing 维度。
// H: routing tree depth。
//
// 证明关系:
// - query 公开。
// - path_bits 是 witness，route opening 和 bucket opening 使用同一条隐藏 path。
// - query 在 raw space 中满足 selected path 的 routing 谓词。
// - bucket_root、route_root、result_hash 作为 public output。
#[allow(clippy::too_many_arguments)]
pub fn proof3_hash_raw_gadget(
    builder: &mut CircuitBuilder<F, D>,
    query: &[Target],                        // (D,), 公开 query
    valids: &[Vec<Target>],                  // (B,S), valid bit
    payloads: &[Vec<Target>],                // (B,S), payload / pi
    raw_vectors: &[Vec<Vec<Target>>],        // (B,S,D), 原始向量 x
    projection_vectors: &[Vec<Vec<Target>>], // (B,H,D), path 投影向量
    thresholds: &[Vec<Target>],              // (B,H), path 阈值
    threshold_payloads: &[Vec<Target>],      // threshold key payload, same shape as thresholds
    path_bits: &[Vec<Target>],               // (B,H), hidden selected path
    route_siblings: &[Vec<Target>],          // (B,H), routing tree siblings
    bucket_siblings: &[Vec<Target>],         // (B,H), bucket table siblings
    pad_distance: Target,                    // (1,), invalid slot 距离
) {
    register_public_vec_gadget(builder, query);
    builder.register_public_input(pad_distance);

    for b in 0..valids.len() {
        let (bucket_root, route_root, result_hash) = constrain_hash_bucket_gadget(
            builder,
            query,
            query,
            &valids[b],
            &payloads[b],
            &raw_vectors[b],
            &projection_vectors[b],
            &thresholds[b],
            &threshold_payloads[b],
            &path_bits[b],
            &route_siblings[b],
            &bucket_siblings[b],
            &[],
            false,
            pad_distance,
        );
        builder.register_public_input(bucket_root);
        builder.register_public_input(route_root);
        builder.register_public_input(result_hash);
    }
}

// Proof 3G-B: hash/PCA query bucket。
//
// shape参数列表:
// B: 当前 proof 同时证明的 selected bucket 数量。
// S: 每个 selected bucket 的固定 slot 数。
// D_x: 原始向量维度，distance 在这个空间中计算。
// D_z: routing-space / 降维 query 维度。
// H: routing tree depth。
//
// 证明关系:
// - query 和 W 公开，电路内计算 routing_query = W query。
// - distance/result_hash 仍使用原始 query 和 raw vectors。
// - bind_reduced_vectors=false 时，bucket opening 使用 H(valid,pi,H(x))。
// - bind_reduced_vectors=true 时，bucket opening 使用外部提供的 H(z)，
//   组合为 H(valid,pi,H(x),H(z))；proof3 不重新 hash z 向量。
#[allow(clippy::too_many_arguments)]
pub fn proof3_hash_pca_gadget(
    builder: &mut CircuitBuilder<F, D>,
    query: &[Target],                        // (D_x,), 公开 query
    pca_matrix: &[Vec<Target>],              // (D_z,D_x), 公开 routing-space 映射 W
    valids: &[Vec<Target>],                  // (B,S), valid bit
    payloads: &[Vec<Target>],                // (B,S), payload / pi
    raw_vectors: &[Vec<Vec<Target>>],        // (B,S,D_x), 原始向量 x
    reduced_vector_hashes: &[Vec<Target>],   // (B,S), H(z)，仅 bind_reduced_vectors=true 时使用
    bind_reduced_vectors: bool,              // (host bool), bucket hash 是否包含 H(z)
    projection_vectors: &[Vec<Vec<Target>>], // (B,H,D_z), path 投影向量
    thresholds: &[Vec<Target>],              // (B,H), path 阈值
    threshold_payloads: &[Vec<Target>],      // threshold key payload, same shape as thresholds
    path_bits: &[Vec<Target>],               // (B,H), hidden selected path
    route_siblings: &[Vec<Target>],          // (B,H), routing tree siblings
    bucket_siblings: &[Vec<Target>],         // (B,H), bucket table siblings
    pad_distance: Target,                    // (1,), invalid slot 距离
) {
    register_public_vec_gadget(builder, query);
    register_public_matrix_gadget(builder, pca_matrix);
    builder.register_public_input(pad_distance);

    let routing_query = project_query_gadget(builder, query, pca_matrix); // (D_z,), Wq
    for b in 0..valids.len() {
        let reduced_hashes: &[Target] = if bind_reduced_vectors {
            reduced_vector_hashes[b].as_slice()
        } else {
            &[]
        }; // (S,) 或空，false 分支不会读取
        let (bucket_root, route_root, result_hash) = constrain_hash_bucket_gadget(
            builder,
            query,
            &routing_query,
            &valids[b],
            &payloads[b],
            &raw_vectors[b],
            &projection_vectors[b],
            &thresholds[b],
            &threshold_payloads[b],
            &path_bits[b],
            &route_siblings[b],
            &bucket_siblings[b],
            reduced_hashes,
            bind_reduced_vectors,
            pad_distance,
        );
        builder.register_public_input(bucket_root);
        builder.register_public_input(route_root);
        builder.register_public_input(result_hash);
    }
}

// Proof 3H-A: hybrid/raw query bucket。
//
// shape参数列表:
// B: 当前 proof 同时证明的 selected bucket 数量。
// S: 每个 selected bucket 的固定 slot 数。
// D: 原始向量维度，同时也是 routing 维度。
// H: routing tree depth。
//
// 证明关系:
// - path_bits 公开，因此 hybrid 版本泄漏 bucket path metadata。
// - 不做 Merkle opening；bucket/route package 由外部 PC 语义固定。
// - 每个 bucket 只公开 result_hash。
#[allow(clippy::too_many_arguments)]
pub fn proof3_hybrid_raw_gadget(
    builder: &mut CircuitBuilder<F, D>,
    query: &[Target],                        // (D,), 公开 query
    valids: &[Vec<Target>],                  // (B,S), valid bit
    payloads: &[Vec<Target>],                // (B,S), payload / pi
    raw_vectors: &[Vec<Vec<Target>>],        // (B,S,D), 原始向量 x
    projection_vectors: &[Vec<Vec<Target>>], // (B,H,D), path 投影向量
    thresholds: &[Vec<Target>],              // (B,H), path 阈值
    threshold_payloads: &[Vec<Target>],      // threshold key payload, same shape as thresholds
    path_bits: &[Vec<Target>],               // (B,H), 公开 selected path
    pad_distance: Target,                    // (1,), invalid slot 距离
) {
    register_public_vec_gadget(builder, query);
    builder.register_public_input(pad_distance);

    for b in 0..valids.len() {
        register_public_vec_gadget(builder, &path_bits[b]);
        let result_hash = constrain_hybrid_bucket_gadget(
            builder,
            query,
            query,
            &valids[b],
            &payloads[b],
            &raw_vectors[b],
            &projection_vectors[b],
            &thresholds[b],
            &threshold_payloads[b],
            &path_bits[b],
            pad_distance,
        );
        builder.register_public_input(result_hash);
    }
}

// Proof 3H-B: hybrid/PCA query bucket。
//
// shape参数列表:
// B: 当前 proof 同时证明的 selected bucket 数量。
// S: 每个 selected bucket 的固定 slot 数。
// D_x: 原始向量维度，distance 在这个空间中计算。
// D_z: routing-space / 降维 query 维度。
// H: routing tree depth。
//
// 证明关系:
// - query 和 W 公开，电路内计算 routing_query = W query。
// - path_bits 公开；routing 使用 routing_query。
// - distance/result_hash 仍使用原始 query 和 raw vectors。
#[allow(clippy::too_many_arguments)]
pub fn proof3_hybrid_pca_gadget(
    builder: &mut CircuitBuilder<F, D>,
    query: &[Target],                        // (D_x,), 公开 query
    pca_matrix: &[Vec<Target>],              // (D_z,D_x), 公开 routing-space 映射 W
    valids: &[Vec<Target>],                  // (B,S), valid bit
    payloads: &[Vec<Target>],                // (B,S), payload / pi
    raw_vectors: &[Vec<Vec<Target>>],        // (B,S,D_x), 原始向量 x
    projection_vectors: &[Vec<Vec<Target>>], // (B,H,D_z), path 投影向量
    thresholds: &[Vec<Target>],              // (B,H), path 阈值
    threshold_payloads: &[Vec<Target>],      // threshold key payload, same shape as thresholds
    path_bits: &[Vec<Target>],               // (B,H), 公开 selected path
    pad_distance: Target,                    // (1,), invalid slot 距离
) {
    register_public_vec_gadget(builder, query);
    register_public_matrix_gadget(builder, pca_matrix);
    builder.register_public_input(pad_distance);

    let routing_query = project_query_gadget(builder, query, pca_matrix); // (D_z,), Wq
    for b in 0..valids.len() {
        register_public_vec_gadget(builder, &path_bits[b]);
        let result_hash = constrain_hybrid_bucket_gadget(
            builder,
            query,
            &routing_query,
            &valids[b],
            &payloads[b],
            &raw_vectors[b],
            &projection_vectors[b],
            &thresholds[b],
            &threshold_payloads[b],
            &path_bits[b],
            pad_distance,
        );
        builder.register_public_input(result_hash);
    }
}

#[allow(clippy::too_many_arguments)]
fn constrain_hash_bucket_gadget(
    builder: &mut CircuitBuilder<F, D>,
    query: &[Target],                   // (D_x,), query，用于 distance
    routing_query: &[Target],           // (D_z,), query 的 routing-space 表示
    valids: &[Target],                  // (S,), valid bit
    payloads: &[Target],                // (S,), payload / pi
    raw_vectors: &[Vec<Target>],        // (S,D_x), bucket 内原始向量
    projection_vectors: &[Vec<Target>], // (H,D_z), path 投影向量
    thresholds: &[Target],              // (H,), path 阈值
    threshold_payloads: &[Target],      // threshold key payload, same shape as thresholds
    path_bits: &[Target],               // (H,), hidden selected path
    route_siblings: &[Target],          // (H,), routing tree siblings
    bucket_siblings: &[Target],         // (H,), bucket table siblings
    reduced_vector_hashes: &[Target],   // (S,), H(z)，仅 bind_reduced_vectors=true 时使用
    bind_reduced_vectors: bool,         // (host bool), bucket hash 是否包含 H(z)
    pad_distance: Target,               // (1,), invalid slot 距离
) -> (Target, Target, Target) {
    constrain_bits_gadget(builder, path_bits);
    let route_root = route_root_gadget(
        builder,
        projection_vectors,
        thresholds,
        threshold_payloads,
        path_bits,
        route_siblings,
    ); // (1,), routing root
    constrain_query_route_gadget(
        builder,
        routing_query,
        projection_vectors,
        thresholds,
        threshold_payloads,
        path_bits,
    );
    let bucket_root = bucket_root_gadget(
        builder,
        valids,
        payloads,
        raw_vectors,
        reduced_vector_hashes,
        bind_reduced_vectors,
        path_bits,
        bucket_siblings,
    ); // (1,), bucket table root
    let result_hash =
        result_hash_gadget(builder, query, valids, payloads, raw_vectors, pad_distance); // (1,), query result hash
    (bucket_root, route_root, result_hash)
}

#[allow(clippy::too_many_arguments)]
fn constrain_hybrid_bucket_gadget(
    builder: &mut CircuitBuilder<F, D>,
    query: &[Target],                   // (D_x,), query，用于 distance
    routing_query: &[Target],           // (D_z,), query 的 routing-space 表示
    valids: &[Target],                  // (S,), valid bit
    payloads: &[Target],                // (S,), payload / pi
    raw_vectors: &[Vec<Target>],        // (S,D_x), bucket 内原始向量
    projection_vectors: &[Vec<Target>], // (H,D_z), path 投影向量
    thresholds: &[Target],              // (H,), path 阈值
    threshold_payloads: &[Target],      // threshold key payload, same shape as thresholds
    path_bits: &[Target],               // (H,), 公开 selected path
    pad_distance: Target,               // (1,), invalid slot 距离
) -> Target {
    constrain_bits_gadget(builder, path_bits);
    constrain_query_route_gadget(
        builder,
        routing_query,
        projection_vectors,
        thresholds,
        threshold_payloads,
        path_bits,
    );
    result_hash_gadget(builder, query, valids, payloads, raw_vectors, pad_distance)
}

/// Public (q,zq) P3. The ordinary verifier checks zq against the accepted model.
/// Model digest is a context label; its correctness is checked by that verifier.
#[allow(clippy::too_many_arguments)]
pub fn proof3_public_pca_gadget(
    builder: &mut CircuitBuilder<F,D>, query: &[Target], routing_query: &[Target], model: Target,
    valids: &[Vec<Target>], payloads: &[Vec<Target>], raw_vectors: &[Vec<Vec<Target>>],
    reduced_hashes: &[Vec<Target>], projections: &[Vec<Vec<Target>>], thresholds: &[Vec<Target>],
    cut_ids: &[Vec<Target>], paths: &[Vec<Target>], route_siblings: &[Vec<Target>],
    bucket_siblings: &[Vec<Target>], pad_distance: Target,
) {
    register_public_vec_gadget(builder, query);
    register_public_vec_gadget(builder, routing_query);
    register_public_vec_gadget(builder, &[model, pad_distance]);
    for i in 0..valids.len() {
        let (bucket, route, result) = constrain_hash_bucket_gadget(builder, query, routing_query,
            &valids[i], &payloads[i], &raw_vectors[i], &projections[i], &thresholds[i], &cut_ids[i],
            &paths[i], &route_siblings[i], &bucket_siblings[i], &reduced_hashes[i], true, pad_distance);
        register_public_vec_gadget(builder, &[bucket, route, result]);
    }
}

fn route_root_gadget(
    builder: &mut CircuitBuilder<F, D>,
    projection_vectors: &[Vec<Target>], // (H,D_z), path 投影向量
    thresholds: &[Target],              // (H,), path 阈值
    threshold_payloads: &[Target],      // threshold key payload, same shape as thresholds
    path_bits: &[Target],               // (H,), selected path
    route_siblings: &[Target],          // (H,), routing tree siblings
) -> Target {
    let mut current = hash_scalar_gadget(builder, path_bits); // (1,), route leaf H(path_bits)
    for level in (0..path_bits.len()).rev() {
        let projection_hash = hash_scalar_gadget(builder, &projection_vectors[level]); // (1,), H(a_l)
        let parameter_hash = hash_scalar_gadget(
            builder,
            &[
                projection_hash,
                thresholds[level],
                threshold_payloads[level],
            ],
        ); // (1,), H(H(a_l),theta_l)
        let left = select_by_bit_gadget(builder, path_bits[level], current, route_siblings[level]); // (1,), bit=0 current 在左
        let right = select_by_bit_gadget(builder, path_bits[level], route_siblings[level], current); // (1,), bit=1 current 在右
        current = hash_scalar_gadget(builder, &[parameter_hash, left, right]); // (1,), 当前 route subtree root
    }
    current
}

fn bucket_root_gadget(
    builder: &mut CircuitBuilder<F, D>,
    valids: &[Target],                // (S,), valid bit
    payloads: &[Target],              // (S,), payload / pi
    raw_vectors: &[Vec<Target>],      // (S,D_x), 原始向量 x
    reduced_vector_hashes: &[Target], // (S,), H(z)，仅 bind_reduced_vectors=true 时使用
    bind_reduced_vectors: bool,       // (host bool), bucket hash 是否包含 H(z)
    path_bits: &[Target],             // (H,), selected path
    bucket_siblings: &[Target],       // (H,), bucket table siblings
) -> Target {
    let mut record_hashes = Vec::with_capacity(valids.len()); // (S,), record hashes
    for idx in 0..valids.len() {
        let raw_hash = hash_scalar_gadget(builder, &raw_vectors[idx]); // (1,), H(x)
        let record_hash = if bind_reduced_vectors {
            hash_scalar_gadget(
                builder,
                &[
                    valids[idx],
                    payloads[idx],
                    raw_hash,
                    reduced_vector_hashes[idx],
                ],
            ) // (1,), H(valid,pi,H(x),H(z))
        } else {
            hash_scalar_gadget(builder, &[valids[idx], payloads[idx], raw_hash])
            // (1,), H(valid,pi,H(x))
        };
        record_hashes.push(record_hash);
    }

    let mut current = hash_scalar_gadget(builder, &record_hashes); // (1,), selected bucket hash
    for level in (0..path_bits.len()).rev() {
        let left = select_by_bit_gadget(builder, path_bits[level], current, bucket_siblings[level]); // (1,), bit=0 current 在左
        let right =
            select_by_bit_gadget(builder, path_bits[level], bucket_siblings[level], current); // (1,), bit=1 current 在右
        current = merkle_parent_gadget(builder, left, right); // (1,), 当前 bucket subtree root
    }
    current
}

fn constrain_query_route_gadget(
    builder: &mut CircuitBuilder<F, D>,
    routing_query: &[Target], // (D_z,), query 的 routing-space 表示
    projection_vectors: &[Vec<Target>], // (H,D_z), path 投影向量
    thresholds: &[Target],    // (H,), path 阈值
    _threshold_payloads: &[Target], // threshold key payload, same shape as thresholds
    path_bits: &[Target],     // (H,), selected path
) {
    let one = builder.one(); // (1,), 常数1
    for level in 0..projection_vectors.len() {
        let score = dot_product_gadget(builder, routing_query, &projection_vectors[level]); // (1,), <q^R,a_l>
        let right_ok = signed_geq_gadget(builder, score, thresholds[level]); // equality goes right
        let left_ok = builder.sub(one, right_ok);
        let route_ok = select_by_bit_gadget(builder, path_bits[level], left_ok, right_ok); // (1,), path 是否匹配
        builder.connect(route_ok, one);
    }
}

fn result_hash_gadget(
    builder: &mut CircuitBuilder<F, D>,
    query: &[Target],            // (D_x,), query
    valids: &[Target],           // (S,), valid bit
    payloads: &[Target],         // (S,), payload / pi
    raw_vectors: &[Vec<Target>], // (S,D_x), 原始向量 x
    pad_distance: Target,        // (1,), invalid slot 距离
) -> Target {
    let zero = builder.zero(); // (1,), 常数0
    let one = builder.one(); // (1,), 常数1
    let max_real_distance = builder.sub(pad_distance, one); // (1,), pad_distance-1
    let mut item_hashes = Vec::with_capacity(valids.len()); // (S,), H(payload,distance)

    for idx in 0..valids.len() {
        let invalid = builder.sub(one, valids[idx]); // (1,), 1-valid
        let real_distance = l2_distance_gadget(builder, query, &raw_vectors[idx]); // (1,), ||q-x||^2
        let distance_ok = signed_geq_gadget(builder, max_real_distance, real_distance); // (1,), real_distance < pad_distance
        let distance_bad = builder.sub(one, distance_ok); // (1,), 1-distance_ok
        let gated_bad = builder.mul(valids[idx], distance_bad); // (1,), valid slot 必须满足距离上界
        builder.connect(gated_bad, zero);

        let valid_distance = builder.mul(valids[idx], real_distance); // (1,), valid*real_distance
        let result_distance = builder.mul_add(invalid, pad_distance, valid_distance); // (1,), valid?real:pad
        let result_payload = payloads[idx]; // (1,), Proof2 已保证 invalid slot payload 是 dummy
        let item_hash = hash_scalar_gadget(builder, &[result_payload, result_distance]); // (1,), H(payload,distance)
        item_hashes.push(item_hash);
    }

    hash_scalar_gadget(builder, &item_hashes)
}

fn project_query_gadget(
    builder: &mut CircuitBuilder<F, D>,
    query: &[Target],           // (D_x,), query
    pca_matrix: &[Vec<Target>], // (D_z,D_x), W
) -> Vec<Target> {
    pca_matrix
        .iter()
        .map(|row| dot_product_gadget(builder, row, query))
        .collect() // (D_z,), Wq
}

fn l2_distance_gadget(
    builder: &mut CircuitBuilder<F, D>,
    query: &[Target],  // (D_x,), query
    vector: &[Target], // (D_x,), candidate vector
) -> Target {
    let mut acc = builder.zero(); // (1,), 距离平方累加器
    for j in 0..query.len() {
        let diff = builder.sub(query[j], vector[j]); // (1,), q_j-x_j
        acc = builder.mul_add(diff, diff, acc); // (1,), acc += diff^2
    }
    acc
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

fn constrain_bits_gadget(
    builder: &mut CircuitBuilder<F, D>,
    bits: &[Target], // (K,), bit 列表
) {
    let zero = builder.zero(); // (1,), 常数0
    let one = builder.one(); // (1,), 常数1
    for bit in bits {
        let bit_minus_one = builder.sub(*bit, one); // (1,), bit-1
        let check = builder.mul(*bit, bit_minus_one); // (1,), bit(bit-1)
        builder.connect(check, zero);
    }
}
