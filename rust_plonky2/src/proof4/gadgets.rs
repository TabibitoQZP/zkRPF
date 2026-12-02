use crate::gadgets::comparison::signed_geq_gadget;
use crate::gadgets::hash::hash_scalar_gadget;
use crate::gadgets::public::register_public_vec_gadget;
use crate::prelude::*;

// Proof 4: merge / rerank。
//
// shape参数列表:
// L: tree / table 数量。
// S: 每个 table result 的 item 数量。
// M: merge 后固定输出长度，当前为 L*S。
//
// 证明关系:
// - 每个 table result hash G_t 打开为 item_hashes[t,*]。
// - 公开 output payloads 搭配隐藏 output distances，重新计算 output item hashes。
// - candidate item hash support 与 output item hash support 相同。
// - output distances 非递减。
//
// public input:
// - table_result_hashes: (L,), Proof 3 输出的 G_t。
// - output_payloads:     (M,), 公开输出 payload 序列。
// - aux_commitment/rho: commitment to the witness arrays, then a transcript-derived challenge.
#[allow(clippy::too_many_arguments)]
pub fn proof4_merge_gadget(
    builder: &mut CircuitBuilder<F, D>,
    table_result_hashes: &[Target],          // (L,), 公开 G_t
    item_hashes: &[Vec<Target>],             // (L,S), table result item hashes
    output_payloads: &[Target],              // (M,), 公开输出 payload
    output_distances: &[Target],             // (M,), 隐藏输出 distance
    context: Target,                         // (1,), public query/snapshot context digest
    dummy_payload: Target,                   // (1,), reserved dummy ID
    pad_distance: Target,                    // (1,), canonical dummy distance
    aux_commitment: Target,                  // (1,), salted commitment, Poseidon element 0
    salt: &[Target],                         // (4,), private commitment randomness
    rho: Target,                             // (1,), support inclusion challenge
    candidate_grouped: &[Target],            // (M,), candidate keys 的 grouped 重排
    output_aligned_for_candidate: &[Target], // (M,), output keys 对齐 candidate support
    output_grouped: &[Target],               // (M,), output keys 的 grouped 重排
    candidate_aligned_for_output: &[Target], // (M,), candidate keys 对齐 output support
) {
    register_public_vec_gadget(builder, table_result_hashes);
    register_public_vec_gadget(builder, output_payloads);
    builder.register_public_input(context);
    builder.register_public_input(dummy_payload);
    builder.register_public_input(pad_distance);
    builder.register_public_input(aux_commitment);
    builder.register_public_input(rho);

    let domain = builder.constant(F::from_canonical_u64(super::proof::AUX_DOMAIN));
    let len = builder.constant(F::from_canonical_usize(output_payloads.len()));
    let mut committed = vec![domain, len];
    committed.extend_from_slice(salt);
    for values in [
        output_distances,
        candidate_grouped,
        output_aligned_for_candidate,
        output_grouped,
        candidate_aligned_for_output,
    ] {
        committed.extend_from_slice(values);
    }
    let actual_commitment = hash_scalar_gadget(builder, &committed);
    builder.connect(actual_commitment, aux_commitment);
    let dummy_key = hash_scalar_gadget(builder, &[dummy_payload, pad_distance]);

    let candidate_keys = open_table_result_hashes_gadget(builder, table_result_hashes, item_hashes);
    let output_keys = output_item_hashes_gadget(builder, output_payloads, output_distances);

    support_inclusion_gadget(
        builder,
        &candidate_keys,
        candidate_grouped,
        &output_keys,
        output_aligned_for_candidate,
        rho,
        dummy_key,
    );
    support_inclusion_gadget(
        builder,
        &output_keys,
        output_grouped,
        &candidate_keys,
        candidate_aligned_for_output,
        rho,
        dummy_key,
    );

    constrain_distance_order_gadget(builder, output_distances);
    constrain_output_padding_gadget(
        builder,
        output_payloads,
        output_distances,
        dummy_payload,
        pad_distance,
    );
}

// 打开每个 table result hash，并返回扁平 candidate key 列表。
//
// shape参数列表:
// L: table 数量。
// S: 每个 table result 的 item 数量。
fn open_table_result_hashes_gadget(
    builder: &mut CircuitBuilder<F, D>,
    table_result_hashes: &[Target], // (L,), 公开 G_t
    item_hashes: &[Vec<Target>],    // (L,S), candidate item hashes
) -> Vec<Target> {
    let mut candidate_keys = Vec::new(); // (L*S,), flatten(item_hashes)
    for t in 0..item_hashes.len() {
        let computed = hash_scalar_gadget(builder, &item_hashes[t]); // (1,), H(g_{t,0},...,g_{t,S-1})
        builder.connect(computed, table_result_hashes[t]);
        candidate_keys.extend_from_slice(&item_hashes[t]);
    }
    candidate_keys
}

// 由公开 payload 和隐藏 distance 重新计算 output item hashes。
//
// shape参数列表:
// M: output slots 数量。
fn output_item_hashes_gadget(
    builder: &mut CircuitBuilder<F, D>,
    output_payloads: &[Target],  // (M,), 公开 payload
    output_distances: &[Target], // (M,), 隐藏 distance
) -> Vec<Target> {
    let mut output_keys = Vec::with_capacity(output_payloads.len()); // (M,), H(pi'_r,d'_r)
    for r in 0..output_payloads.len() {
        let item_hash = hash_scalar_gadget(builder, &[output_payloads[r], output_distances[r]]);
        output_keys.push(item_hash);
    }
    output_keys
}

// 证明 Supp(left_keys) subset Supp(right_keys)。
//
// shape参数列表:
// M: 两侧 key 列表长度。
//
// 证明关系:
// - left_grouped 是 left_keys 的重排。
// - right_aligned 是 right_keys 的重排。
// - left_grouped 每个新 block 的起点，都在 right_aligned 同位置出现。
//
// 注意:
// grouped 不需要证明非递减；如果 prover 不把相同 key 放成连续 block，
// 约束只会更强，不会放松 support inclusion。
fn support_inclusion_gadget(
    builder: &mut CircuitBuilder<F, D>,
    left_keys: &[Target],     // (M,), 被证明 support 被包含的一侧
    left_grouped: &[Target],  // (M,), left_keys 的 grouped 重排
    right_keys: &[Target],    // (M,), 包含侧
    right_aligned: &[Target], // (M,), right_keys 的 aligned 重排
    rho: Target,              // (1,), grand product challenge
    dummy_key: Target,        // (1,), dummy is exempt from support inclusion
) {
    constrain_permutation_gadget(builder, left_keys, left_grouped, rho);
    constrain_permutation_gadget(builder, right_keys, right_aligned, rho);
    constrain_grouped_support_gadget(builder, left_grouped, right_aligned, dummy_key);
}

// grand product permutation check。
//
// shape参数列表:
// M: 列表长度。
//
// 证明关系:
// prod_i (rho - original_i) = prod_i (rho - permuted_i)。
fn constrain_permutation_gadget(
    builder: &mut CircuitBuilder<F, D>,
    original: &[Target], // (M,), 原列表
    permuted: &[Target], // (M,), 声称的重排
    rho: Target,         // (1,), challenge
) {
    let mut left = builder.one(); // (1,), 左侧 product
    let mut right = builder.one(); // (1,), 右侧 product
    for i in 0..original.len() {
        let left_factor = builder.sub(rho, original[i]); // (1,), rho-original_i
        let right_factor = builder.sub(rho, permuted[i]); // (1,), rho-permuted_i
        left = builder.mul(left, left_factor);
        right = builder.mul(right, right_factor);
    }
    builder.connect(left, right);
}

// 检查 grouped support 的每个 block 起点都能在 aligned 列表中找到。
//
// shape参数列表:
// M: 列表长度。
//
// 证明关系:
// grouped_0 = aligned_0
// (grouped_i-grouped_{i-1})*(grouped_i-aligned_i)=0, i>=1。
fn constrain_grouped_support_gadget(
    builder: &mut CircuitBuilder<F, D>,
    grouped: &[Target], // (M,), grouped keys
    aligned: &[Target], // (M,), aligned keys
    dummy_key: Target,  // (1,), H(dummy_payload, pad_distance)
) {
    let zero = builder.zero(); // (1,), 常数0
    let first_diff = builder.sub(grouped[0], aligned[0]);
    let first_real = builder.sub(grouped[0], dummy_key);
    let first_check = builder.mul(first_diff, first_real);
    builder.connect(first_check, zero);
    for i in 1..grouped.len() {
        let block_diff = builder.sub(grouped[i], grouped[i - 1]); // (1,), 当前值是否进入新 block
        let align_diff = builder.sub(grouped[i], aligned[i]); // (1,), 当前 block 起点是否对齐
        let violation = builder.mul(block_diff, align_diff); // (1,), 非 block 起点时自动为0
        let non_dummy = builder.sub(grouped[i], dummy_key);
        let violation = builder.mul(violation, non_dummy);
        builder.connect(violation, zero);
    }
}

fn constrain_output_padding_gadget(
    builder: &mut CircuitBuilder<F, D>,
    payloads: &[Target], // (M,), public IDs; uniqueness and dummy suffix checked by verifier
    distances: &[Target], // (M,), private distances
    dummy_payload: Target,
    pad_distance: Target,
) {
    let zero = builder.zero();
    let one = builder.one();
    builder.range_check(pad_distance, 31);
    let max_real = builder.sub(pad_distance, one);
    for (&payload, &distance) in payloads.iter().zip(distances) {
        builder.range_check(distance, 31);
        let is_dummy = builder.is_equal(payload, dummy_payload).target;
        let difference = builder.sub(distance, pad_distance);
        let invalid_dummy = builder.mul(is_dummy, difference);
        builder.connect(invalid_dummy, zero);
        let is_real = builder.sub(one, is_dummy);
        let bounded = signed_geq_gadget(builder, max_real, distance);
        let unbounded = builder.sub(one, bounded);
        let invalid_real = builder.mul(is_real, unbounded);
        builder.connect(invalid_real, zero);
    }
}

// 证明隐藏 output distances 非递减。
//
// shape参数列表:
// M: output slots 数量。
fn constrain_distance_order_gadget(
    builder: &mut CircuitBuilder<F, D>,
    output_distances: &[Target], // (M,), 隐藏 distance
) {
    let one = builder.one(); // (1,), 常数1
    for i in 1..output_distances.len() {
        let ok = signed_geq_gadget(builder, output_distances[i], output_distances[i - 1]); // (1,), d_i >= d_{i-1}
        builder.connect(ok, one);
    }
}
