use crate::gadgets::public::{register_public_matrix_gadget, register_public_vec_gadget};
use crate::prelude::*;

pub const CHUNK_DOMAIN: u64 = 0x56495354414348;
pub const CHUNK_SALT_FIELDS: usize = 4;

// Proof 1A: 向量数据库 chunk 绑定。
//
// shape参数列表:
// N_c: 当前 chunk 内的记录数量。
// K:   当前被绑定向量的维度；可以是原始 x，也可以是外部预处理后的 concat(x,z)。
//
// 证明关系:
// 同一 witness 同时打开 chunk commitment 并计算 fingerprint product。
//
// public input:
// - alpha:   (1,), payload 挑战。
// - betas:   (K,), 向量挑战。
// - product: (1,), 当前 chunk 的公开绑定结果。
// - snapshot_id, chunk_id, records, dim, commitment: (5,), 已接受的 chunk statement。
pub fn proof1_vector_gadget(
    builder: &mut CircuitBuilder<F, D>,
    xs: &[Vec<Target>],  // (N_c,K), 被绑定向量
    pis: &[Target],      // (N_c,), payload / pi
    alpha: Target,       // (1,), 挑战 alpha
    betas: &[Target],    // (K,), 挑战 beta
    snapshot_id: Target, // (1,), 快照标签
    chunk_id: Target,    // (1,), 快照内逻辑 chunk 标签
    salt: &[Target],     // (4,), 私有 commitment salt
    commitment: Target,  // (1,), 挑战前已接受的 chunk digest
) -> Target {
    assert!(!xs.is_empty() && xs.len() == pis.len());
    assert!(!betas.is_empty() && xs.iter().all(|x| x.len() == betas.len()));
    assert_eq!(salt.len(), CHUNK_SALT_FIELDS);
    builder.register_public_input(alpha);
    register_public_vec_gadget(builder, betas);

    let product = fingerprint_product_gadget(builder, xs, pis, alpha, betas); // (1,), chunk product
    builder.register_public_input(product);
    bind_raw_chunk(builder, xs, pis, snapshot_id, chunk_id, salt, commitment);
    product
}

fn bind_raw_chunk(
    builder: &mut CircuitBuilder<F, D>, xs: &[Vec<Target>], pis: &[Target],
    snapshot_id: Target, chunk_id: Target, salt: &[Target], commitment: Target,
) {
    let domain = builder.constant(F::from_canonical_u64(CHUNK_DOMAIN));
    let records = builder.constant(F::from_canonical_usize(xs.len()));
    let dim = builder.constant(F::from_canonical_usize(xs[0].len()));
    let mut fields = vec![domain, snapshot_id, chunk_id, records, dim];
    fields.extend_from_slice(salt);
    for (pi, x) in pis.iter().zip(xs) {
        fields.push(*pi);
        fields.extend_from_slice(x);
    }
    let digest = crate::gadgets::hash::hash_scalar_gadget(builder, &fields);
    builder.connect(digest, commitment);
    register_public_vec_gadget(builder, &[snapshot_id, chunk_id, records, dim, commitment]);
}

/// Raw chunk opening and the certified PCA product with verifier-derived public
/// weights. PI order is the raw chunk layout followed by the public intercept.
pub fn proof1_pca_folded_gadget(
    builder: &mut CircuitBuilder<F, D>, xs: &[Vec<Target>], pis: &[Target],
    alpha: Target, weights: &[Target], intercept: Target, snapshot_id: Target,
    chunk_id: Target, salt: &[Target], commitment: Target,
) -> Target {
    assert!(!xs.is_empty() && xs.len() == pis.len());
    assert!(!weights.is_empty() && xs.iter().all(|x| x.len() == weights.len()));
    assert_eq!(salt.len(), CHUNK_SALT_FIELDS);
    builder.register_public_input(alpha);
    register_public_vec_gadget(builder, weights);
    let mut product = builder.one();
    for (x, &pi) in xs.iter().zip(pis) {
        let linear = record_linear_gadget(builder, x, pi, alpha, weights);
        let factor = builder.sub(intercept, linear);
        product = builder.mul(product, factor);
    }
    builder.register_public_input(product);
    bind_raw_chunk(builder, xs, pis, snapshot_id, chunk_id, salt, commitment);
    builder.register_public_input(intercept);
    product
}

// Proof 1B: PCA / routing-space 关系 + 向量数据库 chunk 绑定。
//
// shape参数列表:
// N_c: 当前 chunk 内的记录数量。
// D_x: 原始向量维度。
// D_z: 降维 / routing-space 向量维度。
//
// 证明关系:
// - 对每条记录 i，证明 z_i = W x_i。
// - product = prod_i (1 - alpha * pi_i - <betas, concat(x_i,z_i)>)。
//
// public input:
// - W:       (D_z,D_x), 公开降维矩阵，按行优先顺序公开。
// - alpha:   (1,), payload 挑战。
// - betas:   (D_x + D_z,), concat(x,z) 挑战。
// - product: (1,), 当前 chunk 的公开绑定结果。
pub fn proof1_pca_gadget(
    builder: &mut CircuitBuilder<F, D>,
    xs: &[Vec<Target>], // (N_c,D_x), 原始向量 x
    pis: &[Target],     // (N_c,), payload / pi
    w: &[Vec<Target>],  // (D_z,D_x), 降维矩阵 W
    alpha: Target,      // (1,), 挑战 alpha
    betas: &[Target],   // (D_x+D_z,), 挑战 beta
) -> Target {
    register_public_matrix_gadget(builder, w);
    builder.register_public_input(alpha);
    register_public_vec_gadget(builder, betas);

    let bound_xs = pca_bound_vectors_gadget(builder, xs, w); // (N_c,D_x+D_z), concat(x,z)
    let product = fingerprint_product_gadget(builder, &bound_xs, pis, alpha, betas); // (1,), chunk product
    builder.register_public_input(product);
    product
}

// 计算 chunk 级 fingerprint product。
//
// shape参数列表:
// N_c: 当前 chunk 内的记录数量。
// K:   当前被绑定向量的维度。
//
// 证明关系:
// product = prod_i fingerprint_factor_i。
pub(crate) fn fingerprint_product_gadget(
    builder: &mut CircuitBuilder<F, D>,
    xs: &[Vec<Target>], // (N_c,K), 被绑定向量
    pis: &[Target],     // (N_c,), payload / pi
    alpha: Target,      // (1,), 挑战 alpha
    betas: &[Target],   // (K,), 挑战 beta
) -> Target {
    let mut product = builder.one(); // (1,), product累加器
    for i in 0..xs.len() {
        let factor = fingerprint_factor_gadget(builder, &xs[i], pis[i], alpha, betas); // (1,), 单记录因子
        product = builder.mul(product, factor);
    }
    product
}

// 计算单条记录的 fingerprint factor。
//
// shape参数列表:
// K: 当前被绑定向量的维度。
//
// 证明关系:
// factor = 1 - alpha * pi - <betas, x>。
fn fingerprint_factor_gadget(
    builder: &mut CircuitBuilder<F, D>,
    x: &[Target],     // (K,), 被绑定向量
    pi: Target,       // (1,), payload / pi
    alpha: Target,    // (1,), 挑战 alpha
    betas: &[Target], // (K,), 挑战 beta
) -> Target {
    let linear = record_linear_gadget(builder, x, pi, alpha, betas);
    let one = builder.one(); // (1,), 常数1
    builder.sub(one, linear) // (1,), factor
}

fn record_linear_gadget(
    builder: &mut CircuitBuilder<F, D>, x: &[Target], pi: Target, alpha: Target, betas: &[Target],
) -> Target {
    let mut linear = builder.mul(alpha, pi); // (1,), alpha*pi + <betas,x> 的累加器
    for j in 0..x.len() {
        linear = builder.mul_add(betas[j], x[j], linear); // (1,), linear += beta_j*x_j
    }
    linear
}

// 计算 z = W x，并返回 concat(x,z)。
//
// shape参数列表:
// N_c: 当前 chunk 内的记录数量。
// D_x: 原始向量维度。
// D_z: 降维 / routing-space 向量维度。
//
// 证明关系:
// 对每条记录 i 和每个输出维度 r，电路内计算 z_i[r] = <W[r], x_i>。
fn pca_bound_vectors_gadget(
    builder: &mut CircuitBuilder<F, D>,
    xs: &[Vec<Target>], // (N_c,D_x), 原始向量 x
    w: &[Vec<Target>],  // (D_z,D_x), 降维矩阵 W
) -> Vec<Vec<Target>> {
    let mut bound_xs = Vec::with_capacity(xs.len()); // (N_c,D_x+D_z), concat(x,z)

    // Proof 1 直接展开 W x；后续其他 proof 复用时再抽公共 linear gadget。
    for i in 0..xs.len() {
        let mut z = Vec::with_capacity(w.len()); // (D_z,), 电路内派生的 z_i = W x_i
        for r in 0..w.len() {
            let computed = dot_product_gadget(builder, &w[r], &xs[i]); // (1,), <W_r,x_i>
            z.push(computed);
        }

        let mut bound = Vec::with_capacity(xs[i].len() + z.len()); // (D_x+D_z,), concat(x_i,z_i)
        bound.extend_from_slice(&xs[i]);
        bound.extend_from_slice(&z);
        bound_xs.push(bound);
    }
    bound_xs
}

// 计算两个向量的内积。
//
// shape参数列表:
// K: 输入向量长度。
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

/// P1: open the ORIGINAL raw chunk, authenticate the accepted model, compute z,
/// then fingerprint (payload,x,z). PI: alpha,beta...,product,snapshot,chunk,N,Dx,Cb,Dz,Cmodel.
#[allow(clippy::too_many_arguments)]
pub fn proof1_pca_bound_gadget(
    builder: &mut CircuitBuilder<F, D>,
    xs: &[Vec<Target>], pis: &[Target], w: &[Vec<Target>], mean: &[Target],
    alpha: Target, betas: &[Target], snapshot: Target, chunk: Target,
    salt: &[Target], commitment: Target, model_commitment: Target,
) -> Target {
    assert!(!xs.is_empty() && !w.is_empty());
    let dx = mean.len();
    assert!(xs.iter().all(|x| x.len() == dx) && w.iter().all(|r| r.len() == dx));
    assert_eq!(xs.len(), pis.len());
    assert_eq!(betas.len(), dx + w.len());
    assert_eq!(salt.len(), CHUNK_SALT_FIELDS);
    let n = builder.constant(F::from_canonical_usize(xs.len()));
    let d = builder.constant(F::from_canonical_usize(dx));
    let dz = builder.constant(F::from_canonical_usize(w.len()));
    let domain = builder.constant(F::from_canonical_u64(CHUNK_DOMAIN));
    let mut raw = vec![domain, snapshot, chunk, n, d];
    raw.extend_from_slice(salt);
    for (pi, x) in pis.iter().zip(xs) { raw.push(*pi); raw.extend_from_slice(x); }
    let digest = crate::gadgets::hash::hash_scalar_gadget(builder, &raw);
    builder.connect(digest, commitment);
    let model_domain = builder.constant(F::from_canonical_u64(crate::pca::MODEL_DOMAIN));
    let version = builder.constant(F::from_canonical_u64(crate::pca::ENCODING_VERSION));
    let mut model = vec![model_domain, version, d, dz];
    model.extend_from_slice(mean);
    model.extend(w.iter().flatten().copied());
    let digest = crate::gadgets::hash::hash_scalar_gadget(builder, &model);
    builder.connect(digest, model_commitment);
    let mut bound = Vec::new();
    for x in xs {
        let centered: Vec<_> = x.iter().zip(mean).map(|(&x, &mu)| builder.sub(x, mu)).collect();
        let mut row = x.clone();
        for a in w { row.push(dot_product_gadget(builder, a, &centered)); }
        bound.push(row);
    }
    let product = fingerprint_product_gadget(builder, &bound, pis, alpha, betas);
    builder.register_public_input(alpha);
    register_public_vec_gadget(builder, betas);
    register_public_vec_gadget(builder, &[product, snapshot, chunk, n, d, commitment, dz, model_commitment]);
    product
}

/// Model-specialized P1. Same public inputs and relation as proof1_pca_bound_gadget.
/// W and mean MUST be builder constants; their hash is evaluated at circuit construction.
/// The verifier must accept the verifier data for this particular model and shape.
/// No bias fusion or alternative linear-map algorithm: centering and dot products
/// are identical to generic P1, isolating constants plus the fixed model hash.
#[allow(clippy::too_many_arguments)]
pub fn proof1_pca_fixed_gadget(
    builder: &mut CircuitBuilder<F, D>,
    xs: &[Vec<Target>],           // (N,Dx), private raw records
    pis: &[Target],              // (N,), private payloads
    w: &[Vec<Target>],           // (Dz,Dx), compile-time constants
    mean: &[Target],             // (Dx,), compile-time constants
    alpha: Target,               // public fingerprint challenge
    betas: &[Target],            // (Dx+Dz,), public challenges
    snapshot: Target, chunk: Target,
    salt: &[Target],             // (4,), private owner salt
    commitment: Target,         // accepted raw chunk hash
    model_commitment: Target,   // public model hash, constrained to fixed constant
) -> Target {
    assert!(!xs.is_empty() && !w.is_empty());
    let dx = mean.len();
    assert!(xs.iter().all(|x| x.len() == dx) && w.iter().all(|r| r.len() == dx));
    assert_eq!(xs.len(), pis.len());
    assert_eq!(betas.len(), dx + w.len());
    assert_eq!(salt.len(), CHUNK_SALT_FIELDS);
    let mut model_fields = vec![
        F::from_canonical_u64(crate::pca::MODEL_DOMAIN),
        F::from_canonical_u64(crate::pca::ENCODING_VERSION),
        F::from_canonical_usize(dx), F::from_canonical_usize(w.len()),
    ];
    for target in mean.iter().chain(w.iter().flatten()) {
        model_fields.push(builder.target_as_constant(*target)
            .expect("fixed PCA model requires constant targets"));
    }
    let fixed_digest = PoseidonHash::hash_no_pad(&model_fields).elements[0];
    let fixed_digest = builder.constant(fixed_digest);
    builder.connect(model_commitment, fixed_digest);

    let n = builder.constant(F::from_canonical_usize(xs.len()));
    let d = builder.constant(F::from_canonical_usize(dx));
    let dz = builder.constant(F::from_canonical_usize(w.len()));
    let domain = builder.constant(F::from_canonical_u64(CHUNK_DOMAIN));
    let mut raw = vec![domain, snapshot, chunk, n, d];
    raw.extend_from_slice(salt);
    for (pi, x) in pis.iter().zip(xs) { raw.push(*pi); raw.extend_from_slice(x); }
    let digest = crate::gadgets::hash::hash_scalar_gadget(builder, &raw);
    builder.connect(digest, commitment);

    let mut bound = Vec::new();
    for x in xs {
        let centered: Vec<_> = x.iter().zip(mean).map(|(&x, &mu)| builder.sub(x, mu)).collect();
        let mut row = x.clone();
        for a in w { row.push(dot_product_gadget(builder, a, &centered)); }
        bound.push(row);
    }
    let product = fingerprint_product_gadget(builder, &bound, pis, alpha, betas);
    builder.register_public_input(alpha);
    register_public_vec_gadget(builder, betas);
    register_public_vec_gadget(builder, &[product, snapshot, chunk, n, d, commitment, dz, model_commitment]);
    product
}
