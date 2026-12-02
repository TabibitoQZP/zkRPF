use crate::prelude::*;

// Plonky2 原生 Poseidon sponge hash。
//
// shape参数列表:
// K: 输入 field 元素个数，由具体证明语句固定。
pub fn hash_fields_gadget(
    builder: &mut CircuitBuilder<F, D>,
    inputs: &[Target], // (K,), 固定长度序列 hash 输入
) -> plonky2::hash::hash_types::HashOutTarget {
    builder.hash_n_to_hash_no_pad::<PoseidonHash>(inputs.to_vec())
}

// 固定长度序列的标量 hash。
//
// shape参数列表:
// K: 输入 field 元素个数，由具体证明语句固定。
//
// 说明:
// Plonky2 的 Poseidon 输出 HashOut[4]。当前原型公开/组合单个 field hash，
// 因此统一取第 0 个输出元素。这里不再手写 8 叉树压缩；
// 任意长度固定序列直接交给 Plonky2 原生 sponge 以 rate=8 分块吸收。
pub fn hash_scalar_gadget(
    builder: &mut CircuitBuilder<F, D>,
    inputs: &[Target], // (K,), 固定长度序列 hash 输入
) -> Target {
    hash_fields_gadget(builder, inputs).elements[0]
}

// 二叉 Merkle 节点 hash。
//
// shape参数列表:
// left/right: 左右子节点的标量 digest。
pub fn merkle_parent_gadget(
    builder: &mut CircuitBuilder<F, D>,
    left: Target,  // (1,), 左子节点 hash
    right: Target, // (1,), 右子节点 hash
) -> Target {
    hash_scalar_gadget(builder, &[left, right])
}
