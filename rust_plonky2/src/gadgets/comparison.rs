use crate::prelude::*;

// routing 比较只分解 32 bit，避免在 Goldilocks 域里做 64 bit 整数解释。
//
// 语义前提:
// left-right 必须落在 [-2^31, 2^31) 内。实验侧的量化向量、投影向量和阈值
// 需要按这个范围设置；如果后续放大量化范围，只需要调大这个常量。
pub const ROUTING_COMPARE_SIGN_BIT: usize = 31;
const ROUTING_COMPARE_OFFSET: u64 = 1u64 << ROUTING_COMPARE_SIGN_BIT;

// 有界 signed greater-or-equal 比较。
//
// shape参数列表:
// left:  (1,), 左值
// right: (1,), 右值
//
// 证明关系:
// diff    = left - right
// shifted = diff + 2^31
// geq     = bit_31(shifted)
//
// 在 diff 属于 [-2^31, 2^31) 时：
// - diff <  0  => shifted <  2^31 => geq = 0
// - diff >= 0  => shifted >= 2^31 => geq = 1
pub fn signed_geq_gadget(
    builder: &mut CircuitBuilder<F, D>,
    left: Target,  // (1,), 左值
    right: Target, // (1,), 右值
) -> Target {
    let diff = builder.sub(left, right); // (1,), left-right
    let offset = builder.constant(F::from_canonical_u64(ROUTING_COMPARE_OFFSET)); // (1,), 2^31
    let shifted = builder.add(diff, offset); // (1,), left-right+2^31
    let bits = builder.split_le(shifted, ROUTING_COMPARE_SIGN_BIT + 1); // (32,), little-endian bits
    bits[ROUTING_COMPARE_SIGN_BIT].target
}
