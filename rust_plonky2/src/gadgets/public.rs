use crate::prelude::*;

// 公开一维 Target 列表。
//
// shape参数列表:
// K: 列表长度。
pub fn register_public_vec_gadget(
    builder: &mut CircuitBuilder<F, D>,
    values: &[Target], // (K,), 公开列表
) {
    for value in values {
        builder.register_public_input(*value);
    }
}

// 公开二维 Target 矩阵，顺序为 row-major。
//
// shape参数列表:
// R: 矩阵行数。
// C: 矩阵列数。
pub fn register_public_matrix_gadget(
    builder: &mut CircuitBuilder<F, D>,
    values: &[Vec<Target>], // (R,C), 公开矩阵
) {
    for row in values {
        register_public_vec_gadget(builder, row);
    }
}
