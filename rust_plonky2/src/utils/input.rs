use crate::prelude::*;

// 这里只负责创建 Target 并填入 witness。
// 一个 Target 是否公开，统一由对应的 *_gadget 通过 register_public_input 决定。

pub fn add_u64_target(
    builder: &mut CircuitBuilder<F, D>,
    witness: &mut PartialWitness<F>,
    value: u64,
) -> Result<Target> {
    add_f_target(builder, witness, F::from_canonical_u64(value))
}

pub fn add_i64_target(
    builder: &mut CircuitBuilder<F, D>,
    witness: &mut PartialWitness<F>,
    value: i64,
) -> Result<Target> {
    add_f_target(builder, witness, signed_to_field(value))
}

pub fn add_f_target(
    builder: &mut CircuitBuilder<F, D>,
    witness: &mut PartialWitness<F>,
    value: F,
) -> Result<Target> {
    let target = builder.add_virtual_target();
    witness.set_target(target, value)?;
    Ok(target)
}

pub fn add_u64_vec(
    builder: &mut CircuitBuilder<F, D>,
    witness: &mut PartialWitness<F>,
    values: &[u64],
) -> Result<Vec<Target>> {
    values
        .iter()
        .map(|value| add_u64_target(builder, witness, *value))
        .collect()
}

pub fn add_i64_vec(
    builder: &mut CircuitBuilder<F, D>,
    witness: &mut PartialWitness<F>,
    values: &[i64],
) -> Result<Vec<Target>> {
    values
        .iter()
        .map(|value| add_i64_target(builder, witness, *value))
        .collect()
}

pub fn add_i64_matrix(
    builder: &mut CircuitBuilder<F, D>,
    witness: &mut PartialWitness<F>,
    values: &[Vec<i64>],
) -> Result<Vec<Vec<Target>>> {
    values
        .iter()
        .map(|row| {
            row.iter()
                .map(|value| add_i64_target(builder, witness, *value))
                .collect()
        })
        .collect()
}

pub fn add_u64_matrix(
    builder: &mut CircuitBuilder<F, D>,
    witness: &mut PartialWitness<F>,
    values: &[Vec<u64>],
) -> Result<Vec<Vec<Target>>> {
    values
        .iter()
        .map(|row| add_u64_vec(builder, witness, row))
        .collect()
}
