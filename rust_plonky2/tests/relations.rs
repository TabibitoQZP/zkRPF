use zkrpf_plonky2::prelude::*;
use zkrpf_plonky2::proof1::gadgets::proof1_vector_gadget;
use zkrpf_plonky2::proof2::gadgets::proof2_hash_raw_gadget;
use zkrpf_plonky2::proof2::verify::RawBucketStatement;
use zkrpf_plonky2::proof3::gadgets::proof3_hash_raw_gadget;
use zkrpf_plonky2::proof4::proof::proof4_merge_proof;
use zkrpf_plonky2::utils::input::{add_i64_matrix, add_u64_matrix, add_u64_target, add_u64_vec};

fn hash(x: &[u64]) -> u64 {
    PoseidonHash::hash_no_pad(
        &x.iter()
            .map(|v| F::from_canonical_u64(*v))
            .collect::<Vec<_>>(),
    )
    .elements[0]
        .to_canonical_u64()
}
fn prove(b: CircuitBuilder<F, D>, w: PartialWitness<F>) -> Result<Vec<F>> {
    let data = b.build::<C>();
    assert!(data.common.config.zero_knowledge);
    let proof = data.prove(w)?;
    let public = proof.public_inputs.clone();
    data.verify(proof)?;
    Ok(public)
}

fn bucket(
    ids: &[u64],
    xs: &[Vec<i64>],
    valids: &[u64],
    theta: i64,
    cut_id: u64,
    route: u64,
) -> Result<Vec<F>> {
    let mut b = make_builder();
    let mut w = PartialWitness::new();
    let v = vec![add_u64_vec(&mut b, &mut w, valids)?];
    let p = vec![add_u64_vec(&mut b, &mut w, ids)?];
    let x = vec![add_i64_matrix(&mut b, &mut w, xs)?];
    let a = vec![add_i64_matrix(&mut b, &mut w, &[vec![1, 0]])?];
    let t = add_i64_matrix(&mut b, &mut w, &[vec![theta]])?;
    let cut = add_u64_matrix(&mut b, &mut w, &[vec![cut_id]])?;
    let path = add_u64_matrix(&mut b, &mut w, &[vec![route]])?;
    let dummy = add_u64_target(&mut b, &mut w, 0)?;
    let alpha = add_u64_target(&mut b, &mut w, 5)?;
    let betas = add_u64_vec(&mut b, &mut w, &[13, 17])?;
    proof2_hash_raw_gadget(
        &mut b, &v, &p, &x, &a, &t, &cut, &path, dummy, alpha, &betas,
    );
    prove(b, w)
}

fn query(
    ids: &[u64],
    xs: &[Vec<i64>],
    theta: i64,
    cut_id: u64,
    route: u64,
    bucket_sibling: u64,
) -> Result<Vec<F>> {
    let mut b = make_builder();
    let mut w = PartialWitness::new();
    let q = add_u64_vec(&mut b, &mut w, &[1, 2])?;
    let v = vec![add_u64_vec(&mut b, &mut w, &vec![1; ids.len()])?];
    let p = vec![add_u64_vec(&mut b, &mut w, ids)?];
    let x = vec![add_i64_matrix(&mut b, &mut w, xs)?];
    let a = vec![add_i64_matrix(&mut b, &mut w, &[vec![1, 0]])?];
    let t = add_i64_matrix(&mut b, &mut w, &[vec![theta]])?;
    let cut = add_u64_matrix(&mut b, &mut w, &[vec![cut_id]])?;
    let path = add_u64_matrix(&mut b, &mut w, &[vec![route]])?;
    let rs = add_u64_matrix(&mut b, &mut w, &[vec![hash(&[1 - route])]])?;
    let bs = add_u64_matrix(&mut b, &mut w, &[vec![bucket_sibling]])?;
    let pad = add_u64_target(&mut b, &mut w, 1000)?;
    proof3_hash_raw_gadget(&mut b, &q, &v, &p, &x, &a, &t, &cut, &path, &rs, &bs, pad);
    prove(b, w)
}

fn rejected(f: impl FnOnce() -> Result<Vec<F>>) {
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).map_or(true, |r| r.is_err()));
}

#[test]
fn lexicographic_boundary_and_strict_query_route() -> Result<()> {
    // Boundary (1,8) is not a record; payload resolves equal scores.
    bucket(&[7], &[vec![1, 2]], &[1], 1, 8, 0)?;
    bucket(&[9], &[vec![1, 2]], &[1], 1, 8, 1)?;
    bucket(&[8], &[vec![1, 2]], &[1], 1, 8, 1)?;
    rejected(|| bucket(&[7], &[vec![1, 2]], &[1], 1, 8, 1));
    rejected(|| bucket(&[9], &[vec![1, 2]], &[1], 1, 8, 0));
    rejected(|| bucket(&[8], &[vec![1, 2]], &[1], 1, 8, 0));
    rejected(|| bucket(&[0], &[vec![1, 2]], &[1], 1, 8, 0));
    bucket(&[7, 0], &[vec![1, 2], vec![0, 0]], &[1, 0], 1, 8, 0)?;
    rejected(|| bucket(&[7, 0], &[vec![1, 2], vec![0, 1]], &[1, 0], 1, 8, 0));
    query(&[9], &[vec![1, 2]], 1, 8, 1, 0)?;
    rejected(|| query(&[9], &[vec![1, 2]], 1, 8, 0, 0));
    query(&[9], &[vec![1, 2]], 2, 8, 0, 0)?;
    // Changing the authenticated cut ID changes the root even though query routing uses only theta.
    let first = query(&[9], &[vec![1, 2]], 1, 8, 1, 0)?;
    let second = query(&[9], &[vec![1, 2]], 1, 10, 1, 0)?;
    assert_ne!(first[4], second[4]);
    Ok(())
}

#[test]
fn small_construction_to_query_pipeline() -> Result<()> {
    // Owner hash opens inside P1; projection generation remains an accepted setup boundary.
    let xs = vec![vec![1, 0], vec![1, 1], vec![1, 2], vec![1, 3]];
    let ids = vec![1, 3, 5, 7];
    let mut b = make_builder();
    let mut w = PartialWitness::new();
    let x = add_i64_matrix(&mut b, &mut w, &xs)?;
    let p = add_u64_vec(&mut b, &mut w, &ids)?;
    let alpha = add_u64_target(&mut b, &mut w, 5)?;
    let betas = add_u64_vec(&mut b, &mut w, &[13, 17])?;
    use zkrpf_plonky2::proof1::proof::{chunk_commitment, RawChunkStatement};
    let salt_values = [21, 22, 23, 24];
    let commitment = chunk_commitment(&xs, &ids, 101, 3, &salt_values)?;
    let snapshot = add_u64_target(&mut b, &mut w, 101)?;
    let chunk = add_u64_target(&mut b, &mut w, 3)?;
    let salt = add_u64_vec(&mut b, &mut w, &salt_values)?;
    let digest = add_u64_target(&mut b, &mut w, commitment)?;
    proof1_vector_gadget(
        &mut b, &x, &p, alpha, &betas, snapshot, chunk, &salt, digest,
    );
    let p1 = prove(b, w)?;
    let mut statement = RawChunkStatement {
        snapshot_id: 101,
        chunk_id: 3,
        records: 4,
        dim: 2,
        commitment,
        alpha: 5,
        betas: vec![13, 17],
    };
    statement.check_public_inputs(&p1)?;
    statement.commitment ^= 1;
    assert!(statement.check_public_inputs(&p1).is_err());
    let mut result_hashes = Vec::new();
    let mut context_roots = Vec::new();
    for _tree in 0..2 {
        let mut accepted = Vec::new();
        for side in 0..2usize {
            let public = bucket(
                &ids[2 * side..2 * side + 2],
                &xs[2 * side..2 * side + 2],
                &[1, 1],
                1,
                4,
                side as u64,
            )?;
            let mut statement = RawBucketStatement {
                records: 4,
                routes: vec![vec![side as u64]],
                projections: vec![vec![hash(&[1, 0])]],
                dummy_payload: 0,
                alpha: 5,
                betas: vec![13, 17],
            };
            let mut outputs = statement.check_public_inputs(&public)?;
            statement.records = 8;
            assert!(statement.check_public_inputs(&public).is_err());
            statement.records = 4;
            statement.projections[0][0] += 1;
            assert!(statement.check_public_inputs(&public).is_err());
            accepted.push(outputs.remove(0));
        }
        assert_eq!(accepted[0].parameters, accepted[1].parameters);
        assert_eq!(accepted[0].product * accepted[1].product, p1[3]);
        let bucket_root = hash(&[accepted[0].bucket_hash, accepted[1].bucket_hash]);
        let route_root = hash(&[accepted[0].parameters[0], hash(&[0]), hash(&[1])]);
        let p3 = query(&ids[2..], &xs[2..], 1, 4, 1, accepted[0].bucket_hash)?;
        assert_eq!(p3[3].to_canonical_u64(), bucket_root);
        assert_eq!(p3[4].to_canonical_u64(), route_root);
        result_hashes.push(p3[5].to_canonical_u64());
        context_roots.extend([bucket_root, route_root]);
    }
    context_roots.extend([1, 2]);
    let items = vec![vec![hash(&[5, 0]), hash(&[7, 1])]; 2];
    for (digest, row) in result_hashes.iter().zip(&items) {
        assert_eq!(*digest, hash(row));
    }
    let metrics = proof4_merge_proof(
        result_hashes,
        items,
        vec![5, 7, 0, 0],
        vec![0, 1, 1000, 1000],
        hash(&context_roots),
        0,
        1000,
    )?;
    assert!(metrics.verified);
    Ok(())
}
