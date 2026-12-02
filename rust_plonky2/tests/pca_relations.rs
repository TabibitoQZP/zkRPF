use zkrpf_plonky2::prelude::*;
use zkrpf_plonky2::pca::{PcaModel, PcaQueryStatement};
use zkrpf_plonky2::proof1::gadgets::proof1_pca_bound_gadget;
use zkrpf_plonky2::proof1::proof::{chunk_commitment, PcaChunkStatement};
use zkrpf_plonky2::proof2::gadgets::proof2_hash_pca_gadget;
use zkrpf_plonky2::proof2::verify::RawBucketStatement;
use zkrpf_plonky2::proof3::gadgets::proof3_public_pca_gadget;
use zkrpf_plonky2::utils::input::*;

fn hash(x: &[u64]) -> u64 {
    PoseidonHash::hash_no_pad(&x.iter().copied().map(F::from_canonical_u64).collect::<Vec<_>>())
        .elements[0].to_canonical_u64()
}
fn prove(b: CircuitBuilder<F,D>, pw: PartialWitness<F>) -> Result<Vec<F>> {
    let data = b.build::<C>();
    assert!(data.common.config.zero_knowledge);
    let proof = data.prove(pw)?; let public = proof.public_inputs.clone(); data.verify(proof)?;
    Ok(public)
}
fn rejected(f: impl FnOnce() -> Result<Vec<F>>) {
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).map_or(true, |r| r.is_err()));
}
fn model() -> PcaModel { PcaModel { w: vec![vec![2,0]], mean: vec![1,1] } }
fn p1(xs: &[Vec<i64>], model: &PcaModel, st: &PcaChunkStatement) -> Result<Vec<F>> {
    let mut b = make_builder(); let mut pw = PartialWitness::new();
    let x = add_i64_matrix(&mut b,&mut pw,xs)?;
    let ids = add_u64_vec(&mut b,&mut pw,&[1,3,5,7])?;
    let w = add_i64_matrix(&mut b,&mut pw,&model.w)?;
    let mu = add_i64_vec(&mut b,&mut pw,&model.mean)?;
    let a = add_u64_target(&mut b,&mut pw,st.alpha)?;
    let beta = add_u64_vec(&mut b,&mut pw,&st.betas)?;
    let snapshot = add_u64_target(&mut b,&mut pw,st.snapshot_id)?;
    let chunk = add_u64_target(&mut b,&mut pw,st.chunk_id)?;
    let salt = add_u64_vec(&mut b,&mut pw,&[21,22,23,24])?;
    let cb = add_u64_target(&mut b,&mut pw,st.commitment)?;
    let ct = add_u64_target(&mut b,&mut pw,st.model_commitment)?;
    proof1_pca_bound_gadget(&mut b,&x,&ids,&w,&mu,a,&beta,snapshot,chunk,&salt,cb,ct);
    prove(b,pw)
}
fn p2(xs: &[Vec<i64>], ids: &[u64], route: u64, zvalue: i64) -> Result<Vec<F>> {
    let mut b = make_builder(); let mut pw = PartialWitness::new();
    let v = add_u64_matrix(&mut b,&mut pw,&[vec![1;ids.len()]])?;
    let p = add_u64_matrix(&mut b,&mut pw,&[ids.to_vec()])?;
    let x = vec![add_i64_matrix(&mut b,&mut pw,xs)?];
    let z = vec![add_i64_matrix(&mut b,&mut pw,&vec![vec![zvalue];ids.len()])?];
    let a = vec![add_i64_matrix(&mut b,&mut pw,&[vec![1]])?];
    let theta = add_i64_matrix(&mut b,&mut pw,&[vec![2]])?;
    let cut = add_u64_matrix(&mut b,&mut pw,&[vec![4]])?;
    let route = add_u64_matrix(&mut b,&mut pw,&[vec![route]])?;
    let dummy = add_u64_target(&mut b,&mut pw,0)?;
    let alpha = add_u64_target(&mut b,&mut pw,5)?;
    let beta = add_u64_vec(&mut b,&mut pw,&[13,17,19])?;
    proof2_hash_pca_gadget(&mut b,&v,&p,&x,&z,&a,&theta,&cut,&route,dummy,alpha,&beta,true);
    prove(b,pw)
}
fn p3(xs: &[Vec<i64>], zq: i64, sibling: u64, model_digest: u64) -> Result<Vec<F>> {
    let mut b = make_builder(); let mut pw = PartialWitness::new();
    let q = add_i64_vec(&mut b,&mut pw,&[2,2])?;
    let zq = add_i64_vec(&mut b,&mut pw,&[zq])?;
    let ct = add_u64_target(&mut b,&mut pw,model_digest)?;
    let v = add_u64_matrix(&mut b,&mut pw,&[vec![1,1]])?;
    let p = add_u64_matrix(&mut b,&mut pw,&[vec![5,7]])?;
    let x = vec![add_i64_matrix(&mut b,&mut pw,xs)?];
    let hz = add_u64_matrix(&mut b,&mut pw,&[vec![hash(&[2]);2]])?;
    let a = vec![add_i64_matrix(&mut b,&mut pw,&[vec![1]])?];
    let theta = add_i64_matrix(&mut b,&mut pw,&[vec![2]])?;
    let cut = add_u64_matrix(&mut b,&mut pw,&[vec![4]])?;
    let path = add_u64_matrix(&mut b,&mut pw,&[vec![1]])?;
    let rs = add_u64_matrix(&mut b,&mut pw,&[vec![hash(&[0])]])?;
    let bs = add_u64_matrix(&mut b,&mut pw,&[vec![sibling]])?;
    let pad = add_u64_target(&mut b,&mut pw,1000)?;
    proof3_public_pca_gadget(&mut b,&q,&zq,ct,&v,&p,&x,&hz,&a,&theta,&cut,&path,&rs,&bs,pad);
    prove(b,pw)
}

#[test]
fn centered_pca_construction_query_and_tampering() -> Result<()> {
    let model = model();
    assert_eq!(model.project(&[-2,3])?, vec![-6]);
    let xs = vec![vec![2,0],vec![2,1],vec![2,2],vec![2,3]];
    let ids = [1,3,5,7];
    let st = PcaChunkStatement { snapshot_id:101,chunk_id:3,records:4,raw_dim:2,reduced_dim:1,
        commitment:chunk_commitment(&xs,&ids,101,3,&[21,22,23,24])?,
        model_commitment:model.commitment()?,alpha:5,betas:vec![13,17,19] };
    let public = p1(&xs,&model,&st)?;
    let product = st.check_public_inputs(&public)?;
    let expected: F = xs.iter().zip(ids).map(|(x,id)| F::ONE - F::from_canonical_u64(5*id)
        - signed_to_field(13*x[0]+17*x[1]+19*2)).product();
    assert_eq!(product,expected);
    let mut changed = xs.clone(); changed[0][0] += 1;
    rejected(|| p1(&changed,&model,&st));
    let mut wrong_model = model.clone(); wrong_model.w[0][0] += 1;
    rejected(|| p1(&xs,&wrong_model,&st));
    wrong_model = model.clone(); wrong_model.mean[0] += 1;
    rejected(|| p1(&xs,&wrong_model,&st));
    let mut wrong_statement = st.clone(); wrong_statement.model_commitment ^= 1;
    assert!(wrong_statement.check_public_inputs(&public).is_err());
    let mut outputs = Vec::new();
    for side in 0..2 {
        let pi = p2(&xs[2*side..2*side+2],&ids[2*side..2*side+2],side as u64,2)?;
        let statement = RawBucketStatement {records:4,routes:vec![vec![side as u64]],
            projections:vec![vec![hash(&[1])]],dummy_payload:0,alpha:5,betas:st.betas.clone()};
        outputs.push(statement.check_public_inputs(&pi)?.remove(0));
    }
    assert_eq!(outputs[0].product * outputs[1].product, product);
    assert_eq!(outputs[0].parameters,outputs[1].parameters);
    // Wrong z can satisfy a local route but cannot preserve the product or committed bucket.
    let forged = p2(&xs[2..],&ids[2..],1,3)?;
    assert_ne!(forged[9],outputs[1].product);
    assert_ne!(forged[10].to_canonical_u64(),outputs[1].bucket_hash);
    rejected(|| p2(&xs[..2],&ids[..2],1,2)); // strict payload tie
    let root = hash(&[outputs[0].bucket_hash,outputs[1].bucket_hash]);
    let route = hash(&[outputs[0].parameters[0],hash(&[0]),hash(&[1])]);
    let mut statement = PcaQueryStatement { model:model.clone(), model_commitment:st.model_commitment,
        query:vec![2,2],pad_distance:1000,roots:vec![[root,route]] };
    let pi = p3(&xs[2..],2,outputs[0].bucket_hash,st.model_commitment)?;
    assert_eq!(pi.len(),2+1+2+3); // no W in P3 public inputs
    let results = statement.check_public_inputs(&pi)?;
    // Original distances 0 and 1, even though BOTH reduced distances are zero.
    assert_eq!(results[0],hash(&[hash(&[5,0]),hash(&[7,1])]));
    let forged_query = p3(&xs[2..],3,outputs[0].bucket_hash,st.model_commitment)?;
    assert!(statement.check_public_inputs(&forged_query).is_err()); // valid SNARK, rejected statement
    statement.roots[0][0] ^= 1; assert!(statement.check_public_inputs(&pi).is_err());
    statement.roots[0][0] ^= 1;
    statement.model.mean[0] += 1; assert!(statement.check_public_inputs(&pi).is_err());
    // Repeated tree yields duplicate candidates; unchanged P4 checks original-space reranking.
    let metrics = zkrpf_plonky2::proof4::proof::proof4_merge_proof(
        vec![results[0];2], vec![vec![hash(&[5,0]),hash(&[7,1])];2],
        vec![5,7,0,0], vec![0,1,1000,1000], hash(&[root,route,st.model_commitment,2,2]),0,1000)?;
    assert!(metrics.verified);
    Ok(())
}
