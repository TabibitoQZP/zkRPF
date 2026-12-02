use zkrpf_plonky2::prelude::*;
use zkrpf_plonky2::pca::PcaModel;
use zkrpf_plonky2::proof1::gadgets::{proof1_pca_bound_gadget,proof1_pca_fixed_gadget};
use zkrpf_plonky2::proof1::proof::{chunk_commitment,PcaChunkStatement};
use zkrpf_plonky2::utils::input::*;
use plonky2::plonk::circuit_data::CircuitData;

fn build(fixed:bool, model:&PcaModel, xs:&[Vec<i64>], st:&PcaChunkStatement)
    -> Result<(CircuitData<F,C,D>,PartialWitness<F>)> {
    let mut b=make_builder(); let mut pw=PartialWitness::new();
    let x=add_i64_matrix(&mut b,&mut pw,xs)?;
    let p=add_u64_vec(&mut b,&mut pw,&[1,2])?;
    let w=if fixed {model.w.iter().map(|r|r.iter().map(|v|b.constant(signed_to_field(*v))).collect()).collect()}
        else {add_i64_matrix(&mut b,&mut pw,&model.w)?};
    let mean=if fixed {model.mean.iter().map(|v|b.constant(signed_to_field(*v))).collect()}
        else {add_i64_vec(&mut b,&mut pw,&model.mean)?};
    let alpha=add_u64_target(&mut b,&mut pw,st.alpha)?;
    let beta=add_u64_vec(&mut b,&mut pw,&st.betas)?;
    let sn=add_u64_target(&mut b,&mut pw,st.snapshot_id)?;
    let ch=add_u64_target(&mut b,&mut pw,st.chunk_id)?;
    let salt=add_u64_vec(&mut b,&mut pw,&[21,22,23,24])?;
    let cb=add_u64_target(&mut b,&mut pw,st.commitment)?;
    let cm=add_u64_target(&mut b,&mut pw,st.model_commitment)?;
    if fixed {proof1_pca_fixed_gadget(&mut b,&x,&p,&w,&mean,alpha,&beta,sn,ch,&salt,cb,cm);}
    else {proof1_pca_bound_gadget(&mut b,&x,&p,&w,&mean,alpha,&beta,sn,ch,&salt,cb,cm);}
    let data=b.build::<C>(); assert!(data.common.config.zero_knowledge);
    Ok((data,pw))
}
fn reject(f:impl FnOnce()->Result<()>) {
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).map_or(true,|r|r.is_err()));
}
#[test]
fn fixed_model_preserves_relation_and_binds_model() -> Result<()> {
    let model=PcaModel {w:vec![vec![2,0,-1],vec![1,3,0]],mean:vec![1,2,1]};
    let xs=vec![vec![1,2,3],vec![4,5,6]];
    let st=PcaChunkStatement {snapshot_id:101,chunk_id:0,records:2,raw_dim:3,reduced_dim:2,
        commitment:chunk_commitment(&xs,&[1,2],101,0,&[21,22,23,24])?,
        model_commitment:model.commitment()?,alpha:5,betas:vec![13,17,19,23,29]};
    assert_eq!(model.project(&xs[0])?,vec![-2,0]);
    assert_eq!(model.project(&xs[1])?,vec![1,12]);
    let (generic,pw)=build(false,&model,&xs,&st)?;
    let gp=generic.prove(pw)?;generic.verify(gp.clone())?;
    let (fixed,pw)=build(true,&model,&xs,&st)?;
    let fp=fixed.prove(pw)?;fixed.verify(fp.clone())?;
    assert_eq!(gp.public_inputs,fp.public_inputs);
    st.check_public_inputs(&fp.public_inputs)?;
    let mut changed=xs.clone();changed[0][1]+=1;
    reject(|| {let (d,pw)=build(true,&model,&changed,&st)?;d.verify(d.prove(pw)?) });
    let mut different=model.clone();different.w[0][0]+=1;
    reject(|| {let (d,pw)=build(true,&different,&xs,&st)?;d.verify(d.prove(pw)?) });
    let mut wrong=st.clone();wrong.model_commitment^=1;
    assert!(wrong.check_public_inputs(&fp.public_inputs).is_err());
    // A verifier accepts model-specific verifier data, not arbitrary provider-supplied circuits.
    let mut other=st.clone();other.model_commitment=different.commitment()?;
    let (other_data,_)=build(true,&different,&xs,&other)?;
    assert_ne!(fixed.verifier_only.circuit_digest,other_data.verifier_only.circuit_digest);
    reject(|| other_data.verify(fp));
    Ok(())
}

#[test]
#[should_panic(expected="fixed PCA model requires constant targets")]
fn fixed_model_rejects_witness_coefficients() {
    let mut b=make_builder();
    let x=vec![b.add_virtual_targets(2)];let ids=b.add_virtual_targets(1);
    let w=vec![b.add_virtual_targets(2)];let mean=b.add_virtual_targets(2);
    let alpha=b.add_virtual_target();let beta=b.add_virtual_targets(3);
    let sn=b.add_virtual_target();let ch=b.add_virtual_target();let salt=b.add_virtual_targets(4);
    let cb=b.add_virtual_target();let cm=b.add_virtual_target();
    proof1_pca_fixed_gadget(&mut b,&x,&ids,&w,&mean,alpha,&beta,sn,ch,&salt,cb,cm);
}
