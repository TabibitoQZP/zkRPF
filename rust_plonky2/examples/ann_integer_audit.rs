//! Read a fixture exported by integer_quality.py and verify actual P1--P4 outputs.
//! This is a conformance test, not a million-record proof benchmark.
use zkrpf_plonky2::prelude::*;
use zkrpf_plonky2::utils::input::*;
use zkrpf_plonky2::pca::{PcaModel, PcaQueryStatement};
use zkrpf_plonky2::proof1::gadgets::{proof1_vector_gadget, proof1_pca_bound_gadget};
use zkrpf_plonky2::proof1::proof::{chunk_commitment, RawChunkStatement, PcaChunkStatement};
use zkrpf_plonky2::proof2::gadgets::{proof2_hash_raw_gadget, proof2_hash_pca_gadget};
use zkrpf_plonky2::proof2::verify::RawBucketStatement;
use zkrpf_plonky2::proof3::gadgets::{proof3_hash_raw_gadget, proof3_public_pca_gadget};
use zkrpf_plonky2::proof4::proof::proof4_merge_proof;

fn hash(x: &[u64]) -> u64 {
    PoseidonHash::hash_no_pad(&x.iter().copied().map(F::from_canonical_u64).collect::<Vec<_>>())
        .elements[0].to_canonical_u64()
}
fn hs(x: &[i64]) -> u64 {
    PoseidonHash::hash_no_pad(&x.iter().copied().map(signed_to_field).collect::<Vec<_>>())
        .elements[0].to_canonical_u64()
}
fn prove(b: CircuitBuilder<F,D>, pw: PartialWitness<F>, label: &str) -> Result<Vec<F>> {
    let start = std::time::Instant::now();
    let data = b.build::<C>();
    assert!(data.common.config.zero_knowledge);
    let proof = data.prove(pw)?;
    let public = proof.public_inputs.clone();
    data.verify(proof)?;
    println!("verified {} zk=true seconds={:.3}", label, start.elapsed().as_secs_f64());
    Ok(public)
}
struct Input { values: Vec<i64>, pos: usize }
impl Input {
    fn one(&mut self) -> i64 { let x = self.values[self.pos]; self.pos += 1; x }
    fn vec(&mut self, n: usize) -> Vec<i64> { (0..n).map(|_| self.one()).collect() }
    fn mat(&mut self, n: usize, d: usize) -> Vec<Vec<i64>> { (0..n).map(|_| self.vec(d)).collect() }
}
#[derive(Clone)]
struct Node { a: Vec<i64>, theta: i64, cut: u64 }
struct Tree { nodes: Vec<Node>, buckets: Vec<Vec<u64>>, selected: usize }
fn path(h: usize, leaf: usize) -> Vec<u64> {
    (0..h).map(|level| ((leaf >> (h-1-level)) & 1) as u64).collect()
}
fn node_indices(bits: &[u64]) -> Vec<usize> {
    let mut node=0;
    bits.iter().map(|bit| {let old=node; node=node*2+1+*bit as usize; old}).collect()
}
fn main() -> Result<()> {
    let file = std::env::args().nth(1).expect("fixture path");
    let text = std::fs::read_to_string(&file)?;
    let mut input = Input {values: text.split_whitespace().map(|v| v.parse().unwrap()).collect(),pos:0};
    let pca=input.one()!=0;
    let n=input.one() as usize; let dx=input.one() as usize; let dz=input.one() as usize;
    let l=input.one() as usize; let h=input.one() as usize; let s=input.one() as usize;
    let xs=input.mat(n,dx); let q=input.vec(dx);
    assert!(xs.iter().flatten().chain(&q).all(|v| (0..=255).contains(v)));
    let model=if pca {Some(PcaModel {w:input.mat(dz,dx),mean:input.vec(dx)})} else {None};
    let zs=if pca {input.mat(n,dz)} else {xs.clone()};
    let zq=if pca {input.vec(dz)} else {q.clone()};
    if let Some(m)=&model {
        for (x,z) in xs.iter().zip(&zs) {assert_eq!(&m.project(x)?,z);}
        assert_eq!(m.project(&q)?,zq);
    }
    let leaf_count=1<<h;
    let trees:Vec<Tree>=(0..l).map(|_| {
        let nodes=(0..leaf_count-1).map(|_| Node {a:input.vec(dz),theta:input.one(),cut:input.one() as u64}).collect();
        let buckets=(0..leaf_count).map(|_| input.vec(s).iter().map(|v| *v as u64).collect()).collect();
        Tree {nodes,buckets,selected:input.one() as usize}
    }).collect();
    let output_ids:Vec<u64>=input.vec(l*s).iter().map(|v| *v as u64).collect();
    let output_dist:Vec<u64>=input.vec(l*s).iter().map(|v| *v as u64).collect();
    assert_eq!(input.pos,input.values.len());
    let ids:Vec<u64>=(1..=n as u64).collect();
    let pad=dx as u64*255*255+1;
    let salt=[21,22,23,24];
    let cb=chunk_commitment(&xs,&ids,101,3,&salt)?;
    let cm=match &model {Some(m)=>m.commitment()?,None=>0};
    // Deterministic test challenges only; not an interactive setup implementation.
    let alpha=5;
    let beta:Vec<u64>=(0..dx+if pca {dz} else {0}).map(|i| 13+2*i as u64).collect();
    let mut b=make_builder(); let mut pw=PartialWitness::new();
    let xt=add_i64_matrix(&mut b,&mut pw,&xs)?;
    let it=add_u64_vec(&mut b,&mut pw,&ids)?;
    let at=add_u64_target(&mut b,&mut pw,alpha)?;
    let bt=add_u64_vec(&mut b,&mut pw,&beta)?;
    let sn=add_u64_target(&mut b,&mut pw,101)?;
    let ch=add_u64_target(&mut b,&mut pw,3)?;
    let sa=add_u64_vec(&mut b,&mut pw,&salt)?;
    let ct=add_u64_target(&mut b,&mut pw,cb)?;
    if let Some(m)=&model {
        let wt=add_i64_matrix(&mut b,&mut pw,&m.w)?;
        let mt=add_i64_vec(&mut b,&mut pw,&m.mean)?;
        let cmt=add_u64_target(&mut b,&mut pw,cm)?;
        proof1_pca_bound_gadget(&mut b,&xt,&it,&wt,&mt,at,&bt,sn,ch,&sa,ct,cmt);
    } else {proof1_vector_gadget(&mut b,&xt,&it,at,&bt,sn,ch,&sa,ct);}
    let public=prove(b,pw,"P1")?;
    let product=if pca {
        PcaChunkStatement {snapshot_id:101,chunk_id:3,records:n,raw_dim:dx,reduced_dim:dz,
            commitment:cb,model_commitment:cm,alpha,betas:beta.clone()}.check_public_inputs(&public)?
    } else {
        RawChunkStatement {snapshot_id:101,chunk_id:3,records:n,dim:dx,commitment:cb,alpha,betas:beta.clone()}
            .check_public_inputs(&public)?
    };
    let mut results=Vec::new(); let mut items=Vec::new(); let mut context=vec![cb,cm];
    for (ti,tree) in trees.iter().enumerate() {
        let mut bucket_hashes=vec![0u64;2*leaf_count-1];
        let mut route_hashes=vec![0u64;2*leaf_count-1];
        let mut parameters=vec![None;leaf_count-1];
        let mut tree_product=F::ONE;
        for leaf in 0..leaf_count {
            let bits=path(h,leaf); let ni=node_indices(&bits);
            let p=&tree.buckets[leaf];
            let v:Vec<u64>=p.iter().map(|id| u64::from(*id!=0)).collect();
            let x:Vec<Vec<i64>>=p.iter().map(|id| if *id==0 {vec![0;dx]} else {xs[*id as usize-1].clone()}).collect();
            let z:Vec<Vec<i64>>=p.iter().map(|id| if *id==0 {vec![0;dz]} else {zs[*id as usize-1].clone()}).collect();
            let a:Vec<Vec<i64>>=ni.iter().map(|i| tree.nodes[*i].a.clone()).collect();
            let theta:Vec<i64>=ni.iter().map(|i| tree.nodes[*i].theta).collect();
            let cut:Vec<u64>=ni.iter().map(|i| tree.nodes[*i].cut).collect();
            let mut b=make_builder(); let mut pw=PartialWitness::new();
            let vt=vec![add_u64_vec(&mut b,&mut pw,&v)?];
            let pt=vec![add_u64_vec(&mut b,&mut pw,p)?];
            let xt=vec![add_i64_matrix(&mut b,&mut pw,&x)?];
            let zt=if pca {vec![add_i64_matrix(&mut b,&mut pw,&z)?]} else {vec![]};
            let at=vec![add_i64_matrix(&mut b,&mut pw,&a)?];
            let tt=vec![add_i64_vec(&mut b,&mut pw,&theta)?];
            let cutt=vec![add_u64_vec(&mut b,&mut pw,&cut)?];
            let rt=vec![add_u64_vec(&mut b,&mut pw,&bits)?];
            let dummy=add_u64_target(&mut b,&mut pw,0)?;
            let al=add_u64_target(&mut b,&mut pw,alpha)?;
            let be=add_u64_vec(&mut b,&mut pw,&beta)?;
            if pca {proof2_hash_pca_gadget(&mut b,&vt,&pt,&xt,&zt,&at,&tt,&cutt,&rt,dummy,al,&be,true);}
            else {proof2_hash_raw_gadget(&mut b,&vt,&pt,&xt,&at,&tt,&cutt,&rt,dummy,al,&be);}
            let public=prove(b,pw,&format!("P2 tree={} leaf={}",ti,leaf))?;
            let st=RawBucketStatement {records:n as u64,routes:vec![bits.clone()],
                projections:vec![a.iter().map(|r|hs(r)).collect()],dummy_payload:0,alpha,betas:beta.clone()};
            let got=st.check_public_inputs(&public)?.remove(0);
            tree_product*=got.product;
            for (level, node) in ni.iter().enumerate() {
                let expected=hash(&[hs(&a[level]),signed_to_field(theta[level]).to_canonical_u64(),cut[level]]);
                assert_eq!(got.parameters[level],expected);
                if let Some(old)=parameters[*node] {assert_eq!(old,expected);}
                parameters[*node]=Some(expected);
            }
            let slot_hashes:Vec<u64>=(0..s).map(|j| {
                let mut slot=vec![v[j],p[j],hs(&x[j])];
                if pca {slot.push(hs(&z[j]));} hash(&slot)
            }).collect();
            assert_eq!(got.bucket_hash,hash(&slot_hashes));
            bucket_hashes[leaf_count-1+leaf]=got.bucket_hash;
            route_hashes[leaf_count-1+leaf]=hash(&bits);
        }
        assert_eq!(tree_product,product);
        for node in (0..leaf_count-1).rev() {
            bucket_hashes[node]=hash(&[bucket_hashes[2*node+1],bucket_hashes[2*node+2]]);
            route_hashes[node]=hash(&[parameters[node].unwrap(),route_hashes[2*node+1],route_hashes[2*node+2]]);
        }
        let bits=path(h,tree.selected); let ni=node_indices(&bits);
        let p=&tree.buckets[tree.selected];
        let v:Vec<u64>=p.iter().map(|id| u64::from(*id!=0)).collect();
        let x:Vec<Vec<i64>>=p.iter().map(|id| if *id==0 {vec![0;dx]} else {xs[*id as usize-1].clone()}).collect();
        let zh:Vec<u64>=p.iter().map(|id| if *id==0 {hs(&vec![0;dz])} else {hs(&zs[*id as usize-1])}).collect();
        let a:Vec<Vec<i64>>=ni.iter().map(|i|tree.nodes[*i].a.clone()).collect();
        let theta:Vec<i64>=ni.iter().map(|i|tree.nodes[*i].theta).collect();
        let cut:Vec<u64>=ni.iter().map(|i|tree.nodes[*i].cut).collect();
        let rs:Vec<u64>=ni.iter().zip(&bits).map(|(node,bit)|route_hashes[2*node+2-*bit as usize]).collect();
        let bs:Vec<u64>=ni.iter().zip(&bits).map(|(node,bit)|bucket_hashes[2*node+2-*bit as usize]).collect();
        let mut b=make_builder(); let mut pw=PartialWitness::new();
        let qt=add_i64_vec(&mut b,&mut pw,&q)?;
        let vt=vec![add_u64_vec(&mut b,&mut pw,&v)?];
        let pt=vec![add_u64_vec(&mut b,&mut pw,p)?];
        let xt=vec![add_i64_matrix(&mut b,&mut pw,&x)?];
        let at=vec![add_i64_matrix(&mut b,&mut pw,&a)?];
        let tt=vec![add_i64_vec(&mut b,&mut pw,&theta)?];
        let cutt=vec![add_u64_vec(&mut b,&mut pw,&cut)?];
        let bit=vec![add_u64_vec(&mut b,&mut pw,&bits)?];
        let rst=vec![add_u64_vec(&mut b,&mut pw,&rs)?];
        let bst=vec![add_u64_vec(&mut b,&mut pw,&bs)?];
        let padt=add_u64_target(&mut b,&mut pw,pad)?;
        if pca {
            let zqt=add_i64_vec(&mut b,&mut pw,&zq)?;
            let cmt=add_u64_target(&mut b,&mut pw,cm)?;
            let zht=vec![add_u64_vec(&mut b,&mut pw,&zh)?];
            proof3_public_pca_gadget(&mut b,&qt,&zqt,cmt,&vt,&pt,&xt,&zht,&at,&tt,&cutt,&bit,&rst,&bst,padt);
        } else {proof3_hash_raw_gadget(&mut b,&qt,&vt,&pt,&xt,&at,&tt,&cutt,&bit,&rst,&bst,padt);}
        let public=prove(b,pw,&format!("P3 tree={}",ti))?;
        let result=if let Some(m)=&model {
            PcaQueryStatement {model:m.clone(),model_commitment:cm,query:q.clone(),pad_distance:pad,
                roots:vec![[bucket_hashes[0],route_hashes[0]]]}.check_public_inputs(&public)?[0]
        } else {
            let pi:Vec<u64>=public.iter().map(|v|v.to_canonical_u64()).collect();
            let mut expected=q.iter().map(|v|*v as u64).collect::<Vec<_>>();
            expected.extend([pad,bucket_hashes[0],route_hashes[0]]);
            assert_eq!(pi[..expected.len()],expected);
            assert_eq!(pi.len(),expected.len()+1);
            pi[expected.len()]
        };
        let item:Vec<u64>=p.iter().zip(&x).map(|(id,row)| {
            let dist=if *id==0 {pad} else {q.iter().zip(row).map(|(a,b)|(a-b).pow(2) as u64).sum()};
            hash(&[*id,dist])
        }).collect();
        assert_eq!(result,hash(&item));
        results.push(result); items.push(item); context.extend([bucket_hashes[0],route_hashes[0]]);
    }
    context.extend(q.iter().map(|v| *v as u64));
    let metrics=proof4_merge_proof(results,items,output_ids,output_dist,hash(&context),0,pad)?;
    assert!(metrics.verified);
    println!("PASS fixture={} raw_dim={} reduced_dim={} P1=1 P2={} P3={} P4=1 zk=true",file,dx,dz,l*leaf_count,l);
    Ok(())
}
