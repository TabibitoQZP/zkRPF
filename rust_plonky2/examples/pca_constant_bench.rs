//! Generic, model-specialized, and verifier-folded PCA P1 benchmarks.
use zkrpf_plonky2::prelude::*;
use zkrpf_plonky2::pca::PcaModel;
use zkrpf_plonky2::proof1::folded::FoldedPcaChallenge;
use zkrpf_plonky2::proof1::gadgets::{proof1_pca_bound_gadget, proof1_pca_fixed_gadget, proof1_pca_folded_gadget};
use zkrpf_plonky2::proof1::proof::{chunk_commitment, PcaChunkStatement};
use zkrpf_plonky2::utils::input::*;
use zkrpf_plonky2::utils::metrics::{current_rss_kb, peak_rss_kb};
use std::io::Write;
use std::time::Instant;

fn read_u64(data: &[u8], pos: &mut usize) -> u64 {
    let end = *pos + 8;
    let value = u64::from_le_bytes(data[*pos..end].try_into().unwrap());
    *pos = end; value
}
fn read_i64(data: &[u8], pos: &mut usize) -> i64 { read_u64(data, pos) as i64 }
fn elapsed(start: Instant) -> f64 { start.elapsed().as_secs_f64() * 1000.0 }
fn main() -> Result<()> {
    let args:Vec<_> = std::env::args().collect();
    anyhow::ensure!(args.len()==6,"usage: fixture mode(generic|fixed|folded) chunk repetitions csv");
    let mode = args[2].as_str();
    anyhow::ensure!(matches!(mode, "fixed" | "generic" | "folded"), "bad mode");
    let n:usize=args[3].parse()?; let reps:usize=args[4].parse()?;
    let blob=std::fs::read(&args[1])?;
    let mut pos=0;
    anyhow::ensure!(read_u64(&blob,&mut pos)==0x5649535441503143,"bad fixture magic");
    let records=read_u64(&blob,&mut pos) as usize;
    let dx=read_u64(&blob,&mut pos) as usize;
    let dz=read_u64(&blob,&mut pos) as usize;
    anyhow::ensure!(reps>0 && n>0 && n*reps<=records,"insufficient fixture rows");
    let mean:Vec<_>=(0..dx).map(|_|read_i64(&blob,&mut pos)).collect();
    let w:Vec<Vec<_>>=(0..dz).map(|_|(0..dx).map(|_|read_i64(&blob,&mut pos)).collect()).collect();
    let all_x:Vec<Vec<_>>=(0..records).map(|_|(0..dx).map(|_|read_i64(&blob,&mut pos)).collect()).collect();
    anyhow::ensure!(pos==blob.len(),"trailing fixture bytes");
    let model=PcaModel {w,mean}; model.validate()?;
    let cm=model.commitment()?;
    let mut csv=std::fs::File::create(&args[5])?;
    writeln!(csv,"mode,chunk,iteration,raw_dim,reduced_dim,zero_knowledge,verified,logical_gates,degree_bits,public_inputs,prep_ms,synthesis_ms,build_ms,prove_ms,compress_ms,verify_ms,wall_ms,proof_bytes,rss_after_synthesis_kb,rss_after_build_kb,rss_after_prove_kb,current_rss_kb,peak_rss_kb,model_commitment,chunk_commitment,product,public_digest,vk_digest")?;
    for iteration in 0..reps {
        let wall=Instant::now(); let tick=Instant::now();
        let offset=iteration*n;
        let xs=&all_x[offset..offset+n];
        let ids:Vec<u64>=(offset+1..offset+n+1).map(|i|i as u64).collect();
        let salt=[21+iteration as u64,22,23,24];
        let cb=chunk_commitment(xs,&ids,101,iteration as u64,&salt)?;
        // The isolated folded P1 run uses chunk/model-bound component challenges.
        // A complete construction passes the common forest transcript challenges instead.
        let (alpha,beta) = if mode == "folded" {
            let seed = PoseidonHash::hash_no_pad(&[0x46504341,101,iteration as u64,cb,cm]
                .map(F::from_canonical_u64));
            let challenges: Vec<_> = (0..=dx+dz).map(|j| {
                let mut input = seed.elements.to_vec();
                input.push(F::from_canonical_usize(j));
                PoseidonHash::hash_no_pad(&input).elements[0].to_canonical_u64()
            }).collect();
            (challenges[0],challenges[1..].to_vec())
        } else {
            (5+iteration as u64,(0..dx+dz).map(|j|13+2*j as u64+iteration as u64).collect())
        };
        let mut expected=F::ONE;
        for (x,id) in xs.iter().zip(&ids) {
            let z=model.project(x)?;
            let linear=x.iter().chain(&z).zip(&beta).fold(
                F::from_canonical_u64(alpha)*F::from_canonical_u64(*id),
                |acc,(value,coefficient)|acc+signed_to_field(*value)*F::from_canonical_u64(*coefficient));
            expected*=F::ONE-linear;
        }
        let statement=PcaChunkStatement {snapshot_id:101,chunk_id:iteration as u64,records:n,
            raw_dim:dx,reduced_dim:dz,commitment:cb,model_commitment:cm,alpha,betas:beta.clone()};
        let folded = if mode == "folded" {
            Some(FoldedPcaChallenge::derive(&model, cm, alpha, &beta)?)
        } else {None};
        let prep_ms=elapsed(tick); let tick=Instant::now();
        let mut b=make_builder(); let mut pw=PartialWitness::new();
        let xt=add_i64_matrix(&mut b,&mut pw,xs)?;
        let it=add_u64_vec(&mut b,&mut pw,&ids)?;
        let model_targets = match mode {
            "folded" => None,
            "fixed" => {
                let wt = model.w.iter().map(|row| row.iter().map(|&v| b.constant(signed_to_field(v))).collect()).collect::<Vec<Vec<_>>>();
                let mt = model.mean.iter().map(|&v| b.constant(signed_to_field(v))).collect::<Vec<_>>();
                Some((wt, mt))
            }
            _ => Some((add_i64_matrix(&mut b, &mut pw, &model.w)?, add_i64_vec(&mut b, &mut pw, &model.mean)?)),
        };
        let at=add_u64_target(&mut b,&mut pw,alpha)?;
        let weights = folded.as_ref().map_or(beta.as_slice(), |v| v.weights());
        let bt=add_u64_vec(&mut b,&mut pw,weights)?;
        let sn=add_u64_target(&mut b,&mut pw,101)?;
        let ch=add_u64_target(&mut b,&mut pw,iteration as u64)?;
        let sa=add_u64_vec(&mut b,&mut pw,&salt)?;
        let ct=add_u64_target(&mut b,&mut pw,cb)?;
        if let Some(coefficients) = &folded {
            let intercept = add_u64_target(&mut b, &mut pw, coefficients.intercept())?;
            proof1_pca_folded_gadget(&mut b,&xt,&it,at,&bt,intercept,sn,ch,&sa,ct);
        } else if let Some((wt, mt)) = model_targets {
            let cmt=add_u64_target(&mut b,&mut pw,cm)?;
            if mode == "fixed" {proof1_pca_fixed_gadget(&mut b,&xt,&it,&wt,&mt,at,&bt,sn,ch,&sa,ct,cmt);}
            else {proof1_pca_bound_gadget(&mut b,&xt,&it,&wt,&mt,at,&bt,sn,ch,&sa,ct,cmt);}
        }
        let gates=b.num_gates(); let synthesis_ms=elapsed(tick);
        let rss_synthesis=current_rss_kb(); let tick=Instant::now();
        let data=b.build::<C>(); let build_ms=elapsed(tick);
        assert!(data.common.config.zero_knowledge);
        let degree=data.common.degree_bits(); let pi_count=data.common.num_public_inputs;
        let vk=data.verifier_only.circuit_digest.elements[0].to_canonical_u64();
        let rss_build=current_rss_kb(); let tick=Instant::now();
        let proof=data.prove(pw)?; let prove_ms=elapsed(tick); let rss_prove=current_rss_kb();
        let public=proof.public_inputs.clone(); let tick=Instant::now();
        let compressed=data.compress(proof)?; let proof_bytes=compressed.to_bytes().len();
        let compress_ms=elapsed(tick); let tick=Instant::now();
        data.verify_compressed(compressed)?;
        let product=if let Some(coefficients) = &folded {
            coefficients.check_chunk(&public,101,iteration as u64,n,cb)?
        } else {statement.check_public_inputs(&public)?};
        assert_eq!(product,expected,"verified product differs from explicit centered PCA oracle");
        let verify_ms=elapsed(tick);
        let public_digest=PoseidonHash::hash_no_pad(&public).elements[0].to_canonical_u64();
        writeln!(csv,"{},{},{},{},{},true,true,{},{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{},{},{},{},{},{},{},{},{},{},{}",
            args[2],n,iteration,dx,dz,gates,degree,pi_count,prep_ms,synthesis_ms,build_ms,prove_ms,
            compress_ms,verify_ms,elapsed(wall),proof_bytes,rss_synthesis,rss_build,rss_prove,
            current_rss_kb(),peak_rss_kb(),cm,cb,product.to_canonical_u64(),public_digest,vk)?;
        csv.flush()?;
        println!("{} n={} repeat={} degree={} gates={} prove_s={:.3} peak_gib={:.3} verified=true",
            args[2],n,iteration,degree,gates,prove_ms/1000.0,peak_rss_kb() as f64/1048576.0);
    }
    Ok(())
}
