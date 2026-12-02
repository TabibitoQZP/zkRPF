//! End-to-end raw integer RPF audit. Each phase is a separate CLI invocation.
use anyhow::{ensure, Context};
use plonky2::plonk::{
    circuit_data::{CircuitData, VerifierCircuitData},
    proof::CompressedProofWithPublicInputs,
};
use plonky2::util::serialization::DefaultGateSerializer;
use rayon::prelude::*;
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs,
    io::Read,
    path::{Path, PathBuf},
};
use zkrpf_plonky2::{
    prelude::*,
    proof1::{
        gadgets::proof1_vector_gadget,
        proof::{chunk_commitment, RawChunkStatement},
    },
    proof2::{gadgets::proof2_hash_raw_gadget, verify::RawBucketStatement},
    proof3::gadgets::proof3_hash_raw_gadget,
    proof4::{
        gadgets::proof4_merge_gadget,
        proof::{auxiliary_commitment, support_witness, MergeStatement},
    },
};

const SNAP: u64 = 20261129;
#[derive(Serialize, Deserialize, Debug, PartialEq)]
struct Spec {
    n: usize,
    d: usize,
    l: usize,
    h: usize,
    s: usize,
    b: usize,
    w: usize,
    queries: Vec<Vec<u64>>,
}
impl Spec {
    fn leaves(&self) -> usize {
        1 << self.h
    }
    fn chunks(&self) -> usize {
        self.n.div_ceil(self.w)
    }
    fn pad(&self) -> u64 {
        self.d as u64 * 255 * 255 + 1
    }
    fn rows(&self, i: usize) -> usize {
        (self.n - i * self.w).min(self.w)
    }
    fn meta(&self) -> Vec<u64> {
        vec![
            SNAP,
            self.n as _,
            self.d as _,
            self.l as _,
            self.h as _,
            self.s as _,
            self.b as _,
            self.w as _,
        ]
    }
}
#[derive(Serialize, Deserialize)]
struct Public {
    chunks: Vec<u64>,
    directions: Vec<Vec<u64>>,
    roots: Vec<[u64; 2]>,
    index: u64,
}
#[derive(Serialize, Deserialize)]
struct Opening {
    salts: Vec<Vec<u64>>,
    merkle: Vec<[Vec<u64>; 2]>,
}
struct Tree {
    nodes: Vec<Vec<i64>>,
    slots: Vec<u32>,
}
struct Private {
    base: Vec<u8>,
    trees: Vec<Tree>,
    selected: Vec<Vec<usize>>,
}
fn json<T: DeserializeOwned>(p: &Path) -> Result<T> {
    Ok(serde_json::from_slice(
        &fs::read(p).with_context(|| p.display().to_string())?,
    )?)
}
fn atomic(p: &Path, bytes: &[u8]) -> Result<()> {
    let tmp = p.with_extension("part");
    fs::write(&tmp, bytes)?;
    fs::rename(tmp, p)?;
    Ok(())
}
fn save<T: Serialize>(p: &Path, value: &T) -> Result<()> {
    atomic(p, &serde_json::to_vec(value)?)
}
fn f(x: u64) -> F {
    F::from_canonical_u64(x)
}
fn signed(x: i64) -> u64 {
    signed_to_field(x).to_canonical_u64()
}
fn hash(xs: &[u64]) -> u64 {
    let fields = xs.iter().copied().map(f).collect::<Vec<_>>();
    PoseidonHash::hash_no_pad(&fields).elements[0].to_canonical_u64()
}
fn salt() -> Result<Vec<u64>> {
    let mut bytes = [0u8; 32];
    fs::File::open("/dev/urandom")?.read_exact(&mut bytes)?;
    Ok(bytes
        .chunks_exact(8)
        .map(|b| {
            F::from_noncanonical_u64(u64::from_le_bytes(b.try_into().unwrap())).to_canonical_u64()
        })
        .collect())
}
fn load(p: &Path, s: &Spec) -> Result<Private> {
    let base = fs::read(p.join("vectors.u8"))?;
    ensure!(base.len() == s.n * s.d);
    let mut trees = vec![];
    for i in 0..s.l {
        let nb = fs::read(p.join(format!("nodes-{i}.bin")))?;
        ensure!(nb.len() == (s.leaves() - 1) * (s.d + 2) * 8);
        let nodes = nb
            .chunks_exact((s.d + 2) * 8)
            .map(|r| {
                r.chunks_exact(8)
                    .map(|v| i64::from_le_bytes(v.try_into().unwrap()))
                    .collect()
            })
            .collect();
        let sb = fs::read(p.join(format!("buckets-{i}.bin")))?;
        ensure!(sb.len() == s.leaves() * s.s * 4);
        let slots = sb
            .chunks_exact(4)
            .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
            .collect();
        trees.push(Tree { nodes, slots });
    }
    Ok(Private {
        base,
        trees,
        selected: json(&p.join("selected.json"))?,
    })
}
fn route(s: &Spec, leaf: usize) -> (Vec<u64>, Vec<usize>) {
    let bits: Vec<_> = (0..s.h).rev().map(|i| ((leaf >> i) & 1) as u64).collect();
    let mut node = 0;
    let nodes = bits
        .iter()
        .map(|b| {
            let parent = node;
            node = 2 * node + 1 + *b as usize;
            parent
        })
        .collect();
    (bits, nodes)
}
fn fold_trees(s: &Spec, params: &[u64], leaves: &[u64]) -> [Vec<u64>; 2] {
    let n = s.leaves();
    let mut buckets = vec![0; 2 * n - 1];
    let mut routes = buckets.clone();
    for i in 0..n {
        buckets[n - 1 + i] = leaves[i];
        routes[n - 1 + i] = hash(&route(s, i).0);
    }
    for i in (0..n - 1).rev() {
        let a = 2 * i + 1;
        buckets[i] = hash(&buckets[a..a + 2]);
        routes[i] = hash(&[params[i], routes[a], routes[a + 1]]);
    }
    [buckets, routes]
}
fn index_digest(s: &Spec, roots: &[[u64; 2]]) -> u64 {
    let mut v = vec![0x495844];
    v.extend(s.meta());
    v.extend(roots.iter().flatten().copied());
    hash(&v)
}
fn challenges(s: &Spec, p: &Public) -> Result<(u64, Vec<u64>)> {
    ensure!(
        p.index == index_digest(s, &p.roots)
            && p.chunks.len() == s.chunks()
            && p.roots.len() == s.l
            && p.directions.len() == s.l
    );
    ensure!(p.directions.iter().all(|tree| tree.len() == s.leaves() - 1));
    let mut transcript = vec![0x465343];
    transcript.extend(s.meta());
    transcript.extend(&p.chunks);
    for tree in &p.directions {
        transcript.push(hash(tree));
    }
    transcript.push(p.index);
    let seed = hash(&transcript);
    Ok((
        hash(&[0x414c, seed]),
        (0..s.d).map(|i| hash(&[0x4245, seed, i as u64])).collect(),
    ))
}
fn query_context(index: u64, q: &[u64]) -> u64 {
    let mut v = vec![0x515259, index, q.len() as u64];
    v.extend(q);
    hash(&v)
}
fn prep(root: &Path, s: &Spec) -> Result<()> {
    let private = root.join("private");
    let public = root.join("public");
    let input = load(&private, s)?;
    let salts: Vec<_> = (0..s.chunks()).map(|_| salt()).collect::<Result<_>>()?;
    let chunks = (0..s.chunks())
        .into_par_iter()
        .map(|i| {
            let a = i * s.w;
            let b = a + s.rows(i);
            let x = input.base[a * s.d..b * s.d]
                .chunks_exact(s.d)
                .map(|v| v.iter().map(|k| *k as i64).collect())
                .collect::<Vec<_>>();
            let ids = ((a as u64 + 1)..=b as u64).collect::<Vec<_>>();
            chunk_commitment(&x, &ids, SNAP, i as u64, &salts[i])
        })
        .collect::<Result<Vec<_>>>()?;
    let mut row_hash = vec![0; s.n + 1];
    row_hash[0] = hash(&[0, 0, hash(&vec![0; s.d])]);
    row_hash[1..]
        .par_iter_mut()
        .enumerate()
        .for_each(|(i, out)| {
            let x = input.base[i * s.d..(i + 1) * s.d]
                .iter()
                .map(|v| *v as u64)
                .collect::<Vec<_>>();
            *out = hash(&[1, i as u64 + 1, hash(&x)]);
        });
    let mut merkle = vec![];
    let mut roots = vec![];
    let mut directions = vec![];
    for tree in &input.trees {
        let dir = tree
            .nodes
            .iter()
            .map(|node| hash(&node[..s.d].iter().copied().map(signed).collect::<Vec<_>>()))
            .collect::<Vec<_>>();
        let params = tree
            .nodes
            .iter()
            .zip(&dir)
            .map(|(node, a)| hash(&[*a, signed(node[s.d]), node[s.d + 1] as u64]))
            .collect::<Vec<_>>();
        let leaves = tree
            .slots
            .par_chunks_exact(s.s)
            .map(|ids| {
                hash(
                    &ids.iter()
                        .map(|id| row_hash[*id as usize])
                        .collect::<Vec<_>>(),
                )
            })
            .collect::<Vec<_>>();
        let hashes = fold_trees(s, &params, &leaves);
        roots.push([hashes[0][0], hashes[1][0]]);
        directions.push(dir);
        merkle.push(hashes);
    }
    let index = index_digest(s, &roots);
    save(&private.join("opening.json"), &Opening { salts, merkle })?;
    save(
        &public.join("setup.json"),
        &Public {
            chunks,
            directions,
            roots,
            index,
        },
    )?;
    println!(
        "PRECOMMITTED snapshot={SNAP} index={index} chunks={} trees={}",
        s.chunks(),
        s.l
    );
    Ok(())
}

struct Inputs {
    b: CircuitBuilder<F, D>,
    order: Vec<Target>,
}
impl Inputs {
    fn vec(&mut self, n: usize) -> Vec<Target> {
        let t = self.b.add_virtual_targets(n);
        self.order.extend(&t);
        t
    }
    fn scalar(&mut self) -> Target {
        self.vec(1)[0]
    }
    fn matrix(&mut self, r: usize, c: usize) -> Vec<Vec<Target>> {
        (0..r).map(|_| self.vec(c)).collect()
    }
    fn cube(&mut self, k: usize, r: usize, c: usize) -> Vec<Vec<Vec<Target>>> {
        (0..k).map(|_| self.matrix(r, c)).collect()
    }
}
struct Circuit {
    data: CircuitData<F, C, D>,
    inputs: Vec<Target>,
}
fn compile(s: &Spec, rel: u8, rows: usize) -> Circuit {
    let mut a = Inputs {
        b: make_builder(),
        order: vec![],
    };
    match rel {
        1 => {
            let x = a.matrix(rows, s.d);
            let ids = a.vec(rows);
            let alpha = a.scalar();
            let beta = a.vec(s.d);
            let snap = a.scalar();
            let chunk = a.scalar();
            let salt = a.vec(4);
            let c = a.scalar();
            proof1_vector_gadget(&mut a.b, &x, &ids, alpha, &beta, snap, chunk, &salt, c);
        }
        2 | 3 => {
            let b = if rel == 2 { s.b } else { 1 };
            let query = if rel == 3 { a.vec(s.d) } else { vec![] };
            let valid = a.matrix(b, s.s);
            let ids = a.matrix(b, s.s);
            let x = a.cube(b, s.s, s.d);
            let dirs = a.cube(b, s.h, s.d);
            let theta = a.matrix(b, s.h);
            let cut = a.matrix(b, s.h);
            let bits = a.matrix(b, s.h);
            if rel == 2 {
                let dummy = a.scalar();
                let alpha = a.scalar();
                let beta = a.vec(s.d);
                proof2_hash_raw_gadget(
                    &mut a.b, &valid, &ids, &x, &dirs, &theta, &cut, &bits, dummy, alpha, &beta,
                );
            } else {
                let rs = a.matrix(b, s.h);
                let bs = a.matrix(b, s.h);
                let pad = a.scalar();
                proof3_hash_raw_gadget(
                    &mut a.b, &query, &valid, &ids, &x, &dirs, &theta, &cut, &bits, &rs, &bs, pad,
                );
            }
        }
        4 => {
            let m = s.s * s.l;
            let table = a.vec(s.l);
            let items = a.matrix(s.l, s.s);
            let ids = a.vec(m);
            let ds = a.vec(m);
            let ctx = a.scalar();
            let dummy = a.scalar();
            let pad = a.scalar();
            let commit = a.scalar();
            let salt = a.vec(4);
            let rho = a.scalar();
            let aux = a.matrix(4, m);
            proof4_merge_gadget(
                &mut a.b, &table, &items, &ids, &ds, ctx, dummy, pad, commit, &salt, rho, &aux[0],
                &aux[1], &aux[2], &aux[3],
            );
        }
        _ => unreachable!(),
    }
    let data = a.b.build::<C>();
    assert!(data.common.config.zero_knowledge);
    Circuit {
        data,
        inputs: a.order,
    }
}
type Key = VerifierCircuitData<F, C, D>;
fn keyname(rel: u8, n: usize) -> String {
    format!("p{rel}-{n}.vk")
}
fn read_key(root: &Path, rel: u8, n: usize) -> Result<Key> {
    let bytes = fs::read(root.join("keys").join(keyname(rel, n)))?;
    Key::from_bytes(bytes, &DefaultGateSerializer).map_err(|e| anyhow::anyhow!("{e:?}"))
}
fn write_keys(root: &Path, s: &Spec) -> Result<()> {
    let mut shapes = vec![
        (1, s.w),
        (1, s.rows(s.chunks() - 1)),
        (2, 0),
        (3, 0),
        (4, 0),
    ];
    shapes.dedup();
    for (rel, n) in shapes {
        let c = compile(s, rel, n);
        let vk = c.data.verifier_data();
        let bytes = vk
            .to_bytes(&DefaultGateSerializer)
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        atomic(&root.join("keys").join(keyname(rel, n)), &bytes)?;
    }
    Ok(())
}
fn verify_file(key: &Key, path: &Path) -> Result<Vec<F>> {
    let proof =
        CompressedProofWithPublicInputs::<F, C, D>::from_bytes(fs::read(path)?, &key.common)?;
    let pi = proof.public_inputs.clone();
    key.verify_compressed(proof)?;
    Ok(pi)
}
fn emit(root: &Path, name: &str, c: &Circuit, values: Vec<u64>) -> Result<Vec<F>> {
    let path = root.join("certificate").join(format!("{name}.proof"));
    if path.exists() {
        return verify_file(&c.data.verifier_data(), &path);
    }
    ensure!(
        c.inputs.len() == values.len(),
        "wrong witness length for {name}"
    );
    let start = Instant::now();
    let mut pw = PartialWitness::new();
    for (&t, v) in c.inputs.iter().zip(values) {
        pw.set_target(t, f(v))?;
    }
    let proving = Instant::now();
    let proof = c.data.prove(pw)?;
    let seconds = proving.elapsed().as_secs_f64();
    let pi = proof.public_inputs.clone();
    let compressed = c.data.compress(proof)?;
    let bytes = compressed.to_bytes();
    c.data.verify_compressed(compressed)?;
    save(
        &root.join("metrics").join(format!("{name}.json")),
        &serde_json::json!({"prove_s":seconds,"task_s":start.elapsed().as_secs_f64(),"proof_bytes":bytes.len()}),
    )?;
    atomic(&path, &bytes)?;
    println!("PROVED {name} {:.3}s {} bytes", seconds, bytes.len());
    Ok(pi)
}

fn chunk_witness(
    s: &Spec,
    p: &Public,
    input: &Private,
    open: &Opening,
    i: usize,
    alpha: u64,
    beta: &[u64],
) -> Vec<u64> {
    let first = i * s.w;
    let end = first + s.rows(i);
    let mut v = input.base[first * s.d..end * s.d]
        .iter()
        .map(|k| *k as u64)
        .collect::<Vec<_>>();
    v.extend((first as u64 + 1)..=end as u64);
    v.push(alpha);
    v.extend(beta);
    v.extend([SNAP, i as u64]);
    v.extend(&open.salts[i]);
    v.push(p.chunks[i]);
    v
}
fn chunk_statement(s: &Spec, p: &Public, i: usize, alpha: u64, beta: &[u64]) -> RawChunkStatement {
    RawChunkStatement {
        snapshot_id: SNAP,
        chunk_id: i as u64,
        records: s.rows(i),
        dim: s.d,
        commitment: p.chunks[i],
        alpha,
        betas: beta.to_vec(),
    }
}
fn bucket_body(
    s: &Spec,
    input: &Private,
    tree: usize,
    first: usize,
    batch: usize,
    v: &mut Vec<u64>,
) {
    let t = &input.trees[tree];
    let ids = &t.slots[first * s.s..(first + batch) * s.s];
    v.extend(ids.iter().map(|id| u64::from(*id != 0)));
    v.extend(ids.iter().map(|id| *id as u64));
    for &id in ids {
        if id == 0 {
            v.resize(v.len() + s.d, 0);
        } else {
            let j = (id as usize - 1) * s.d;
            v.extend(input.base[j..j + s.d].iter().map(|x| *x as u64));
        }
    }
    let paths = (first..first + batch)
        .map(|leaf| route(s, leaf))
        .collect::<Vec<_>>();
    for (_, nodes) in &paths {
        for &node in nodes {
            v.extend(t.nodes[node][..s.d].iter().copied().map(signed));
        }
    }
    for col in [s.d, s.d + 1] {
        for (_, nodes) in &paths {
            v.extend(nodes.iter().map(|node| signed(t.nodes[*node][col])));
        }
    }
    for (bits, _) in &paths {
        v.extend(bits);
    }
}
fn statement2(
    s: &Spec,
    p: &Public,
    t: usize,
    first: usize,
    alpha: u64,
    beta: &[u64],
) -> RawBucketStatement {
    let paths = (first..first + s.b)
        .map(|i| route(s, i))
        .collect::<Vec<_>>();
    RawBucketStatement {
        records: s.n as u64,
        routes: paths.iter().map(|p| p.0.clone()).collect(),
        projections: paths
            .iter()
            .map(|(_, nodes)| nodes.iter().map(|n| p.directions[t][*n]).collect())
            .collect(),
        dummy_payload: 0,
        alpha,
        betas: beta.to_vec(),
    }
}
fn check_p3(s: &Spec, p: &Public, qi: usize, t: usize, pi: &[F]) -> Result<u64> {
    let mut want = s.queries[qi].clone();
    want.push(s.pad());
    want.extend(p.roots[t]);
    ensure!(
        pi.len() == want.len() + 1
            && pi[..want.len()]
                .iter()
                .map(|x| x.to_canonical_u64())
                .eq(want.iter().copied()),
        "query / index mismatch"
    );
    Ok(pi[want.len()].to_canonical_u64())
}
fn query_items(s: &Spec, input: &Private, qi: usize) -> (Vec<Vec<u64>>, Vec<u64>, Vec<u64>) {
    let q = &s.queries[qi];
    let mut unique = BTreeMap::new();
    let mut items = vec![];
    for (t, tree) in input.trees.iter().enumerate() {
        let leaf = input.selected[t][qi];
        let mut table = vec![];
        for &id in &tree.slots[leaf * s.s..(leaf + 1) * s.s] {
            let dist = if id == 0 {
                s.pad()
            } else {
                let j = (id as usize - 1) * s.d;
                let ds = input.base[j..j + s.d]
                    .iter()
                    .zip(q)
                    .map(|(x, y)| (*x as u64).abs_diff(*y).pow(2))
                    .sum();
                unique.insert(id as u64, ds);
                ds
            };
            table.push(hash(&[id as u64, dist]));
        }
        items.push(table);
    }
    let mut sorted = unique
        .into_iter()
        .map(|(id, ds)| (ds, id))
        .collect::<Vec<_>>();
    sorted.sort_unstable();
    sorted.resize(s.l * s.s, (s.pad(), 0));
    let (ds, ids) = sorted.into_iter().unzip();
    (items, ids, ds)
}
fn p4_witness(st: &MergeStatement, items: &[Vec<u64>], ds: &[u64]) -> Result<Vec<u64>> {
    let ins = items.iter().flatten().copied().collect::<Vec<_>>();
    let outs = st
        .output_payloads
        .iter()
        .zip(ds)
        .map(|(a, b)| hash(&[*a, *b]))
        .collect::<Vec<_>>();
    let dummy = hash(&[0, st.pad_distance]);
    let (cg, oa) = support_witness(&ins, &outs, dummy)?;
    let (og, ca) = support_witness(&outs, &ins, dummy)?;
    let aux = [cg, oa, og, ca];
    let salt = salt()?;
    let commit = auxiliary_commitment(ds, &aux, &salt);
    let mut v = st.table_result_hashes.clone();
    v.extend(ins);
    v.extend(&st.output_payloads);
    v.extend(ds);
    v.extend([st.context, 0, st.pad_distance, commit]);
    v.extend(salt);
    v.push(st.challenge(commit));
    v.extend(aux.into_iter().flatten());
    Ok(v)
}
fn prove_phase(root: &Path, s: &Spec, p: &Public, rel: u8) -> Result<()> {
    let (alpha, beta) = challenges(s, p)?;
    let privdir = root.join("private");
    let input = load(&privdir, s)?;
    let op: Opening = json(&privdir.join("opening.json"))?;
    match rel {
        1 => {
            let mut widths = vec![s.w, s.rows(s.chunks() - 1)];
            widths.dedup();
            for n in widths {
                let c = compile(s, 1, n);
                for i in (0..s.chunks()).filter(|i| s.rows(*i) == n) {
                    let vals = chunk_witness(s, p, &input, &op, i, alpha, &beta);
                    let pi = emit(root, &format!("p1-{i:04}"), &c, vals)?;
                    chunk_statement(s, p, i, alpha, &beta).check_public_inputs(&pi)?;
                }
            }
        }
        2 => {
            let c = compile(s, 2, 0);
            for t in 0..s.l {
                for leaf in (0..s.leaves()).step_by(s.b) {
                    let mut v = vec![];
                    bucket_body(s, &input, t, leaf, s.b, &mut v);
                    v.extend([0, alpha]);
                    v.extend(&beta);
                    let pi = emit(root, &format!("p2-{t:02}-{leaf:04}"), &c, v)?;
                    let outputs =
                        statement2(s, p, t, leaf, alpha, &beta).check_public_inputs(&pi)?;
                    for (j, out) in outputs.iter().enumerate() {
                        ensure!(
                            out.bucket_hash == op.merkle[t][0][s.leaves() - 1 + leaf + j],
                            "bucket opening mismatch"
                        );
                    }
                }
            }
        }
        3 => {
            let c = compile(s, 3, 0);
            for (qi, q) in s.queries.iter().enumerate() {
                for t in 0..s.l {
                    let leaf = input.selected[t][qi];
                    let (bits, nodes) = route(s, leaf);
                    let mut v = q.clone();
                    bucket_body(s, &input, t, leaf, 1, &mut v);
                    for k in [1, 0] {
                        v.extend(
                            nodes
                                .iter()
                                .zip(&bits)
                                .map(|(n, bit)| op.merkle[t][k][2 * n + 2 - *bit as usize]),
                        );
                    }
                    v.push(s.pad());
                    let pi = emit(root, &format!("p3-{qi:02}-{t:02}"), &c, v)?;
                    check_p3(s, p, qi, t, &pi)?;
                }
            }
        }
        4 => {
            let c = compile(s, 4, 0);
            let k3 = read_key(root, 3, 0)?;
            for (qi, q) in s.queries.iter().enumerate() {
                let (items, ids, ds) = query_items(s, &input, qi);
                let mut hashes = vec![];
                for t in 0..s.l {
                    let pi = verify_file(&k3, &proof_path(root, &format!("p3-{qi:02}-{t:02}")))?;
                    let digest = check_p3(s, p, qi, t, &pi)?;
                    ensure!(digest == hash(&items[t]));
                    hashes.push(digest);
                }
                let st = MergeStatement {
                    table_result_hashes: hashes,
                    output_payloads: ids,
                    context: query_context(p.index, q),
                    dummy_payload: 0,
                    pad_distance: s.pad(),
                };
                let pi = emit(
                    root,
                    &format!("p4-{qi:02}"),
                    &c,
                    p4_witness(&st, &items, &ds)?,
                )?;
                st.check_public_inputs(&pi)?;
            }
        }
        _ => unreachable!(),
    }
    Ok(())
}
fn proof_path(root: &Path, name: &str) -> PathBuf {
    root.join("certificate").join(format!("{name}.proof"))
}
fn verify(root: &Path, s: &Spec, p: &Public) -> Result<()> {
    let (alpha, beta) = challenges(s, p)?;
    let mut keys = BTreeMap::new();
    for (r, n) in [
        (1, s.w),
        (1, s.rows(s.chunks() - 1)),
        (2, 0),
        (3, 0),
        (4, 0),
    ] {
        keys.insert((r, n), read_key(root, r, n)?);
    }
    let start = Instant::now();
    let mut total = F::ONE;
    for i in 0..s.chunks() {
        let pi = verify_file(
            &keys[&(1, s.rows(i))],
            &proof_path(root, &format!("p1-{i:04}")),
        )?;
        total *= chunk_statement(s, p, i, alpha, &beta).check_public_inputs(&pi)?;
    }
    for t in 0..s.l {
        let mut leaves = vec![0; s.leaves()];
        let mut params = vec![None; s.leaves() - 1];
        let mut product = F::ONE;
        for leaf in (0..s.leaves()).step_by(s.b) {
            let pi = verify_file(
                &keys[&(2, 0)],
                &proof_path(root, &format!("p2-{t:02}-{leaf:04}")),
            )?;
            let outputs = statement2(s, p, t, leaf, alpha, &beta).check_public_inputs(&pi)?;
            for (j, out) in outputs.into_iter().enumerate() {
                product *= out.product;
                leaves[leaf + j] = out.bucket_hash;
                for (node, param) in route(s, leaf + j).1.into_iter().zip(out.parameters) {
                    if let Some(old) = params[node] {
                        ensure!(old == param, "inconsistent split node");
                    }
                    params[node] = Some(param);
                }
            }
        }
        ensure!(product == total, "multiplicity mismatch on tree {t}");
        let bound = fold_trees(
            s,
            &params
                .into_iter()
                .collect::<Option<Vec<_>>>()
                .context("missing internal node")?,
            &leaves,
        );
        ensure!(
            [bound[0][0], bound[1][0]] == p.roots[t],
            "construction roots mismatch"
        );
    }
    let build_verify = start.elapsed().as_secs_f64();
    let mut query_seconds = vec![];
    let mut answers = vec![];
    for (qi, q) in s.queries.iter().enumerate() {
        let begin = Instant::now();
        let mut hashes = vec![];
        for t in 0..s.l {
            let pi = verify_file(
                &keys[&(3, 0)],
                &proof_path(root, &format!("p3-{qi:02}-{t:02}")),
            )?;
            hashes.push(check_p3(s, p, qi, t, &pi)?);
        }
        let pi = verify_file(&keys[&(4, 0)], &proof_path(root, &format!("p4-{qi:02}")))?;
        ensure!(pi.len() == s.l + s.l * s.s + 5);
        let ids = pi[s.l..s.l + s.l * s.s]
            .iter()
            .map(|x| x.to_canonical_u64())
            .collect::<Vec<_>>();
        let st = MergeStatement {
            table_result_hashes: hashes,
            output_payloads: ids,
            context: query_context(p.index, q),
            dummy_payload: 0,
            pad_distance: s.pad(),
        };
        st.check_public_inputs(&pi)?;
        answers.push(
            st.output_payloads
                .into_iter()
                .take_while(|id| *id != 0)
                .take(100)
                .collect::<Vec<_>>(),
        );
        query_seconds.push(begin.elapsed().as_secs_f64());
    }
    save(
        &root.join("accepted.json"),
        &serde_json::json!({"index":p.index,"construction_verify_s":build_verify,"query_verify_s":query_seconds,"answers":answers}),
    )?;
    println!(
        "ACCEPTED {} raw records, {} trees, {} queries",
        s.n,
        s.l,
        s.queries.len()
    );
    Ok(())
}
fn main() -> Result<()> {
    let args = std::env::args().collect::<Vec<_>>();
    ensure!(args.len() == 3, "sift_e2e RUN_DIR PHASE");
    let root = Path::new(&args[1]);
    let s: Spec = json(&root.join("public/spec.json"))?;
    ensure!(
        s.leaves() % s.b == 0
            && s.n >= s.w
            && s.queries
                .iter()
                .all(|q| q.len() == s.d && q.iter().all(|x| *x <= 255))
    );
    let start = Instant::now();
    match args[2].as_str() {
        "prep" => prep(root, &s)?,
        "keys" => write_keys(root, &s)?,
        phase => {
            let p: Public = json(&root.join("public/setup.json"))?;
            if phase == "verify" {
                verify(root, &s, &p)?;
            } else {
                prove_phase(root, &s, &p, phase.parse()?)?;
            }
        }
    }
    println!("FINISHED {} {:.3}s", args[2], start.elapsed().as_secs_f64());
    Ok(())
}
