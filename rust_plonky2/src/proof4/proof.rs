use super::gadgets::proof4_merge_gadget;
use crate::prelude::*;
use crate::utils::input::{add_u64_matrix, add_u64_target, add_u64_vec};
use crate::utils::metrics::{current_rss_kb, peak_rss_kb, time, time_value, ProofMetrics};
use anyhow::{ensure, Context};
use plonky2::field::types::Field64;
use std::collections::{BTreeMap, HashSet};
use std::io::Read;

pub const AUX_DOMAIN: u64 = 0x564953544134;
const CHALLENGE_DOMAIN: u64 = 0x564953544334;

/// Public statement; candidate digests must be accepted P3 outputs.
#[derive(Clone)]
pub struct MergeStatement {
    pub table_result_hashes: Vec<u64>, // (L,)
    pub output_payloads: Vec<u64>,     // (M=L*S,), unique real prefix, dummy suffix
    pub context: u64,                  // accepted snapshot/query digest
    pub dummy_payload: u64,
    pub pad_distance: u64,
}

impl MergeStatement {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.table_result_hashes.is_empty(),
            "empty candidate tables"
        );
        ensure!(!self.output_payloads.is_empty(), "empty output slots");
        ensure!(
            self.output_payloads.len() % self.table_result_hashes.len() == 0,
            "invalid output shape"
        );
        ensure!(
            self.pad_distance > 0 && self.pad_distance < (1 << 31),
            "pad distance outside prototype range"
        );
        ensure!(
            self.context < F::ORDER && self.dummy_payload < F::ORDER,
            "noncanonical public field"
        );
        ensure!(
            self.table_result_hashes.iter().all(|x| *x < F::ORDER),
            "noncanonical digest"
        );
        let mut seen = HashSet::new();
        let mut dummy_suffix = false;
        for &id in &self.output_payloads {
            ensure!(id < (1 << 31), "payload outside prototype ID range");
            if id == self.dummy_payload {
                dummy_suffix = true;
            } else {
                ensure!(!dummy_suffix, "real payload after dummy suffix");
                ensure!(seen.insert(id), "duplicate real output payload");
            }
        }
        Ok(())
    }

    pub fn challenge(&self, commitment: u64) -> u64 {
        let mut transcript = vec![
            CHALLENGE_DOMAIN,
            self.table_result_hashes.len() as u64,
            self.output_payloads.len() as u64,
            self.context,
            self.dummy_payload,
            self.pad_distance,
        ];
        transcript.extend_from_slice(&self.table_result_hashes);
        transcript.extend_from_slice(&self.output_payloads);
        transcript.push(commitment);
        native_hash_scalar(&transcript)
    }

    /// Check actual proof public inputs, including the commitment-derived challenge.
    pub fn check_public_inputs(&self, inputs: &[F]) -> Result<()> {
        self.validate()?;
        let n = self.table_result_hashes.len() + self.output_payloads.len();
        ensure!(inputs.len() == n + 5, "unexpected P4 public-input layout");
        let values: Vec<u64> = inputs.iter().map(|x| x.to_canonical_u64()).collect();
        let l = self.table_result_hashes.len();
        ensure!(
            values[..l] == self.table_result_hashes,
            "candidate digest mismatch"
        );
        ensure!(
            values[l..n] == self.output_payloads,
            "output payload mismatch"
        );
        ensure!(
            values[n..n + 3] == [self.context, self.dummy_payload, self.pad_distance],
            "query context mismatch"
        );
        ensure!(
            values[n + 4] == self.challenge(values[n + 3]),
            "incorrect Fiat-Shamir challenge"
        );
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
pub fn proof4_merge_proof(
    table_result_hashes: Vec<u64>, // (L,), accepted P3 digests
    item_hashes: Vec<Vec<u64>>,    // (L,S,), private opening
    output_payloads: Vec<u64>,     // (M,), public result
    output_distances: Vec<u64>,    // (M,), private distances
    context: u64,                  // public query/snapshot digest, NOT a caller-chosen rho
    dummy_payload: u64,
    pad_distance: u64,
) -> Result<ProofMetrics> {
    let preparation_start = Instant::now();
    let statement = MergeStatement {
        table_result_hashes,
        output_payloads,
        context,
        dummy_payload,
        pad_distance,
    };
    statement.validate()?;
    let tables = statement.table_result_hashes.len();
    let records = statement.output_payloads.len();
    let slots = records / tables;
    ensure!(
        item_hashes.len() == tables && item_hashes.iter().all(|row| row.len() == slots),
        "candidate shape mismatch"
    );
    ensure!(output_distances.len() == records, "distance shape mismatch");
    ensure!(
        item_hashes
            .iter()
            .flatten()
            .chain(output_distances.iter())
            .all(|x| *x < F::ORDER),
        "noncanonical witness"
    );
    let candidate_keys: Vec<u64> = item_hashes.iter().flatten().copied().collect();
    let output_keys: Vec<u64> = statement
        .output_payloads
        .iter()
        .zip(&output_distances)
        .map(|(&p, &d)| native_hash_scalar(&[p, d]))
        .collect();
    let dummy_key = native_hash_scalar(&[dummy_payload, pad_distance]);
    let (cg, oa) = support_witness(&candidate_keys, &output_keys, dummy_key)?;
    let (og, ca) = support_witness(&output_keys, &candidate_keys, dummy_key)?;
    let auxiliary = [cg, oa, og, ca];
    let mut bytes = [0u8; 32];
    std::fs::File::open("/dev/urandom")?.read_exact(&mut bytes)?;
    let salt: Vec<u64> = bytes
        .chunks_exact(8)
        .map(|b| {
            F::from_noncanonical_u64(u64::from_le_bytes(b.try_into().unwrap())).to_canonical_u64()
        })
        .collect();
    let commitment = auxiliary_commitment(&output_distances, &auxiliary, &salt);
    let rho = statement.challenge(commitment);
    let preparation_ms = preparation_start.elapsed().as_secs_f64() * 1000.0;
    let ((builder, witness), synthesis_ms) = time(|| {
        build_merge(
            &statement,
            &item_hashes,
            &output_distances,
            &auxiliary,
            &salt,
            commitment,
            rho,
        )
    })?;
    let logical_gates = builder.num_gates();
    let (circuit, build_ms) = time_value(|| builder.build::<C>());
    let public_inputs = circuit.common.num_public_inputs;
    let degree_bits = circuit.common.degree_bits();
    let (proof_value, prove_ms) = time(|| circuit.prove(witness))?;
    let actual_inputs = proof_value.public_inputs.clone();
    let ((compressed, proof_bytes), compress_ms) = time(|| {
        let compressed = circuit.compress(proof_value)?;
        let bytes = compressed.to_bytes().len();
        Ok::<_, anyhow::Error>((compressed, bytes))
    })?;
    let (_, verify_ms) = time(|| {
        statement.check_public_inputs(&actual_inputs)?;
        circuit.verify_compressed(compressed)
    })?;
    Ok(ProofMetrics {
        backend: "plonky2",
        proof: "proof4_merge",
        records,
        batch_size: Some(tables),
        slots: Some(slots),
        dim: 0,
        raw_dim: None,
        reduced_dim: None,
        depth: None,
        bind_reduced_vectors: None,
        synthesis_ms: synthesis_ms + preparation_ms,
        build_ms,
        prove_ms,
        compress_ms,
        verify_ms,
        proof_bytes,
        verified: true,
        public_inputs,
        logical_gates,
        degree_bits,
        rss_kb: current_rss_kb(),
        peak_rss_kb: peak_rss_kb(),
    })
}

fn build_merge(
    s: &MergeStatement,
    items: &[Vec<u64>],
    distances: &[u64],
    aux: &[Vec<u64>; 4],
    salt: &[u64],
    commitment: u64,
    rho: u64,
) -> Result<(CircuitBuilder<F, D>, PartialWitness<F>)> {
    let mut b = make_builder();
    let mut w = PartialWitness::new();
    let hashes = add_u64_vec(&mut b, &mut w, &s.table_result_hashes)?;
    let items = add_u64_matrix(&mut b, &mut w, items)?;
    let payloads = add_u64_vec(&mut b, &mut w, &s.output_payloads)?;
    let distances = add_u64_vec(&mut b, &mut w, distances)?;
    let context = add_u64_target(&mut b, &mut w, s.context)?;
    let dummy = add_u64_target(&mut b, &mut w, s.dummy_payload)?;
    let pad = add_u64_target(&mut b, &mut w, s.pad_distance)?;
    let commitment = add_u64_target(&mut b, &mut w, commitment)?;
    let salt = add_u64_vec(&mut b, &mut w, salt)?;
    let rho = add_u64_target(&mut b, &mut w, rho)?;
    let aux: Vec<Vec<Target>> = aux
        .iter()
        .map(|v| add_u64_vec(&mut b, &mut w, v))
        .collect::<Result<_>>()?;
    proof4_merge_gadget(
        &mut b, &hashes, &items, &payloads, &distances, context, dummy, pad, commitment, &salt,
        rho, &aux[0], &aux[1], &aux[2], &aux[3],
    );
    Ok((b, w))
}

pub fn auxiliary_commitment(distances: &[u64], aux: &[Vec<u64>; 4], salt: &[u64]) -> u64 {
    let mut values = vec![AUX_DOMAIN, distances.len() as u64];
    values.extend_from_slice(salt);
    values.extend_from_slice(distances);
    for a in aux {
        values.extend_from_slice(a);
    }
    native_hash_scalar(&values)
}

// Dummy blocks are exempt; all unused occurrences fill remaining aligned positions.
pub fn support_witness(left: &[u64], right: &[u64], dummy: u64) -> Result<(Vec<u64>, Vec<u64>)> {
    ensure!(
        left.len() == right.len(),
        "support arrays have different sizes"
    );
    let mut grouped = left.to_vec();
    grouped.sort_unstable();
    let mut counts = BTreeMap::<u64, usize>::new();
    for &key in right {
        *counts.entry(key).or_default() += 1;
    }
    let mut aligned = vec![None; left.len()];
    for i in 0..grouped.len() {
        if grouped[i] != dummy && (i == 0 || grouped[i] != grouped[i - 1]) {
            let count = counts
                .get_mut(&grouped[i])
                .context("candidate/output real support differs")?;
            ensure!(*count > 0, "insufficient support witness");
            *count -= 1;
            aligned[i] = Some(grouped[i]);
        }
    }
    let mut remaining = counts
        .into_iter()
        .flat_map(|(k, n)| std::iter::repeat(k).take(n));
    let aligned = aligned
        .into_iter()
        .map(|x| x.or_else(|| remaining.next()).unwrap())
        .collect();
    Ok((grouped, aligned))
}

pub(crate) fn native_hash_scalar(inputs: &[u64]) -> u64 {
    let fields: Vec<F> = inputs.iter().map(|v| F::from_canonical_u64(*v)).collect();
    PoseidonHash::hash_no_pad(&fields).elements[0].to_canonical_u64()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duplicate_candidates_without_input_dummy_are_deduplicated() -> Result<()> {
        let a = native_hash_scalar(&[7, 10]);
        let b = native_hash_scalar(&[11, 20]);
        let items = vec![vec![b, a], vec![a, b]];
        let hashes = items.iter().map(|x| native_hash_scalar(x)).collect();
        let m = proof4_merge_proof(
            hashes,
            items,
            vec![7, 11, 0, 0],
            vec![10, 20, 1000, 1000],
            17,
            0,
            1000,
        )?;
        assert!(m.verified);
        Ok(())
    }

    #[test]
    fn transcript_and_public_output_checks() -> Result<()> {
        let s = MergeStatement {
            table_result_hashes: vec![1],
            output_payloads: vec![7, 11, 0],
            context: 17,
            dummy_payload: 0,
            pad_distance: 1000,
        };
        let c = 42;
        let mut inputs: Vec<F> = vec![1, 7, 11, 0, 17, 0, 1000, c, s.challenge(c)]
            .into_iter()
            .map(F::from_canonical_u64)
            .collect();
        s.check_public_inputs(&inputs)?;
        inputs[8] += F::ONE;
        assert!(s.check_public_inputs(&inputs).is_err());
        let mut wrong = s.clone();
        wrong.output_payloads = vec![7, 7, 0];
        assert!(wrong.validate().is_err());
        wrong.output_payloads = vec![7, 0, 11];
        assert!(wrong.validate().is_err());
        wrong = s.clone();
        wrong.context += 1;
        assert_ne!(s.challenge(c), wrong.challenge(c));
        Ok(())
    }

    #[test]
    fn adaptive_product_forgery_is_rejected_by_transcript() -> Result<()> {
        // Old public-rho attack: disjoint supports satisfy BOTH product/support checks.
        // Even a valid SNARK for this weak relation must fail the new transcript check.
        let candidates: Vec<u64> = (1..=3).map(|i| native_hash_scalar(&[i, i])).collect();
        let outputs: Vec<u64> = (4..=6).map(|i| native_hash_scalar(&[i, i])).collect();
        let rho = F::from_canonical_u64(10);
        let product = |xs: &[u64]| {
            xs.iter()
                .fold(F::ONE, |a, x| a * (rho - F::from_canonical_u64(*x)))
        };
        let a = product(&candidates);
        let b = product(&outputs);
        assert!(a != F::ZERO && b != F::ZERO);
        let forge = |x: F, y: F| {
            (
                vec![rho - F::ONE, rho - F::ONE, rho - x],
                vec![rho - F::ONE, rho - y / x, rho - x],
            )
        };
        let (cg, oa) = forge(a, b);
        let (og, ca) = forge(b, a);
        let aux = [cg, oa, og, ca].map(|v| v.into_iter().map(|x| x.to_canonical_u64()).collect());
        let s = MergeStatement {
            table_result_hashes: vec![native_hash_scalar(&candidates)],
            output_payloads: vec![4, 5, 6],
            context: 17,
            dummy_payload: 0,
            pad_distance: 1000,
        };
        let salt = [11, 12, 13, 14];
        let distances = [4, 5, 6];
        let c = auxiliary_commitment(&distances, &aux, &salt);
        assert_ne!(s.challenge(c), 10);
        let (builder, witness) = build_merge(&s, &[candidates], &distances, &aux, &salt, c, 10)?;
        let data = builder.build::<C>();
        let proof = data.prove(witness)?;
        let inputs = proof.public_inputs.clone();
        data.verify(proof)?;
        assert!(s.check_public_inputs(&inputs).is_err());
        Ok(())
    }

    // Bypass the honest witness generator to test actual constraint rejection.
    fn accepts(
        s: &MergeStatement,
        items: &[Vec<u64>],
        distances: &[u64],
        aux: &[Vec<u64>; 4],
        salt: &[u64],
        c: u64,
        rho: u64,
    ) -> bool {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<()> {
            let (b, w) = build_merge(s, items, distances, aux, salt, c, rho)?;
            let data = b.build::<C>();
            let proof = data.prove(w)?;
            s.check_public_inputs(&proof.public_inputs)?;
            data.verify(proof)
        }))
        .map_or(false, |r| r.is_ok())
    }

    #[test]
    fn commitments_distances_and_openings_reject_tampering() {
        let a = native_hash_scalar(&[7, 10]);
        let dummy = native_hash_scalar(&[0, 1000]);
        let items = vec![vec![a, a]];
        let s = MergeStatement {
            table_result_hashes: vec![native_hash_scalar(&items[0])],
            output_payloads: vec![7, 0],
            context: 17,
            dummy_payload: 0,
            pad_distance: 1000,
        };
        let distances = vec![10, 1000];
        let salt = vec![11, 12, 13, 14];
        let (cg, oa) = support_witness(&[a, a], &[a, dummy], dummy).unwrap();
        let (og, ca) = support_witness(&[a, dummy], &[a, a], dummy).unwrap();
        let aux = [cg, oa, og, ca];
        let c = auxiliary_commitment(&distances, &aux, &salt);
        let rho = s.challenge(c);
        assert!(accepts(&s, &items, &distances, &aux, &salt, c, rho));
        let mut changed = aux.clone();
        changed[0][0] = (a + 1) % F::ORDER;
        assert!(!accepts(&s, &items, &distances, &changed, &salt, c, rho));
        assert!(!accepts(&s, &items, &[11, 1000], &aux, &salt, c, rho));
        let mut wrong = s.clone();
        wrong.table_result_hashes[0] += 1;
        assert!(!accepts(
            &wrong,
            &items,
            &distances,
            &aux,
            &salt,
            c,
            wrong.challenge(c)
        ));
        let bad_d = vec![10, 999];
        let bad_dummy = native_hash_scalar(&[0, 999]);
        let bad_items = vec![vec![a, bad_dummy]];
        let mut bad_s = s.clone();
        bad_s.table_result_hashes = vec![native_hash_scalar(&bad_items[0])];
        let (g, t) = support_witness(&[a, bad_dummy], &[a, bad_dummy], dummy).unwrap();
        let bad_aux = [g.clone(), t.clone(), g, t];
        let bad_c = auxiliary_commitment(&bad_d, &bad_aux, &salt);
        assert!(!accepts(
            &bad_s,
            &bad_items,
            &bad_d,
            &bad_aux,
            &salt,
            bad_c,
            bad_s.challenge(bad_c)
        ));
    }
}
