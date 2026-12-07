//! Tests of the zk shard against a dishonest prover, and the leakage test
//! under the real transcript (feature `zk-test-hooks`, which builds only with
//! `ZKM_ZK_TEST_HOOKS=1`).  Run on one thread (`--test-threads 1`): the hooks
//! are one process-wide setting.
//!
//! Every proof here is made by the production prover on the production ring
//! (or, for the leakage test, on a ring whose transcript is the production
//! one and also records its draws), with every proof of work at zero bits
//! (`Hooks::grinding_bits`) so a proof takes seconds; the verifier runs with
//! the same zero bits and the query counts are the ring's.  The dishonest
//! provers edit what a real attacker controls: the traces before the
//! commitment, the first LogUp layer, the extended GKR output, the mask
//! cells and the public values, and they then run the transcript honestly
//! over what they edited.

use std::collections::BTreeMap;
use std::panic::{catch_unwind, AssertUnwindSafe};

use p3_matrix::dense::RowMajorMatrix;
use rand::{Rng, SeedableRng};
use zkm_pcs::air::MachineAir;
use zkm_pcs::multilinear::PaddedMle;
use zkm_pcs::shard_level::shard_proof::JaggedShardProof;
use zkm_pcs::shrink::fixed::{start_replay, take_recording, replay_progress, ReplayChallenger};
use zkm_pcs::shrink::{ZkCompactShrinkRecording, ZkCompactShrinkReplay};
use zkm_pcs::whir::mle::Mle;
use zkm_pcs::zk_test_hooks::{self as hooks, Hooks, RandomRows};
use zkm_pcs::Traces;

use super::*;

type RecSC = ZkCompactShrinkRecording<Keccak256Suite>;
type RepSC = ZkCompactShrinkReplay<Keccak256Suite>;
type Shard = JaggedShardProof<F, EF>;

/// The hooks stay installed until this drops (also on a panic).
struct Installed;

impl Drop for Installed {
    fn drop(&mut self) {
        hooks::clear();
        zkm_pcs::zk_rng::set_seed(None);
    }
}

fn install(h: Hooks) -> Installed {
    hooks::set(h);
    Installed
}

/// The production prover with free proof of work.
fn fast() -> Hooks {
    Hooks { grinding_bits: Some(0), ..Default::default() }
}

const ALU: &str = "BaseAlu";

/// The program every test here proves: its ALU fills 32 rows.
fn program() -> Arc<RecursionProgram<F>> {
    hinted_program(127)
}

fn panic_text(e: Box<dyn std::any::Any + Send>) -> String {
    e.downcast_ref::<String>()
        .cloned()
        .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_else(|| "a panic".into())
}

#[derive(Debug)]
enum Outcome {
    Rejected(String),
    Accepted,
    ProverRefused(String),
}

/// Prove `[3, 9]` under `h` on the production ring, then verify (with free
/// proof of work).
fn attempt(h: Hooks) -> Outcome {
    let prover = prover();
    let program = program();
    let _g = install(h);
    let made = catch_unwind(AssertUnwindSafe(|| prove(&prover, &program, [3, 9])));
    match made {
        Err(e) => Outcome::ProverRefused(panic_text(e)),
        Ok((vk, proof)) => match verify(&prover, &vk, &proof) {
            Ok(()) => Outcome::Accepted,
            Err(e) => Outcome::Rejected(e),
        },
    }
}

/// Expect a rejection by the verifier; print which check refused.
fn expect_rejected(what: &str, outcome: Outcome) {
    match outcome {
        Outcome::Rejected(e) => {
            let short: String = e.chars().take(300).collect();
            eprintln!("REJECTED {what}: {short}");
        }
        Outcome::Accepted => panic!("FORGERY ACCEPTED: {what}"),
        Outcome::ProverRefused(e) => {
            panic!("the dishonest prover of '{what}' did not produce a proof: {e}")
        }
    }
}

/// Rewrite chip `name`'s committed cells (row-major) in place.
fn edit_cells(t: &mut Traces<F>, name: &str, edit: impl FnOnce(&mut Vec<F>, usize)) {
    let pm = t.named_traces.get_mut(name).unwrap_or_else(|| panic!("no trace {name}"));
    let width = pm.num_polynomials();
    let mut values = pm.inner().as_ref().unwrap().guts().as_slice().to_vec();
    edit(&mut values, width);
    assert_eq!(values.len() % width, 0);
    *pm = PaddedMle::padded_with_zeros(
        Arc::new(Mle::from_row_major(RowMajorMatrix::new(values, width))),
        pm.num_variables(),
    );
}

/// The real height of chip `name` in the program's record.
fn real_height(name: &str) -> usize {
    let prover = prover();
    let traces = prover.generate_traces(&record(&program(), [3, 9])).unwrap();
    traces[name].num_real_entries()
}

/// An extended-output hook that moves the output's total to what the
/// verifier's public-value balance expects by adding the difference to the
/// first virtual leaf's numerator: a prover that unbalanced the real leaves
/// and hides the difference in the virtual slice.
fn compensate_in_virtual_slice(pv: Vec<F>, has_pv_buses: bool) -> hooks::OutputTamper {
    Arc::new(move |n: &mut [EF], d: &mut [EF], alpha: EF, betas: &[EF]| {
        let target = if has_pv_buses {
            -zkm_pcs::air::eval_public_values_digest_host::<F, EF>(&alpha, betas, alpha, &pv)
        } else {
            EF::ZERO
        };
        let total: EF = n.iter().zip(d.iter()).map(|(a, b)| *a / *b).sum();
        let half = n.len() / 2;
        n[half] += (target - total) * d[half];
    })
}

fn honest_public_values() -> (Vec<F>, bool) {
    let prover = prover();
    let _g = install(fast());
    let (_, proof) = prove(&prover, &program(), [3, 9]);
    (proof.shard_proofs[0].public_values.clone(), prover.machine().has_public_value_buses())
}

/// The harness itself: with free proof of work and no tampering, the
/// production prover's proof verifies, and a byte mutation is still caught.
#[test]
fn hooked_honest_proof_verifies() {
    match attempt(fast()) {
        Outcome::Accepted => {}
        other => panic!("an honest hooked proof must verify: {other:?}"),
    }
    let layout = hooks::last_layout().expect("the prover noted its layout");
    eprintln!("mask layout: {layout:?}");
}

/// (a) A chip whose committed height is not its real height plus the ten
/// random rows: one random row fewer (its last real row would leave the
/// constrained rows), one more (a random row would enter them), and a proof
/// whose claimed heights are not the committed ones.
#[test]
fn zk_rejects_wrong_heights() {
    expect_rejected(
        "one random row fewer",
        attempt(Hooks {
            traces: Some(Arc::new(|t: &mut Traces<F>| {
                edit_cells(t, ALU, |v, w| v.truncate(v.len() - w))
            })),
            ..fast()
        }),
    );
    expect_rejected(
        "one random row more",
        attempt(Hooks {
            traces: Some(Arc::new(|t: &mut Traces<F>| {
                edit_cells(t, ALU, |v, w| {
                    let mut rng = rand::rngs::StdRng::seed_from_u64(11);
                    v.extend((0..w).map(|_| F::from_u32(rng.gen_range(0..F::ORDER_U32))));
                })
            })),
            ..fast()
        }),
    );
    // Every chip of the shrink machine with main columns, one random row
    // fewer and one more.
    let machine = A::shrink_machine(SC::default());
    let names: Vec<String> = machine
        .chips()
        .iter()
        .filter(|c| p3_air::BaseAir::<F>::width(*c) > 0)
        .map(|c| c.name())
        .collect();
    for name in names {
        for more in [false, true] {
            let n = name.clone();
            let outcome = attempt(Hooks {
                traces: Some(Arc::new(move |t: &mut Traces<F>| {
                    edit_cells(t, &n, |v, w| {
                        if more {
                            v.extend(core::iter::repeat_n(F::ONE, w));
                        } else {
                            v.truncate(v.len() - w);
                        }
                    })
                })),
                ..fast()
            });
            let what = format!("{name}: one random row {}", if more { "more" } else { "fewer" });
            match outcome {
                Outcome::ProverRefused(e) => eprintln!("{what}: the prover refuses ({e})"),
                other => expect_rejected(&what, other),
            }
        }
    }

    // A proof whose claimed height differs from the committed geometry: the
    // commitment is honest, the opening proves a store one row shorter.
    let prover = prover();
    let program = program();
    let (pk, vk) = prover.setup(&program);
    let _g = install(fast());
    let rec = record(&program, [3, 9]);
    let mut data = prover.commit(&rec, prover.generate_traces(&rec).unwrap(), None);
    let store = data.main_data.as_mut().unwrap().main_store.as_mut().unwrap();
    edit_cells(store, ALU, |v, w| v.truncate(v.len() - w));
    let mut challenger = prover.machine().config().challenger();
    pk.observe_into(&mut challenger);
    match catch_unwind(AssertUnwindSafe(|| prover.open(&pk, data, &mut challenger))) {
        Err(e) => eprintln!("claimed height off the commitment: the prover refuses ({})", panic_text(e)),
        Ok(Err(e)) => eprintln!("claimed height off the commitment: the prover refuses ({e:?})"),
        Ok(Ok(proof)) => {
            let proof = MachineProof::from_shards(vec![proof]);
            let r = verify(&prover, &vk, &proof);
            expect_rejected(
                "claimed height off the commitment",
                r.map_or_else(Outcome::Rejected, |()| Outcome::Accepted),
            );
        }
    }
}

/// (b) Nonzero LogUp numerators on a random row.  The first random row of
/// the ALU is set to sevens before the commitment, so its lookups share one
/// denominator; the prover gives two of them numerators `+1` and `−1`: the
/// output's total is unchanged (the public-value balance holds), and only
/// the verifier's leaf reconstruction (numerators zero past the constrained
/// height) can catch it.  Then every numerator of that row `1`, the
/// difference hidden in the virtual slice.
#[test]
fn zk_rejects_numerators_on_random_rows() {
    let h = real_height(ALU);
    let sevens = move |t: &mut Traces<F>| {
        edit_cells(t, ALU, |v, w| v[h * w..(h + 1) * w].iter_mut().for_each(|c| *c = F::from_u32(7)))
    };
    expect_rejected(
        "+1/−1 numerators on a random row",
        attempt(Hooks {
            traces: Some(Arc::new(sevens)),
            first_layer: Some(Arc::new(move |chip: &str, n: &mut [F], d: &[EF], k: usize, _m: &[F], _w: usize| {
                if chip != ALU {
                    return;
                }
                let row = &d[h * k..(h + 1) * k];
                let (i, j) = (0..k)
                    .flat_map(|i| (i + 1..k).map(move |j| (i, j)))
                    .find(|&(i, j)| row[i] == row[j])
                    .expect("two lookups of the sevens row share a denominator");
                assert!(n[h * k + i] == F::ZERO && n[h * k + j] == F::ZERO, "zero past the cut");
                n[h * k + i] = F::ONE;
                n[h * k + j] = F::NEG_ONE;
            })),
            ..fast()
        }),
    );
    let (pv, has_pv) = honest_public_values();
    expect_rejected(
        "live numerators on a random row, hidden in the virtual slice",
        attempt(Hooks {
            first_layer: Some(Arc::new(move |chip: &str, n: &mut [F], _d: &[EF], k: usize, _m: &[F], _w: usize| {
                if chip == ALU {
                    n[h * k..(h + 1) * k].iter_mut().for_each(|c| *c = F::ONE);
                }
            })),
            extended_output: Some(compensate_in_virtual_slice(pv, has_pv)),
            ..fast()
        }),
    );
}

/// (c) Forged virtual GKR cells: a real-row lookup imbalance (an ALU row's
/// `in1` and `out` both raised by one, so its constraint holds) hidden in the
/// virtual numerator; the virtual pair's `p` moved in both leaves (the total
/// unchanged); a virtual denominator moved; a zero virtual denominator.
#[test]
fn zk_rejects_forged_virtual_cells() {
    let (pv, has_pv) = honest_public_values();
    // The ALU's first entry: `out` in column 0, `in1` in column 1.
    let raise = |t: &mut Traces<F>| {
        edit_cells(t, ALU, |v, _w| {
            v[0] += F::ONE;
            v[1] += F::ONE;
        })
    };
    // Without the virtual slice the imbalance fails the public-value balance.
    expect_rejected(
        "real-row lookup imbalance",
        attempt(Hooks { traces: Some(Arc::new(raise)), ..fast() }),
    );
    expect_rejected(
        "real-row lookup imbalance hidden in the virtual numerator",
        attempt(Hooks {
            traces: Some(Arc::new(raise)),
            extended_output: Some(compensate_in_virtual_slice(pv, has_pv)),
            ..fast()
        }),
    );
    expect_rejected(
        "virtual p moved in both leaves",
        attempt(Hooks {
            extended_output: Some(Arc::new(|n: &mut [EF], _d: &mut [EF], _a: EF, _b: &[EF]| {
                let half = n.len() / 2;
                n[half] += EF::ONE;
                n[half + 1] -= EF::ONE;
            })),
            ..fast()
        }),
    );
    expect_rejected(
        "virtual denominator u0 moved",
        attempt(Hooks {
            extended_output: Some(Arc::new(|_n: &mut [EF], d: &mut [EF], _a: EF, _b: &[EF]| {
                let half = d.len() / 2;
                d[half + 2] += EF::ONE;
            })),
            ..fast()
        }),
    );
    let _ = attempt(fast());
    let layout = hooks::last_layout().expect("a layout");
    let dim = layout.dim;
    let u0 = layout.virtual_leaves + dim;
    match attempt(Hooks { region: (u0..u0 + dim).map(|i| (i, F::ZERO)).collect(), ..fast() }) {
        Outcome::ProverRefused(e) => eprintln!("zero virtual denominator: the prover refuses ({e})"),
        other => expect_rejected("zero virtual denominator (u0 = 0 in the cells)", other),
    }
}

/// (d) Multiplicities that read the main trace: the ALU's first lookup's
/// numerator raised by its main column 0 on every committed row (as if its
/// multiplicity read that column), hidden in the virtual slice, and bare.
/// (`multiplicities_reading_main_columns_are_refused` in `zkm-pcs` checks
/// that a chip whose AIR does this is refused outright.)
#[test]
fn zk_rejects_main_dependent_multiplicities() {
    let (pv, has_pv) = honest_public_values();
    let reads_main = |chip: &str, n: &mut [F], _d: &[EF], k: usize, m: &[F], w: usize| {
        if chip != ALU || w == 0 {
            return;
        }
        for row in 0..m.len() / w {
            n[row * k] += m[row * w];
        }
    };
    expect_rejected(
        "main-dependent multiplicity",
        attempt(Hooks { first_layer: Some(Arc::new(reads_main)), ..fast() }),
    );
    expect_rejected(
        "main-dependent multiplicity hidden in the virtual slice",
        attempt(Hooks {
            first_layer: Some(Arc::new(reads_main)),
            extended_output: Some(compensate_in_virtual_slice(pv, has_pv)),
            ..fast()
        }),
    );
}

/// (e) A verifier asked for recursion pins refuses a zk shard: the zk ring
/// checks no pinned geometry, so accepting would silently drop the pins.
#[test]
fn zk_refuses_recursion_pins() {
    let prover = prover();
    let program = program();
    let _g = install(fast());
    let (vk, proof) = prove(&prover, &program, [3, 9]);
    verify(&prover, &vk, &proof).expect("honest");
    let pinned = CpuProver::<SC, A>::new(
        A::shrink_machine(SC::default()).with_recursion_pins(Some(zkm_pcs::jagged::RECURSION_PINS)),
    );
    let r = verify(&pinned, &vk, &proof);
    expect_rejected("an honest proof under recursion pins", r.map_or_else(Outcome::Rejected, |()| Outcome::Accepted));
}

/// The hinted program followed by writes of every recursion public value
/// and their commitment: its public-values chip then binds the `digest`
/// slots.
fn committing_program() -> Arc<RecursionProgram<F>> {
    use std::borrow::Borrow;
    use crate::air::{RecursionPublicValues, NUM_PV_ELMS_TO_HASH, RECURSIVE_PROOF_NUM_PV_ELTS};
    let mut instructions = hinted_instructions(127);
    let addrs: [u32; RECURSIVE_PROOF_NUM_PV_ELTS] = core::array::from_fn(|i| 1000 + i as u32);
    for (i, &addr) in addrs.iter().enumerate() {
        let read = (NUM_PV_ELMS_TO_HASH..NUM_PV_ELMS_TO_HASH + crate::DIGEST_SIZE).contains(&i);
        instructions.push(instr::mem_block(
            MemAccessKind::Write,
            u32::from(read),
            addr,
            Block::from(F::from_u32(7 * i as u32 + 3)),
        ));
    }
    let pv: &RecursionPublicValues<u32> = addrs.as_slice().borrow();
    instructions.push(instr::commit_public_values(pv));
    let mut program =
        RecursionProgram::new(crate::RawProgram::from_linear(instructions), 0, Vec::new(), None);
    program.total_memory = program.computed_total_memory();
    Arc::new(program)
}

/// Public values edited between the commitment and the opening, the
/// transcript then absorbing the edited ones, on a program that commits
/// its public values.  A `digest` slot is bound by the public-values chip
/// and the edit is rejected.  Every other slot is read by no constraint and
/// no bus of the recursion machine (`has_public_value_buses` is false on
/// every recursion ring, zk or not): the shard verifier accepts the edit.
/// Those slots are bound only through the digest, which
/// `ZKMProver::verify_zk_shrink_for_digest` checks against the whole
/// statement (`is_root_public_values_valid` and equality with the expected
/// vector), so this is the recursion machine's design, not a zk forgery.
#[test]
fn zk_public_values_binding() {
    use crate::air::NUM_PV_ELMS_TO_HASH;
    let prover = prover();
    let program = committing_program();
    let (pk, vk) = prover.setup(&program);
    let _g = install(fast());
    let rec = record(&program, [3, 9]);
    let edited = |slot: usize| -> Outcome {
        let mut data = prover.commit(&rec, prover.generate_traces(&rec).unwrap(), None);
        data.public_values[slot] += F::ONE;
        let mut challenger = prover.machine().config().challenger();
        pk.observe_into(&mut challenger);
        match catch_unwind(AssertUnwindSafe(|| prover.open(&pk, data, &mut challenger))) {
            Err(e) => Outcome::ProverRefused(panic_text(e)),
            Ok(Err(e)) => Outcome::ProverRefused(format!("{e:?}")),
            Ok(Ok(p)) => verify(&prover, &vk, &MachineProof::from_shards(vec![p]))
                .map_or_else(Outcome::Rejected, |()| Outcome::Accepted),
        }
    };
    {
        let (_, honest) = {
            let mut challenger = prover.machine().config().challenger();
            let p = prover.prove(&pk, vec![rec.clone()], &mut challenger, ZKMCoreOpts::default()).unwrap();
            ((), p)
        };
        verify(&prover, &vk, &honest).expect("the committing program's honest proof verifies");
    }
    for slot in NUM_PV_ELMS_TO_HASH..NUM_PV_ELMS_TO_HASH + crate::DIGEST_SIZE {
        expect_rejected(&format!("digest public value {slot} edited after the commitment"), edited(slot));
    }
    let mut unbound = Vec::new();
    for slot in [0usize, NUM_PV_ELMS_TO_HASH - 1, zkm_pcs::PROOF_MAX_NUM_PVS - 1] {
        match edited(slot) {
            Outcome::Accepted => unbound.push(slot),
            other => eprintln!("public value {slot} edited: {other:?}"),
        }
    }
    eprintln!(
        "public values outside the digest accepted when edited (bound only through the digest by \
         the statement check): slots {unbound:?}"
    );
}

/// (f) An omitted chip; an unknown chip name in the heights; trailing bytes
/// after the opening bundle; and a seeded sample of single bit flips over
/// the whole serialized proof.
#[test]
fn zk_rejects_other_prover_edits() {
    let prover = prover();
    let program = program();

    // An omitted chip.
    for name in ["Select", ALU] {
        let n = name.to_string();
        let outcome = attempt(Hooks {
            traces: Some(Arc::new(move |t: &mut Traces<F>| {
                t.named_traces.remove(&n);
            })),
            ..fast()
        });
        match outcome {
            Outcome::ProverRefused(e) => eprintln!("omitted chip {name}: the prover refuses ({e})"),
            other => expect_rejected(&format!("omitted chip {name}"), other),
        }
    }

    let _g = install(fast());
    let (vk, proof) = prove(&prover, &program, [3, 9]);
    verify(&prover, &vk, &proof).expect("honest");
    // A chip dropped from an honest proof: its height and its openings at
    // `z*` and at `ζ`.
    for name in ["Select", ALU] {
        let mut dropped = proof.clone();
        let j = &mut dropped.shard_proofs[0].jagged_shard_proof;
        let i = j.chip_heights.keys().position(|n| n == name).unwrap();
        j.chip_heights.remove(name);
        j.opened_values.chips.remove(i);
        j.logup_gkr_proof.logup_evaluations.chip_openings.remove(name);
        expect_rejected(
            &format!("chip {name} dropped from the proof"),
            verify(&prover, &vk, &dropped).map_or_else(Outcome::Rejected, |()| Outcome::Accepted),
        );
    }
    // An unknown chip name beside the real ones.
    let mut extra = proof.clone();
    extra.shard_proofs[0].jagged_shard_proof.chip_heights.insert("NoSuchChip".into(), 16);
    expect_rejected(
        "an unknown chip name in chip_heights",
        verify(&prover, &vk, &extra).map_or_else(Outcome::Rejected, |()| Outcome::Accepted),
    );
    // Trailing bytes after the bundle.
    let mut trailing = proof.clone();
    if let EvaluationProof::Bytes(b) = &mut trailing.shard_proofs[0].jagged_shard_proof.evaluation_proof {
        b.extend_from_slice(&[0u8; 7]);
    }
    expect_rejected(
        "trailing bytes after the bundle",
        verify(&prover, &vk, &trailing).map_or_else(Outcome::Rejected, |()| Outcome::Accepted),
    );
    // The bundle re-encoded with a wider integer form (rmp accepts a
    // `uint 64` where the canonical encoding writes a fixint).
    {
        let b = bundle_of(&proof.shard_proofs[0].jagged_shard_proof);
        let canonical_bytes = b.to_bytes();
        let mut wide = proof.clone();
        if let Some(at) = canonical_bytes.iter().position(|&x| x <= 0x7f) {
            let mut w = canonical_bytes[..at].to_vec();
            w.push(0xcf);
            w.extend_from_slice(&u64::from(canonical_bytes[at]).to_be_bytes());
            w.extend_from_slice(&canonical_bytes[at + 1..]);
            if Bundle::from_bytes(&w).is_some() {
                wide.shard_proofs[0].jagged_shard_proof.evaluation_proof = EvaluationProof::Bytes(w);
                expect_rejected(
                    "a bundle with a wider integer encoding",
                    verify(&prover, &vk, &wide).map_or_else(Outcome::Rejected, |()| Outcome::Accepted),
                );
            }
        }
    }

    // Single bit flips over the serialized proof.  An accepted flip is benign
    // only when it leaves the proof's normal form (`normal_form`) unchanged.
    let canonical = normal_form;
    let bytes = bincode::serialize(&proof).unwrap();
    let reference = canonical(&proof);
    let mut rng = rand::rngs::StdRng::seed_from_u64(0xf11b);
    let (mut unparsed, mut rejected, same, mut panicked) = (0usize, 0usize, 0usize, Vec::new());
    let flips = 160;
    for _ in 0..flips {
        let at = rng.gen_range(0..bytes.len());
        let bit = rng.gen_range(0..8);
        let mut b = bytes.clone();
        b[at] ^= 1 << bit;
        let Ok(p) = bincode::deserialize::<MachineProof<SC>>(&b) else {
            unparsed += 1;
            continue;
        };
        match catch_unwind(AssertUnwindSafe(|| verify(&prover, &vk, &p))) {
            Err(e) => panicked.push((at, bit, panic_text(e))),
            Ok(Err(_)) => rejected += 1,
            Ok(Ok(())) => {
                // Every field is read or canonical: no flip is accepted.
                assert!(
                    canonical(&p) == reference,
                    "FORGERY ACCEPTED: bit {bit} of byte {at} flipped to a different accepted proof \
                     (bundle parts that differ: {:?})",
                    bundle_parts_that_differ(&p, &proof, true)
                );
                panic!("SECOND ENCODING ACCEPTED: bit {bit} of byte {at}");
            }
        }
    }
    eprintln!(
        "{flips} bit flips over {} bytes: {unparsed} do not parse, {rejected} rejected, {same} \
         accepted, {} verifier panics {panicked:?}",
        bytes.len(),
        panicked.len()
    );

    // Flips in the bundle's last 1200 bytes (the jagged-eval proof, the
    // packing and the commit's chip shapes), where a whole-proof flip was
    // once accepted: every accepted one must leave the normal form alone.
    let tail_len = match &proof.shard_proofs[0].jagged_shard_proof.evaluation_proof {
        EvaluationProof::Bytes(b) => b.len(),
        _ => panic!("the zk ring opens to bytes"),
    };
    let start = tail_len.saturating_sub(1200);
    let (mut t_unparsed, mut t_rejected, mut landed) = (0usize, 0usize, BTreeMap::<String, usize>::new());
    let tail_flips = 240;
    for _ in 0..tail_flips {
        let at = rng.gen_range(start..tail_len);
        let bit = rng.gen_range(0..8);
        let mut p = proof.clone();
        if let EvaluationProof::Bytes(b) = &mut p.shard_proofs[0].jagged_shard_proof.evaluation_proof {
            b[at] ^= 1 << bit;
            if Bundle::from_bytes(b).is_none() {
                t_unparsed += 1;
            }
        }
        match catch_unwind(AssertUnwindSafe(|| verify(&prover, &vk, &p))) {
            Err(e) => panicked.push((at, bit, panic_text(e))),
            Ok(Err(_)) => t_rejected += 1,
            Ok(Ok(())) => {
                assert!(
                    canonical(&p) == reference,
                    "FORGERY ACCEPTED: bit {bit} of bundle byte {at} flipped to a different \
                     accepted proof (bundle parts that differ: {:?})",
                    bundle_parts_that_differ(&p, &proof, true)
                );
                let parts = format!("{:?}", bundle_parts_that_differ(&p, &proof, false));
                *landed.entry(parts).or_default() += 1;
                panic!("SECOND ENCODING ACCEPTED: bit {bit} of bundle byte {at} ({landed:?})");
            }
        }
    }
    eprintln!(
        "{tail_flips} bit flips in the bundle's last {} bytes: {t_rejected} rejected ({t_unparsed} \
         of them do not decode), accepted with the normal form unchanged: {landed:?}",
        tail_len - start
    );
    assert!(panicked.is_empty(), "the verifier panics on malformed input: {panicked:?}");
}

// ---------------------------------------------------------------------------
// The leakage test.

/// The masks a leakage scenario switches off in the proof under test.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Off {
    Nothing,
    RandomRows,
    ZerocheckMask,
    GkrVirtualSlice,
    GkrRoundMasks,
    JaggedMask,
    StripeBlinds,
    WhirMasks,
}

const STATS: [&str; 7] = [
    "random rows",
    "zerocheck messages",
    "GKR output",
    "GKR rounds",
    "jagged reduction",
    "stripe values",
    "WHIR final vector",
];

fn ef_cells(at: usize, v: EF) -> Vec<(usize, F)> {
    v.as_basis_coefficients_slice().iter().enumerate().map(|(u, &c)| (at + u, c)).collect()
}

fn virtual_cells(layout: &zkm_pcs::zk_mask::ZkCellLayout, [p, u0, u1]: [EF; 3]) -> Vec<(usize, F)> {
    let d = layout.dim;
    let at = layout.virtual_leaves;
    [ef_cells(at, p), ef_cells(at + d, u0), ef_cells(at + 2 * d, u1)].concat()
}

/// The hooks of the proof under test with `off` switched off.
fn scenario(off: Off, layout: &zkm_pcs::zk_mask::ZkCellLayout, stripes: usize) -> Hooks {
    let zeros = |r: core::ops::Range<usize>| r.map(|i| (i, F::ZERO)).collect::<Vec<_>>();
    let d = layout.dim;
    let gkr_rounds = layout.virtual_leaves + 3 * d..layout.end;
    let mut h = fast();
    match off {
        Off::Nothing => {}
        Off::RandomRows => h.random_rows = RandomRows::Zero,
        Off::ZerocheckMask => h.region = zeros(layout.zerocheck_skip..layout.jagged),
        Off::JaggedMask => h.region = zeros(layout.jagged..layout.virtual_leaves),
        Off::GkrVirtualSlice => h.region = virtual_cells(layout, [EF::ZERO, EF::ONE, EF::ONE]),
        Off::GkrRoundMasks => h.region = zeros(gkr_rounds),
        Off::StripeBlinds => h.region = zeros(layout.end..layout.end + stripes * d),
        Off::WhirMasks => h.whir_masks_off = true,
    }
    h
}

/// The random rows (row-major, per chip) under which `shard`'s openings at
/// `ζ` and `z*` are those of `witness`: the unique solution of the
/// `2·DIM × 2·DIM` system of each column (see the linear-leakage test).
fn rows_forced_by(shard: &Shard, witness: [u32; 2]) -> BTreeMap<String, Vec<F>> {
    use zkm_pcs::shard_level::zk::{random_row_matrix, skip_row_weight, zk_random_rows};
    let prover = prover();
    let rows = zk_random_rows::<F, EF>();
    let traces = prover.generate_traces(&record(&program(), witness)).unwrap();
    let zeta = shard.logup_gkr_proof.logup_evaluations.point.clone();
    let z_star = shard.zerocheck_proof.point_and_eval.0.clone();
    let eq_lsb_at = |point: &[EF], row: usize| -> EF {
        point.iter().enumerate().fold(EF::ONE, |acc, (i, &x)| {
            acc * if (row >> i) & 1 == 1 { x } else { EF::ONE - x }
        })
    };
    let coords = |e: EF| e.as_basis_coefficients_slice().to_vec();
    let chips: Vec<_> = prover.machine().shard_chips_named(&shard.chip_heights).collect();
    let mut forced = BTreeMap::new();
    for (i, chip) in chips.iter().enumerate() {
        let name = chip.name();
        let o = &shard.opened_values.chips[i];
        let width = o.main.local.len();
        if width == 0 {
            continue;
        }
        let h = shard.chip_heights[&name] - rows;
        let real = traces[&name].inner().as_ref().unwrap().guts().as_slice().to_vec();
        assert!(real.len() >= h * width, "{name}: the witness's real rows");
        let b = random_row_matrix::<F, EF>(&zeta, &z_star, h, rows);
        let eq_zeta: Vec<EF> = (0..h).map(|row| eq_lsb_at(&zeta, row)).collect();
        let eq_z: Vec<EF> = (0..h).map(|row| skip_row_weight::<F, EF>(&z_star, row)).collect();
        let at_zeta = shard.logup_gkr_proof.logup_evaluations.chip_openings[&name]
            .main_trace_evaluations_full
            .as_ref()
            .unwrap();
        let mut cells = vec![F::ZERO; rows * width];
        for k in 0..width {
            let (a, z) = (0..h).fold((EF::ZERO, EF::ZERO), |(a, z), row| {
                let v = real[row * width + k];
                (a + eq_zeta[row] * v, z + eq_z[row] * v)
            });
            let target: Vec<F> =
                coords(at_zeta[k] - a).into_iter().chain(coords(o.main.local[k] - z)).collect();
            let r = solve(&b, &target).expect("the random rows hide every opening");
            for (j, v) in r.into_iter().enumerate() {
                cells[j * width + k] = v;
            }
        }
        forced.insert(name, cells);
    }
    forced
}

/// Re-run the prover on `witness` under the recorded challenges `tape`,
/// every mask off, the random rows `forced`, the virtual leaves `virt`.
fn replay(
    tape: &[zkm_pcs::shrink::fixed::Draw],
    witness: [u32; 2],
    forced: BTreeMap<String, Vec<F>>,
    layout: &zkm_pcs::zk_mask::ZkCellLayout,
    virt: [EF; 3],
) -> Shard {
    let prover = CpuProver::<RepSC, A>::new(A::shrink_machine(RepSC::default()));
    let program = program();
    let (pk, _) = prover.setup(&program);
    start_replay(tape.to_vec());
    let _g = install(Hooks {
        random_rows: RandomRows::Forced(forced),
        whir_masks_off: true,
        region_zero: true,
        region: virtual_cells(layout, virt),
        ..fast()
    });
    let mut proof = prover
        .prove(&pk, vec![record(&program, witness)], &mut ReplayChallenger::new(), ZKMCoreOpts::default())
        .expect("the replayed prover");
    let (used, len) = replay_progress();
    assert_eq!(used, len, "the replay drew exactly the recorded challenges");
    *proof.shard_proofs.pop().unwrap().jagged_shard_proof
}

/// The proof with its bundle decoded and re-encoded, and every field the zk
/// verifier does not read cleared: the openings' `next`, permutation,
/// quotient, cumulative-sum and log-degree entries, the original-commitment
/// copies and the row and padding counts (see `zk_fields_the_verifier_reads`),
/// and, because this harness grinds at zero bits, every proof-of-work
/// witness.  Two proofs with one normal form make the same claims.
fn normal_form(p: &MachineProof<SC>) -> Vec<u8> {
    let mut p = p.clone();
    for s in &mut p.shard_proofs {
        s.global_chain_lane = 0;
        let j = &mut s.jagged_shard_proof;
        j.logup_gkr_proof.witness = F::ZERO;
        for c in &mut j.opened_values.chips {
            c.preprocessed.next.clear();
            c.main.next.clear();
            c.permutation.local.clear();
            c.permutation.next.clear();
            c.quotient.clear();
            c.local_cumulative_sum = EF::ZERO;
            c.log_degree = 0;
        }
        j.main_original_commitment = [F::ZERO; 8];
        j.preprocessed_original_commitment = [F::ZERO; 8];
        j.row_counts.clear();
        j.padding_column_counts.clear();
        j.preprocessed_row_counts.clear();
        j.padding_row_heights.clear();
        if let EvaluationProof::Bytes(b) = &mut j.evaluation_proof {
            if let Some(mut x) = Bundle::from_bytes(b) {
                x.whir_proof.batch_grinding_witness = F::ZERO;
                x.whir_proof.whir_proof.folding_pow.iter_mut().for_each(|w| w.0 = F::ZERO);
                x.whir_proof.whir_proof.final_pow.0 = F::ZERO;
                // Bundle fields no zk check reads (`zk_bundle_fields_the_verifier_reads`):
                // the packing's stored dense size (the verifier derives it from
                // the total), the commit's chip shapes (it takes them from the
                // key), and the jagged-eval point and final value (the host
                // computes the jagged evaluation itself; only the point's
                // length is checked).
                x.packing.log_dense_size = 0;
                x.commit.chip_dims.clear();
                let psp = &mut x.jagged_eval.partial_sumcheck_proof;
                psp.point_and_eval.0.iter_mut().for_each(|c| *c = EF::ZERO);
                psp.point_and_eval.1 = EF::ZERO;
                *b = x.to_bytes();
            }
        }
    }
    bincode::serialize(&p).unwrap()
}

/// Which fields of the proof the zk verifier reads: each mutation below
/// leaves the statement alone, and every one is now rejected (the fields no
/// zk check reads must hold their one canonical value), so the test fails
/// if any is accepted.  The proof-of-work witnesses are
/// free here only because this harness grinds at zero bits;
/// `zk_shard_rejects_every_mutation` checks them at the production bits.
#[test]
fn zk_fields_the_verifier_reads() {
    let prover = prover();
    let program = program();
    let _g = install(fast());
    let (vk, proof) = prove(&prover, &program, [3, 9]);
    verify(&prover, &vk, &proof).expect("honest");
    let one = EF::ONE;
    let i = proof.shard_proofs[0]
        .jagged_shard_proof
        .opened_values
        .chips
        .iter()
        .position(|c| !c.main.local.is_empty())
        .unwrap();
    let edit = |f: &dyn Fn(&mut Shard)| {
        let mut p = proof.clone();
        f(&mut p.shard_proofs[0].jagged_shard_proof);
        p
    };
    // Every field is read or required canonical (the zk shard verifier's
    // `check_canonical_shard`, the zero witness at zero grinding bits, the
    // zero lane): no edit is accepted.
    let unread: [&str; 0] = [];
    let mut lane = proof.clone();
    lane.shard_proofs[0].global_chain_lane = 1;
    let cases: Vec<(&str, MachineProof<SC>)> = vec![
        ("opening preprocessed.next", edit(&|p| p.opened_values.chips[i].preprocessed.next.push(one))),
        ("opening main.next", edit(&|p| p.opened_values.chips[i].main.next.push(one))),
        ("opening permutation.local", edit(&|p| p.opened_values.chips[i].permutation.local.push(one))),
        ("opening permutation.next", edit(&|p| p.opened_values.chips[i].permutation.next.push(one))),
        ("opening quotient", edit(&|p| p.opened_values.chips[i].quotient.push(vec![one]))),
        ("opening local_cumulative_sum", edit(&|p| p.opened_values.chips[i].local_cumulative_sum += one)),
        ("opening log_degree", edit(&|p| p.opened_values.chips[i].log_degree += 1)),
        ("main_original_commitment", edit(&|p| p.main_original_commitment[0] += F::ONE)),
        ("preprocessed_original_commitment", edit(&|p| p.preprocessed_original_commitment[0] += F::ONE)),
        ("row_counts", edit(&|p| p.row_counts.push(vec![1]))),
        ("padding_column_counts", edit(&|p| p.padding_column_counts.push(1))),
        ("preprocessed_row_counts", edit(&|p| p.preprocessed_row_counts.push(F::ONE))),
        ("padding_row_heights", edit(&|p| p.padding_row_heights.push(vec![F::ONE]))),
        ("global_pow_witness", edit(&|p| p.global_pow_witness = Some(F::ONE))),
        ("jagged public values", edit(&|p| p.public_values[0] += F::ONE)),
        ("global_chain_lane", lane),
        ("GKR witness (zero-bit grinding)", edit(&|p| p.logup_gkr_proof.witness += F::ONE)),
        ("chip_heights unknown name", edit(&|p| {
            p.chip_heights.insert("NoSuchChip".into(), 16);
        })),
        ("global proof appended", {
            let mut p = proof.clone();
            p.global_proofs.push(p.shard_proofs[0].clone());
            p
        }),
    ];
    let mut accepted = Vec::new();
    for (what, bad) in &cases {
        match verify(&prover, &vk, bad) {
            Ok(()) => {
                eprintln!("UNREAD (accepted when changed): {what}");
                accepted.push(*what);
            }
            Err(e) => eprintln!("read: {what}: {}", e.chars().take(140).collect::<String>()),
        }
    }
    let unexpected: Vec<_> = accepted.iter().filter(|w| !unread.contains(w)).collect();
    assert!(unexpected.is_empty(), "accepted mutations of fields a zk check should read: {unexpected:?}");
    // The normal form clears exactly the unread fields.
    for (what, bad) in &cases {
        if accepted.contains(what) {
            assert!(normal_form(bad) == normal_form(&proof), "{what}: the normal form clears it");
        }
    }
}

/// Which fields of the opening bundle the zk verifier reads (each mutation
/// is re-encoded and verified).  The accepted ones are fields no zk check
/// reads (malleability: the statement and every checked value stay put),
/// the normal form must clear each, and the test fails if a mutation
/// outside that list is accepted.
#[test]
fn zk_bundle_fields_the_verifier_reads() {
    let prover = prover();
    let program = program();
    let _g = install(fast());
    let (vk, proof) = prove(&prover, &program, [3, 9]);
    verify(&prover, &vk, &proof).expect("honest");
    let one = EF::ONE;
    type Edit = Box<dyn Fn(&mut Bundle)>;
    let cases: Vec<(&str, Edit)> = vec![
        ("packing.offsets[0]", Box::new(|b| b.packing.offsets[0] += 1)),
        ("packing.offsets last", Box::new(|b| *b.packing.offsets.last_mut().unwrap() += 1)),
        ("packing.offsets pushed", Box::new(|b| b.packing.offsets.push(7))),
        ("packing.total_values", Box::new(|b| b.packing.total_values += 1)),
        ("packing.log_dense_size", Box::new(|b| b.packing.log_dense_size += 1)),
        ("packing.column_counts[0]", Box::new(|b| {
            if let Some(c) = b.packing.column_counts.first_mut() { *c += 1 } else { b.packing.column_counts.push(1) }
        })),
        ("packing.round_counts", Box::new(|b| {
            if let Some(r) = b.packing.round_counts.last_mut() { r[0].0 += 1 } else { b.packing.round_counts.push(vec![(1, 1)]) }
        })),
        ("commit.chip_dims[0]", Box::new(|b| b.commit.chip_dims[0].0 += 1)),
        ("commit.chip_dims pushed", Box::new(|b| b.commit.chip_dims.push((1, 1)))),
        ("commit.area", Box::new(|b| b.commit.area += 1)),
        ("preceding_commits pushed", Box::new(|b| {
            let c = b.commit.original_commitment.clone();
            b.preceding_commits.push(c)
        })),
        ("jagged_eval claimed_sum", Box::new(move |b| b.jagged_eval.partial_sumcheck_proof.claimed_sum += one)),
        ("jagged_eval final eval", Box::new(move |b| b.jagged_eval.partial_sumcheck_proof.point_and_eval.1 += one)),
        ("jagged_eval point", Box::new(move |b| {
            if let Some(x) = b.jagged_eval.partial_sumcheck_proof.point_and_eval.0.first_mut() { *x += one }
        })),
        ("jagged_eval last message", Box::new(move |b| {
            if let Some(m) = b.jagged_eval.partial_sumcheck_proof.univariate_polys.last_mut() {
                m.coefficients[0] += one
            }
        })),
        ("y_per_chip last", Box::new(move |b| *b.y_per_chip.last_mut().unwrap().last_mut().unwrap() += one)),
        ("reduction last eval point", Box::new(move |b| *b.reduction.eval_point.last_mut().unwrap() += one)),
    ];
    // The dense size is checked against the total, the commit's shape
    // against its area and the jagged-eval sumcheck in full (point, final
    // value, closing identity): no bundle edit is accepted.
    let unread: [&str; 0] = [];
    let mut accepted = Vec::new();
    for (what, f) in &cases {
        let bad = with_bundle(&proof, |b| f(b));
        match catch_unwind(AssertUnwindSafe(|| verify(&prover, &vk, &bad))) {
            Err(e) => panic!("{what}: the verifier panics: {}", panic_text(e)),
            Ok(Ok(())) => {
                eprintln!("UNREAD (accepted when changed): bundle {what}");
                accepted.push(*what);
                assert!(normal_form(&bad) == normal_form(&proof), "bundle {what}: the normal form clears it");
            }
            Ok(Err(e)) => eprintln!("read: bundle {what}: {}", e.chars().take(140).collect::<String>()),
        }
    }
    eprintln!("bundle fields accepted when changed: {accepted:?}");
    let unexpected: Vec<_> = accepted.iter().filter(|w| !unread.contains(w)).collect();
    assert!(unexpected.is_empty(), "accepted mutations of bundle fields a zk check should read: {unexpected:?}");
}

/// The parts of shard 0's opening bundle in which `a` and `b` differ, after
/// the normal form when `normal` (`["outside the bundle"]` when the bundles
/// agree).
fn bundle_parts_that_differ(a: &MachineProof<SC>, b: &MachineProof<SC>, normal: bool) -> Vec<&'static str> {
    let parts = |p: &MachineProof<SC>| -> Option<Vec<(&'static str, Vec<u8>)>> {
        let p: MachineProof<SC> =
            if normal { bincode::deserialize(&normal_form(p)).ok()? } else { p.clone() };
        if let EvaluationProof::Bytes(b) = &p.shard_proofs[0].jagged_shard_proof.evaluation_proof {
            Bundle::from_bytes(b)?;
        }
        let x = bundle_of(&p.shard_proofs[0].jagged_shard_proof);
        let psp = &x.jagged_eval.partial_sumcheck_proof;
        Some(vec![
            ("reduction", bytes_of(&x.reduction)),
            ("whir_proof", bytes_of(&x.whir_proof)),
            ("y_per_chip", bytes_of(&x.y_per_chip)),
            ("commit", bytes_of(&x.commit)),
            ("packing", bytes_of(&x.packing)),
            ("jagged_eval claimed_sum", bytes_of(&psp.claimed_sum)),
            ("jagged_eval univariate_polys", bytes_of(&psp.univariate_polys)),
            ("jagged_eval point_and_eval", bytes_of(&psp.point_and_eval)),
            ("preceding_commits", bytes_of(&x.preceding_commits)),
        ])
    };
    match (parts(a), parts(b)) {
        (Some(pa), Some(pb)) => {
            let differ: Vec<_> =
                pa.iter().zip(&pb).filter(|(x, y)| x.1 != y.1).map(|(x, _)| x.0).collect();
            if differ.is_empty() {
                vec!["outside the bundle"]
            } else {
                differ
            }
        }
        _ => vec!["a bundle that does not decode"],
    }
}

fn bytes_of<T: serde::Serialize>(t: &T) -> Vec<u8> {
    bincode::serialize(t).unwrap()
}

/// The seven statistics of `p` that equal candidate `witness`'s prediction.
fn matches(p: &Shard, tape: &[zkm_pcs::shrink::fixed::Draw], witness: [u32; 2], layout: &zkm_pcs::zk_mask::ZkCellLayout) -> [bool; 7] {
    let forced = rows_forced_by(p, witness);
    let rows_zero = forced.values().all(|cells| cells.iter().all(|c| *c == F::ZERO));
    // Q1: the virtual slice off; its output is the real one.
    let q1 = replay(tape, witness, forced.clone(), layout, [EF::ZERO, EF::ONE, EF::ONE]);
    let (pn, pd) = (&p.logup_gkr_proof.circuit_output.numerator, &p.logup_gkr_proof.circuit_output.denominator);
    let (qn, qd) = (&q1.logup_gkr_proof.circuit_output.numerator, &q1.logup_gkr_proof.circuit_output.denominator);
    // The virtual leaves under which the output is `p`'s: u_h scales half
    // h's denominator, p moves its fraction sum.
    let u0 = pd[0] / qd[0];
    let u1 = pd[1] / qd[1];
    let pp = pn[0] / pd[0] - qn[0] / qd[0];
    let q2 = replay(tape, witness, forced, layout, [pp, u0, u1]);
    let (bp, b1) = (bundle_of(p), bundle_of(&q1));
    let lsh = bp.commit.log_stacking_height as usize;
    let stages = zkm_pcs::whir::zk::zk_stages(&zkm_pcs::whir::zk::zk_compact_whir_config(lsh), lsh);
    let last = *stages.last().unwrap();
    let main = |b: &Bundle| b.whir_proof.whir_proof.final_poly[last.seeds..last.seeds + last.main].to_vec();
    [
        rows_zero,
        p.zerocheck_proof.univariate_polys == q1.zerocheck_proof.univariate_polys,
        bytes_of(&p.logup_gkr_proof.circuit_output) == bytes_of(&q1.logup_gkr_proof.circuit_output),
        bytes_of(&p.logup_gkr_proof.round_proofs) == bytes_of(&q2.logup_gkr_proof.round_proofs),
        bytes_of(&bp.reduction.rounds) == bytes_of(&b1.reduction.rounds),
        bp.whir_proof.batch_evaluations[0] == b1.whir_proof.batch_evaluations[0],
        main(&bp) == main(&b1),
    ]
}

fn bundle_of(j: &Shard) -> Bundle {
    match &j.evaluation_proof {
        EvaluationProof::Bytes(bytes) => Bundle::from_bytes(bytes).expect("a bundle"),
        _ => panic!("the zk ring opens to bytes"),
    }
}

/// Prove `witness` with `off` switched off on the recording ring (the real
/// transcript, fresh OS randomness), check the production ring verifies it,
/// and return its shard and its challenges.
fn proof_under_test(
    witness: [u32; 2],
    off: Off,
    layout: &zkm_pcs::zk_mask::ZkCellLayout,
    stripes: usize,
) -> (Shard, Vec<zkm_pcs::shrink::fixed::Draw>) {
    let rec = CpuProver::<RecSC, A>::new(A::shrink_machine(RecSC::default()));
    let program = program();
    let (pk, _) = rec.setup(&program);
    let _g = install(scenario(off, layout, stripes));
    let _ = take_recording();
    let mut challenger = rec.machine().config().challenger();
    let proof = rec
        .prove(&pk, vec![record(&program, witness)], &mut challenger, ZKMCoreOpts::default())
        .expect("the proof under test");
    let tape = take_recording();
    let proof: MachineProof<SC> = bincode::deserialize(&bincode::serialize(&proof).unwrap()).unwrap();
    let production = super::prover();
    let (_, vk) = production.setup(&program);
    verify(&production, &vk, &proof).expect("the proof under test verifies on the production ring");
    ((*proof.shard_proofs[0].jagged_shard_proof).clone(), tape)
}

/// The leakage test under the real transcript.
///
/// One statement, two witnesses (hints `3 + 9` and `5 + 7`).  A proof `P` of
/// one of them is made by the production prover under the real Fiat–Shamir
/// transcript with fresh OS randomness, and verified by the production
/// verifier.  The distinguisher knows both candidate witnesses, all of `P`
/// and the challenges `P`'s transcript drew.  For each candidate it
/// re-runs the prover on that witness under those challenges with every mask
/// off, the random rows set to the ones `P`'s openings force for that witness
/// (a unique solution: the openings at `ζ` and `z*` are an invertible
/// `2·DIM × 2·DIM` image of each column's random cells), and the GKR's
/// virtual leaves set to the ones `P`'s output forces; then it compares
/// seven parts of `P` with the re-run: the random rows (are they zero?), the
/// zerocheck messages, the GKR output, the GKR round messages, the jagged
/// reduction, the blinded stripe values, and the main block of the WHIR's
/// disclosed vector.  A part leaks when it equals the true witness's
/// re-run and not the other's.
///
/// With every mask on no part equals either re-run, for both witnesses as
/// the true one.  The test then switches each mask off alone in `P` and
/// requires that the distinguisher names the true witness: that is what
/// would fail if that mask were lost.  What it cannot see: the hiding WHIR's
/// seeds, mask coordinates and pads alone (the switch also zeroes the final
/// mask row, which is what it detects; at this shape the main round is one
/// stripe whose query rows are also blinded by the mask region), and
/// anything nonlinear the re-run does not model.
#[test]
fn zk_leakage_real_transcript() {
    let witnesses = [[3u32, 9], [5, 7]];
    // The shard's layout and stripe count, from one honest proof.
    let (layout, stripes) = {
        let prover = prover();
        let _g = install(fast());
        let (_, proof) = prove(&prover, &program(), [3, 9]);
        let layout = hooks::last_layout().expect("a layout");
        let stripes = bundle(&proof).whir_proof.batch_evaluations[0].len();
        (layout, stripes)
    };
    eprintln!("layout {layout:?}, {stripes} stripes");
    let mut report = Vec::new();
    for off in [
        Off::Nothing,
        Off::RandomRows,
        Off::ZerocheckMask,
        Off::GkrVirtualSlice,
        Off::GkrRoundMasks,
        Off::JaggedMask,
        Off::StripeBlinds,
        Off::WhirMasks,
    ] {
        let truths: &[usize] = if off == Off::Nothing { &[0, 1] } else { &[0] };
        for &t in truths {
            let (p, tape) = proof_under_test(witnesses[t], off, &layout, stripes);
            let same = matches(&p, &tape, witnesses[t], &layout);
            let other = matches(&p, &tape, witnesses[1 - t], &layout);
            let leaks: Vec<&str> =
                (0..7).filter(|&s| same[s] && !other[s]).map(|s| STATS[s]).collect();
            eprintln!(
                "{off:?} (true witness {:?}): equal to the true re-run {same:?}, to the other \
                 {other:?}: leaks {leaks:?}",
                witnesses[t]
            );
            if off == Off::Nothing {
                assert!(
                    same.iter().chain(other.iter()).all(|&e| !e),
                    "with every mask on, a part of the proof equals an unmasked re-run"
                );
            } else {
                assert!(!leaks.is_empty(), "{off:?}: the distinguisher does not see the mask off");
            }
            report.push((off, leaks));
        }
    }
    eprintln!("leakage report: {report:?}");
}

/// Where single bit flips of the serialized proof land, field by field: bit
/// 0 and bit 7 at the start, the middle and the end of every field of the
/// proof, and bit 0 at byte 76577 (a flip the fuzz above once saw accepted:
/// a field of the openings no zk check reads).  Every accepted flip must
/// leave the proof's normal form unchanged; the test prints the field of
/// each flip.
#[test]
fn zk_bit_flips_by_field() {
    let prover = prover();
    let program = program();
    let _g = install(fast());
    let (vk, proof) = prove(&prover, &program, [3, 9]);
    verify(&prover, &vk, &proof).expect("honest");
    let s = &proof.shard_proofs[0];
    let j = &*s.jagged_shard_proof;
    let g = &j.logup_gkr_proof;
    let gkr_known = [
        bytes_of(&g.circuit_output).len(),
        bytes_of(&g.round_proofs).len(),
        bytes_of(&g.logup_evaluations).len(),
        bytes_of(&g.witness).len(),
    ];
    let gkr_rest = bytes_of(g).len() - gkr_known.iter().sum::<usize>();
    let parts: Vec<(&str, usize)> = vec![
        ("shard_proofs length", 8),
        ("ShardProof.public_values", bytes_of(&s.public_values).len()),
        ("jagged.public_values", bytes_of(&j.public_values).len()),
        ("main_commitment", bytes_of(&j.main_commitment).len()),
        ("gkr.circuit_output", gkr_known[0]),
        ("gkr.round_proofs", gkr_known[1]),
        ("gkr.logup_evaluations", gkr_known[2]),
        ("gkr.witness", gkr_known[3]),
        ("gkr (other fields)", gkr_rest),
        ("zerocheck_proof", bytes_of(&j.zerocheck_proof).len()),
        ("opened_values", bytes_of(&j.opened_values).len()),
        ("chip_heights", bytes_of(&j.chip_heights).len()),
        ("evaluation_proof", bytes_of(&j.evaluation_proof).len()),
        ("fold_orientation", bytes_of(&j.fold_orientation).len()),
        ("row_counts", bytes_of(&j.row_counts).len()),
        ("padding_column_counts", bytes_of(&j.padding_column_counts).len()),
        ("main_original_commitment", bytes_of(&j.main_original_commitment).len()),
        ("preprocessed_original_commitment", bytes_of(&j.preprocessed_original_commitment).len()),
        ("preprocessed_row_counts", bytes_of(&j.preprocessed_row_counts).len()),
        ("padding_row_heights", bytes_of(&j.padding_row_heights).len()),
        ("preceding_rounds", bytes_of(&j.preceding_rounds).len()),
        ("global_pow_witness", bytes_of(&j.global_pow_witness).len()),
        ("global_chain_lane", bytes_of(&s.global_chain_lane).len()),
        ("global_proofs", bytes_of(&proof.global_proofs).len()),
    ];
    let bytes = bincode::serialize(&proof).unwrap();
    let total: usize = parts.iter().map(|p| p.1).sum();
    if total != bytes.len() {
        eprintln!("the field map covers {total} of {} bytes", bytes.len());
    }
    let mut at = 0;
    let spans: Vec<(&str, usize, usize)> = parts
        .iter()
        .map(|&(name, len)| {
            let span = (name, at, len);
            at += len;
            span
        })
        .collect();
    let field_of = |byte: usize| -> String {
        spans
            .iter()
            .find(|(_, start, len)| byte >= *start && byte < start + len)
            .map(|(name, start, _)| format!("{name} +{}", byte - start))
            .unwrap_or_else(|| "past the end".into())
    };
    eprintln!("field map: {spans:?}");
    eprintln!("byte 76577 lies in {}", field_of(76577));
    let canonical = normal_form;
    let reference = canonical(&proof);
    let mut flips: Vec<(usize, u8)> = vec![(76577, 0)];
    for &(_, start, len) in &spans {
        if len == 0 {
            continue;
        }
        for byte in [start, start + len / 2, start + len - 1] {
            flips.push((byte, 0));
            flips.push((byte, 7));
        }
    }
    let mut different: Vec<(usize, u8, String)> = Vec::new();
    for (byte, bit) in flips {
        if byte >= bytes.len() {
            continue;
        }
        let mut b = bytes.clone();
        b[byte] ^= 1 << bit;
        let field = field_of(byte);
        let verdict = match bincode::deserialize::<MachineProof<SC>>(&b) {
            Err(_) => "does not parse".to_string(),
            Ok(p) => match catch_unwind(AssertUnwindSafe(|| verify(&prover, &vk, &p))) {
                Err(e) => format!("VERIFIER PANIC {}", panic_text(e)),
                Ok(Err(e)) => format!("rejected ({})", e.chars().take(120).collect::<String>()),
                Ok(Ok(())) if canonical(&p) == reference => "accepted, in an unread field".into(),
                Ok(Ok(())) => {
                    different.push((byte, bit, field.clone()));
                    "ACCEPTED, A DIFFERENT PROOF".into()
                }
            },
        };
        eprintln!("flip bit {bit} of byte {byte} ({field}): {verdict}");
    }
    assert!(different.is_empty(), "accepted flips to a different proof: {different:?}");
}
