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
    match verify(&prover, &vk, &extra) {
        Ok(()) => eprintln!("FINDING (malleability): an unknown chip name in chip_heights is accepted"),
        Err(e) => eprintln!("REJECTED unknown chip name: {}", e.chars().take(200).collect::<String>()),
    }
    // Trailing bytes after the bundle.
    let mut trailing = proof.clone();
    if let EvaluationProof::Bytes(b) = &mut trailing.shard_proofs[0].jagged_shard_proof.evaluation_proof {
        b.extend_from_slice(&[0u8; 7]);
    }
    match verify(&prover, &vk, &trailing) {
        Ok(()) => eprintln!("FINDING (malleability): trailing bytes after the bundle are accepted"),
        Err(e) => eprintln!("REJECTED trailing bytes: {}", e.chars().take(200).collect::<String>()),
    }

    // Single bit flips over the serialized proof.  An accepted flip is benign
    // only when it decodes to the same proof (the bundle compared decoded).
    let canonical = |p: &MachineProof<SC>| -> Vec<u8> {
        let mut p = p.clone();
        for s in &mut p.shard_proofs {
            if let EvaluationProof::Bytes(b) = &mut s.jagged_shard_proof.evaluation_proof {
                if let Some(x) = Bundle::from_bytes(b) {
                    *b = x.to_bytes();
                }
            }
        }
        bincode::serialize(&p).unwrap()
    };
    let bytes = bincode::serialize(&proof).unwrap();
    let reference = canonical(&proof);
    let mut rng = rand::rngs::StdRng::seed_from_u64(0xf11b);
    let (mut unparsed, mut rejected, mut same, mut panicked) = (0usize, 0usize, 0usize, Vec::new());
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
                // Accepted: only an encoding that decodes to the same proof
                // is benign.
                assert!(
                    canonical(&p) == reference,
                    "FORGERY ACCEPTED: bit {bit} of byte {at} flipped to a different accepted proof"
                );
                same += 1;
            }
        }
    }
    eprintln!(
        "{flips} bit flips over {} bytes: {unparsed} do not parse, {rejected} rejected, {same} \
         accepted as the same proof, {} verifier panics {panicked:?}",
        bytes.len(),
        panicked.len()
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
