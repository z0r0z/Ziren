//! Property tests of the step-4 statement ([`zk_statement_pinned`]) against the native statement
//! (`ZKMProver::zk_shrink_statement_for_digest`, replicated below line for line).
//!
//! - honest: for random committed-value digests and application keys, the circuit accepts the
//!   native statement and commits exactly it;
//! - every slot: changing any one of the public-value slots (all of them, several deltas each)
//!   is refused;
//! - wrong pins: a statement for another recursion root or a nonzero exit code, rebuilt so its
//!   own digest is consistent, is refused;
//! - pairs: random two-slot changes are refused.
use std::borrow::Borrow;
use std::sync::Arc;

use p3_field::PrimeCharacteristicRing;
use p3_symmetric::CryptographicHasher;
use rand::{Rng, SeedableRng};
use zkm_pcs::koala_bear_poseidon2::{KoalaBearPoseidon2, MyHash as InnerHash};
use zkm_pcs::{InnerChallenge as EF, InnerVal as F};
use zkm_recursion_compiler::config::InnerConfig;
use zkm_recursion_compiler::ir::{Builder, Felt};
use zkm_recursion_core::air::{RecursionPublicValues, RECURSIVE_PROOF_NUM_PV_ELTS};
use zkm_recursion_core::DIGEST_SIZE;

use crate::machine::zk_rec::zk_statement_pinned;

type C = InnerConfig;
const N: usize = RECURSIVE_PROOF_NUM_PV_ELTS;

fn rf(rng: &mut impl Rng) -> F {
    F::from_u32(rng.gen::<u32>() % 0x7f00_0001)
}

/// Native statement: `zk_shrink_statement_for_digest` with `exit_code`/`vk_root` as given.
fn native(cvd: &[u8; 32], vk_digest: [F; DIGEST_SIZE], vk_root: [F; DIGEST_SIZE], exit: F) -> Vec<F> {
    let zeros = [F::ZERO; N];
    let blank: &RecursionPublicValues<F> = zeros.as_slice().borrow();
    let mut pv = *blank;
    for (word, chunk) in pv.committed_value_digest.iter_mut().zip(cvd.chunks(4)) {
        for (limb, &byte) in word.0.iter_mut().zip(chunk) {
            *limb = F::from_u32(u32::from(byte));
        }
    }
    pv.zkm_vk_digest = vk_digest;
    pv.vk_root = vk_root;
    pv.exit_code = exit;
    pv.is_complete = F::ONE;
    pv.contains_execution_shard = F::ONE;
    let hash = InnerHash::new(KoalaBearPoseidon2::default().perm.clone());
    let input = pv
        .zkm_vk_digest
        .into_iter()
        .chain(pv.committed_value_digest.into_iter().flat_map(|w| w.0.into_iter()))
        .chain(std::iter::once(pv.exit_code))
        .chain(pv.vk_root)
        .collect::<Vec<_>>();
    pv.digest = hash.hash_slice(&input);
    pv.as_array().to_vec()
}

/// Runs the step-4 statement on `child` (the zk wrap's public values) under `vk_root`, and
/// asserts the committed statement equals `expect`. Ok iff every assertion holds.
fn run(child: &[F], vk_root: [F; DIGEST_SIZE], expect: &[F]) -> Result<(), String> {
    let mut b = Builder::<C>::default();
    let pv: Vec<Felt<F>> = child.iter().map(|x| b.constant(*x)).collect();
    let st = zk_statement_pinned::<C, KoalaBearPoseidon2>(&mut b, &pv, vk_root);
    for (s, e) in st.into_iter().zip(expect) {
        b.assert_felt_eq(s, *e);
    }
    let program =
        Arc::new(zkm_recursion_compiler::circuit::AsmCompiler::<C>::default().compile(b.into_operations()));
    let mut rt = zkm_recursion_core::Runtime::<F, EF, _>::new(program, KoalaBearPoseidon2::default().perm.clone());
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| rt.run())) {
        Ok(Ok(())) => Ok(()),
        Ok(Err(e)) => Err(format!("{e:?}")),
        Err(_) => Err("panic".into()),
    }
}

fn case(rng: &mut impl Rng) -> ([F; DIGEST_SIZE], Vec<F>) {
    let mut cvd = [0u8; 32];
    rng.fill(&mut cvd);
    let vk: [F; DIGEST_SIZE] = core::array::from_fn(|_| rf(rng));
    let root: [F; DIGEST_SIZE] = core::array::from_fn(|_| rf(rng));
    (root, native(&cvd, vk, root, F::ZERO))
}

#[test]
fn zk_statement_honest_and_every_slot() {
    let seeds: u64 = std::env::var("ZK_ST_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(4);
    let mut accepted = 0;
    let mut refused = 0;
    for seed in 0..seeds {
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let (root, st) = case(&mut rng);
        run(&st, root, &st).expect("honest statement refused");
        accepted += 1;
        for slot in 0..N {
            for delta in [F::ONE, F::NEG_ONE, rf(&mut rng) + F::ONE] {
                if delta == F::ZERO {
                    continue;
                }
                let mut bad = st.clone();
                bad[slot] += delta;
                // The circuit must refuse whatever it would commit.
                assert!(run(&bad, root, &st).is_err(), "seed {seed} slot {slot}: tampered child accepted");
                assert!(run(&bad, root, &bad).is_err(), "seed {seed} slot {slot}: tampered child committed");
                refused += 2;
            }
        }
        for _ in 0..64 {
            let (i, j) = (rng.gen_range(0..N), rng.gen_range(0..N));
            if i == j {
                continue;
            }
            let mut bad = st.clone();
            bad[i] += rf(&mut rng) + F::ONE;
            bad[j] += rf(&mut rng) + F::ONE;
            if bad == st {
                continue;
            }
            assert!(run(&bad, root, &bad).is_err(), "seed {seed} pair {i},{j} accepted");
            refused += 1;
        }
    }
    eprintln!("zk_statement: {accepted} honest accepted, {refused} tampered refused, {N} slots");
}

#[test]
fn zk_statement_wrong_pins_refused() {
    let mut rng = rand::rngs::StdRng::seed_from_u64(7);
    let mut cvd = [0u8; 32];
    rng.fill(&mut cvd);
    let vk: [F; DIGEST_SIZE] = core::array::from_fn(|_| rf(&mut rng));
    let root: [F; DIGEST_SIZE] = core::array::from_fn(|_| rf(&mut rng));
    // Self-consistent statements (digest recomputed) that differ only in a pinned field.
    for i in 0..DIGEST_SIZE {
        let mut other = root;
        other[i] += F::ONE;
        let st = native(&cvd, vk, other, F::ZERO);
        assert!(run(&st, root, &st).is_err(), "other recursion root limb {i} accepted");
    }
    for exit in [F::ONE, F::NEG_ONE, F::from_u32(2)] {
        let st = native(&cvd, vk, root, exit);
        assert!(run(&st, root, &st).is_err(), "exit code {exit} accepted");
    }
    // A child whose flags are not one, digest recomputed natively over the same fields.
    let st = native(&cvd, vk, root, F::ZERO);
    for flag in ["is_complete", "contains_execution_shard"] {
        let mut bad = st.clone();
        let pv: &mut RecursionPublicValues<F> = bad.as_mut_slice().borrow_mut();
        match flag {
            "is_complete" => pv.is_complete = F::ZERO,
            _ => pv.contains_execution_shard = F::ZERO,
        }
        assert!(run(&bad, root, &bad).is_err(), "{flag} = 0 accepted");
    }
}

use std::borrow::BorrowMut;
