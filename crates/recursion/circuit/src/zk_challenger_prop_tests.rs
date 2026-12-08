//! Randomized differential test of the inner duplex challenger (the transcript `verify_zk_shard`
//! threads through every stage) against the native `DuplexChallenger` it mirrors.
//!
//! Each case starts both from the same random state (sponge, partial input buffer, partial output
//! buffer: `verify_zk_shard` starts from the key's prefix state, not from zero), then runs the same
//! random script of observe(k values), sample, sample_ext, sample_bits(b) and grind/check_witness(b),
//! asserting every circuit output equals native's. Controls: a wrong grinding witness and a
//! flipped sample are refused.
use std::sync::Arc;

use p3_challenger::{CanObserve, CanSample, CanSampleBits, FieldChallenger, GrindingChallenger};
use p3_field::PrimeCharacteristicRing;
use rand::{Rng, SeedableRng};
use zkm_pcs::koala_bear_poseidon2::KoalaBearPoseidon2;
use zkm_pcs::{InnerChallenge as EF, InnerVal as F, StarkGenericConfig};
use zkm_recursion_compiler::config::InnerConfig;
use zkm_recursion_compiler::ir::{Builder, Ext, Felt};
use zkm_recursion_core::HASH_RATE;

use crate::challenger::{CanObserveVariable, CanSampleVariable, CanSampleBitsVariable, DuplexChallengerVariable, FieldChallengerVariable};

type C = InnerConfig;

fn run(b: Builder<C>) -> Result<(), String> {
    let program = Arc::new(zkm_recursion_compiler::circuit::AsmCompiler::<C>::default().compile(b.into_operations()));
    let mut rt = zkm_recursion_core::Runtime::<F, EF, _>::new(program, KoalaBearPoseidon2::default().perm.clone());
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| rt.run())) {
        Ok(Ok(())) => Ok(()),
        Ok(Err(e)) => Err(format!("{e:?}")),
        Err(_) => Err("panic".into()),
    }
}

fn rf(rng: &mut impl Rng) -> F {
    F::from_u32(rng.gen::<u32>() % 0x7f00_0001)
}

/// One case; `sabotage` 0 = honest, 1 = wrong grinding witness, 2 = one sample expected off by one.
fn case(seed: u64, sabotage: u8) -> Result<usize, String> {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut native = KoalaBearPoseidon2::default().challenger();
    let mut b = Builder::<C>::default();
    // Random start state, as the key's prefix state would be.
    let state: [F; 16] = core::array::from_fn(|_| rf(&mut rng));
    let nin = rng.gen_range(0..HASH_RATE);
    let nout = if nin == 0 { rng.gen_range(0..=HASH_RATE) } else { 0 };
    let inb: Vec<F> = (0..nin).map(|_| rf(&mut rng)).collect();
    let outb: Vec<F> = (0..nout).map(|_| rf(&mut rng)).collect();
    native.sponge_state = state;
    native.input_buffer = inb.clone();
    native.output_buffer = outb.clone();
    let mut ch = DuplexChallengerVariable::<C> {
        sponge_state: core::array::from_fn(|i| b.constant(state[i])),
        input_buffer: inb.iter().map(|&x| b.constant(x)).collect(),
        output_buffer: outb.iter().map(|&x| b.constant(x)).collect(),
    };
    let steps = rng.gen_range(5..40);
    let mut sabotaged = false;
    let mut checks = 0;
    for _ in 0..steps {
        match rng.gen_range(0..5) {
            0 => {
                for _ in 0..rng.gen_range(1..20) {
                    let x = rf(&mut rng);
                    native.observe(x);
                    let v: Felt<F> = b.constant(x);
                    CanObserveVariable::observe(&mut ch, &mut b, v);
                }
            }
            1 => {
                let mut want: F = native.sample();
                if sabotage == 2 && !sabotaged {
                    want += F::ONE;
                    sabotaged = true;
                }
                let got = CanSampleVariable::sample(&mut ch, &mut b);
                b.assert_felt_eq(got, want);
                checks += 1;
            }
            2 => {
                let want: EF = native.sample_algebra_element();
                let got = FieldChallengerVariable::sample_ext(&mut ch, &mut b);
                let w: Ext<F, EF> = b.constant(want);
                b.assert_ext_eq(got, w);
                checks += 1;
            }
            3 => {
                let bits = rng.gen_range(1..=30);
                let want = native.sample_bits(bits);
                let got = CanSampleBitsVariable::sample_bits(&mut ch, &mut b, bits);
                assert_eq!(got.len(), bits);
                for (i, g) in got.into_iter().enumerate() {
                    b.assert_felt_eq(g, F::from_u32(((want >> i) & 1) as u32));
                }
                checks += 1;
            }
            _ => {
                let bits = rng.gen_range(1..=8);
                let mut w = native.grind(bits);
                if sabotage == 1 && !sabotaged {
                    // A witness native refuses (search the next one that fails).
                    w += F::ONE;
                    while native.clone().check_witness(bits, w) {
                        w += F::ONE;
                    }
                    sabotaged = true;
                }
                let wv: Felt<F> = b.constant(w);
                FieldChallengerVariable::check_witness(&mut ch, &mut b, bits, wv);
                checks += 1;
            }
        }
    }
    if sabotage != 0 && !sabotaged {
        return Ok(usize::MAX); // the script never reached the sabotaged step
    }
    run(b).map(|_| checks)
}

#[test]
fn zk_challenger_matches_native_random_scripts() {
    let n: u64 = std::env::var("ZK_CH_CASES").ok().and_then(|s| s.parse().ok()).unwrap_or(200);
    let mut checks = 0;
    let (mut wrong_witness, mut wrong_sample) = (0, 0);
    for seed in 0..n {
        checks += case(seed, 0).unwrap_or_else(|e| panic!("seed {seed}: honest script refused: {e}"));
        match case(seed, 1) {
            Ok(usize::MAX) => {}
            Ok(_) => panic!("seed {seed}: wrong grinding witness accepted"),
            Err(_) => wrong_witness += 1,
        }
        match case(seed, 2) {
            Ok(usize::MAX) => {}
            Ok(_) => panic!("seed {seed}: wrong sample accepted"),
            Err(_) => wrong_sample += 1,
        }
    }
    eprintln!("challenger: {n} scripts, {checks} outputs equal native; refused {wrong_witness} wrong witnesses, {wrong_sample} wrong samples");
}
