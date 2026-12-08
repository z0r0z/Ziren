//! Differential test of the circuit constraint folder against the native one (`eval_constraints_jagged` vs `eval_constraints_shard_host`), every shrink chip, three seeds, with controls.
use std::sync::Arc;
use p3_air::BaseAir;

use p3_field::{BasedVectorSpace, PrimeCharacteristicRing};
use rand::{Rng, SeedableRng};
use zkm_pcs::koala_bear_poseidon2::KoalaBearPoseidon2;
use zkm_pcs::shard_level::constraint_folder::eval_constraints_shard_host;
use zkm_pcs::{AirOpenedValues, ChipOpenedValues, InnerChallenge as EF, InnerVal as F, MachineAir};
use zkm_recursion_compiler::config::InnerConfig;
use zkm_recursion_compiler::ir::{Builder, Ext, Felt};
use zkm_recursion_core::machine::RecursionAir;

use crate::chip_opened_values::{JaggedAirOpenedValues, JaggedChipOpenedValues};
use crate::zerocheck::ShardZerocheckVerifier;

type C = InnerConfig;
type SC = KoalaBearPoseidon2;
type A = RecursionAir<F, 3>;

fn rf(rng: &mut impl Rng) -> F {
    F::from_u32(rng.gen::<u32>() % 0x7f00_0001)
}
fn re(rng: &mut impl Rng) -> EF {
    EF::from_basis_coefficients_iter((0..<EF as BasedVectorSpace<F>>::DIMENSION).map(|_| rf(rng))).unwrap()
}

/// Runs the program; Ok iff every assertion holds.
fn run(builder: Builder<C>) -> Result<(), String> {
    let program = Arc::new(
        zkm_recursion_compiler::circuit::AsmCompiler::<C>::default().compile(builder.into_operations()),
    );
    let mut rt =
        zkm_recursion_core::Runtime::<F, EF, _>::new(program, SC::default().perm.clone());
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| rt.run())) {
        Ok(Ok(())) => Ok(()),
        Ok(Err(e)) => Err(format!("{e:?}")),
        Err(_) => Err("panic".into()),
    }
}

fn check(chip_idx: usize, seed: u64, offset: EF) -> Result<(), String> {
    let machine = A::shrink_machine(SC::default());
    let chip = &machine.chips()[chip_idx];
    let num_pv = machine.num_pv_elts();
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let main: Vec<EF> = (0..chip.width()).map(|_| re(&mut rng)).collect();
    let prep: Vec<EF> = (0..chip.preprocessed_width()).map(|_| re(&mut rng)).collect();
    let pv: Vec<F> = (0..num_pv).map(|_| rf(&mut rng)).collect();
    let alpha = re(&mut rng);
    let host_open = ChipOpenedValues {
        preprocessed: AirOpenedValues { local: prep.clone(), next: vec![] },
        main: AirOpenedValues { local: main.clone(), next: vec![] },
        permutation: AirOpenedValues { local: vec![], next: vec![] },
        quotient: vec![],
        local_cumulative_sum: EF::ZERO,
        log_degree: 0,
    };
    let host = eval_constraints_shard_host::<F, EF, A>(chip, &host_open, alpha, &pv);

    let mut b = Builder::<C>::default();
    let ce = |b: &mut Builder<C>, x: &EF| -> Ext<F, EF> { b.constant(*x) };
    let open = JaggedChipOpenedValues {
        preprocessed: JaggedAirOpenedValues { local: prep.iter().map(|x| ce(&mut b, x)).collect() },
        main: JaggedAirOpenedValues { local: main.iter().map(|x| ce(&mut b, x)).collect() },
        degree: vec![],
        local_cumulative_sum: b.constant(EF::ZERO),
    };
    let pvv: Vec<Felt<F>> = pv.iter().map(|x| b.constant(*x)).collect();
    let alpha_v: Ext<F, EF> = b.constant(alpha);
    let got = ShardZerocheckVerifier::<C, SC, A>::eval_constraints_jagged(&mut b, chip, &open, alpha_v, &pvv);
    let want: Ext<F, EF> = b.constant(host + offset);
    b.assert_ext_eq(got, want);
    run(b)
}

#[test]
fn review3_folder_matches_native_on_every_shrink_chip() {
    let machine = A::shrink_machine(SC::default());
    let n = machine.chips().len();
    for i in 0..n {
        let name = machine.chips()[i].name();
        for seed in 0..3u64 {
            check(i, 1000 * i as u64 + seed, EF::ZERO).unwrap_or_else(|e| panic!("{name} seed {seed}: {e}"));
            // negative control: the assertion is live
            assert!(check(i, 1000 * i as u64 + seed, EF::ONE).is_err(), "{name}: control did not fail");
        }
        eprintln!("REVIEW3 OK {name} main={} prep={}", machine.chips()[i].width(), machine.chips()[i].preprocessed_width());
    }
}
