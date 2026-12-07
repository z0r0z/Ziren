//! The recursion circuit's hiding WHIR opening on a real zk Poseidon2 wrap:
//!
//!   zk_p2_whir_circuit <zk_p2_wrap.bin> <application_vk.bin> <public_values.bin> [threads]
//!
//! Verifies the proof natively with the WHIR capture armed, then runs the opening natively and in the
//! circuit (from the captured transcript), then every mutant: each must be refused by both.
use rayon::prelude::*;
use zkm_core_executor::ZKMReduceProof;
use zkm_pcs::{ZkP2VerifierData, ZkPoseidon2};
use zkm_primitives::io::ZKMPublicValues;
use zkm_prover::{
    components::DefaultProverComponents, shrink::zk_p2::decode_zk_p2_strict, ZKMProver,
    ZKMVerifyingKey,
};
use zkm_recursion_circuit::zk_whir_replay::{circuit, mutants, native, Capture};

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    anyhow::ensure!(a.len() >= 3, "zk_p2_whir_circuit <proof> <application_vk.bin> <public_values.bin> [threads]");
    let prover = ZKMProver::<DefaultProverComponents>::uninitialized_with(Some(true));
    let proof: ZKMReduceProof<ZkPoseidon2> =
        decode_zk_p2_strict(&std::fs::read(&a[0])?).map_err(|e| anyhow::anyhow!("decode: {e}"))?;
    let trusted = ZkP2VerifierData::from_trusted_key(proof.vk.clone());
    let vk: ZKMVerifyingKey = bincode::deserialize(&std::fs::read(&a[1])?)?;
    let raw = std::fs::read(&a[2])?;
    let pv = bincode::deserialize::<ZKMPublicValues>(&raw).unwrap_or_else(|_| ZKMPublicValues::from(&raw));
    zkm_pcs::jagged_zk::zk_whir_capture_arm();
    prover
        .verify_zk_p2_for_digest(&proof, &vk, &trusted, &pv.hash())
        .map_err(|e| anyhow::anyhow!("native verify: {e:?}"))?;
    let cap = zkm_pcs::jagged_zk::zk_whir_capture_take()
        .ok_or_else(|| anyhow::anyhow!("no WHIR opening captured"))?
        .downcast::<Capture>()
        .map_err(|_| anyhow::anyhow!("captured opening of another ring"))?;
    let w = &cap.proof.whir_proof;
    println!(
        "opening: lsh {} areas {:?} point {} claims {} weights {} rounds {} leaves {:?} final {}",
        cap.log_stacking_height,
        cap.areas,
        cap.point.len(),
        cap.shard_claims.len(),
        cap.shard_claims.iter().map(|c| c.weights.len()).sum::<usize>(),
        w.round_query_openings.len(),
        w.round_query_openings.iter().map(|o| o.leaves.len()).collect::<Vec<_>>(),
        w.final_poly.len()
    );
    let t = std::time::Instant::now();
    let nat = native(&cap);
    let cir = circuit(&cap);
    println!("honest: native {nat} circuit {cir} ({:.1}s)", t.elapsed().as_secs_f64());
    anyhow::ensure!(nat && cir, "the honest opening must pass both");
    let threads: usize = a.get(3).map(|s| s.parse()).transpose()?.unwrap_or(8);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;
    let cases = mutants(&cap);
    let n = cases.len();
    let bad: Vec<String> = pool.install(|| {
        cases
            .par_iter()
            .filter_map(|(name, m)| {
                let (nat, cir) = (native(m), circuit(m));
                (nat || cir).then(|| format!("{name}: native {nat} circuit {cir}"))
            })
            .collect()
    });
    println!("mutants: {n}, accepted by either: {}", bad.len());
    for b in &bad {
        println!("  {b}");
    }
    anyhow::ensure!(bad.is_empty(), "some mutant was accepted");
    println!("PASS");
    Ok(())
}
