//! The whole-proof recursion circuit of the zk Poseidon2 wrap verifier, on proof files:
//!
//!   zk_rec_whole <reference zk_p2_wrap.bin> <application_vk.bin> <public_values.bin> [--native] [--threads N]
//!                [--list FILE] <candidate>...
//!
//! The trusted key is the reference proof's own key (as `zk_p2_oracle`); the program is built once from that key and
//! the reference proof's heights (see `zkm_recursion_circuit::zk_shard`), and the statement it must commit is the
//! native `zk_shrink_statement_for_digest` of the application key and the public values' digest. Each candidate is
//! decoded (`decode_zk_p2_strict`), admitted (its witness written) and executed in the recursion runtime:
//! `ACCEPT <path>` or `REFUSE <path> <stage>: <reason>`. With `--native` the native verdict is printed alongside and
//! every disagreement is flagged `DISAGREE`.
use std::sync::Arc;

use rayon::prelude::*;
use zkm_core_executor::ZKMReduceProof;
use zkm_pcs::{MachineProver, ZkP2VerifierData, ZkPoseidon2};
use zkm_primitives::io::ZKMPublicValues;
use zkm_prover::{
    components::DefaultProverComponents,
    shrink::zk_p2::{decode_zk_p2_strict, zk_p2_prover},
    ZKMProver, ZKMVerifyingKey,
};
use zkm_recursion_circuit::machine::zk_rec::verify_zk_wrap_whole;
use zkm_recursion_circuit::witness::{WitnessBlock, Witnessable};
use zkm_recursion_circuit::zk_shard::{ZkShardKey, ZkShardValues};
use zkm_recursion_compiler::config::InnerConfig;
use zkm_recursion_compiler::ir::Builder;

type F = zkm_pcs::InnerVal;
type EF = zkm_pcs::InnerChallenge;
type HP = zkm_pcs::koala_bear_poseidon2::KoalaBearPoseidon2;

fn panic_msg(e: &Box<dyn std::any::Any + Send>) -> String {
    e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default()
}

fn values(proof: &ZKMReduceProof<ZkPoseidon2>) -> Result<ZkShardValues, String> {
    ZkShardValues::from_proof(
        &proof.proof.public_values,
        proof.proof.global_chain_lane,
        &proof.proof.jagged_shard_proof,
    )
}

fn main() -> anyhow::Result<()> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut native = false;
    let mut threads = 8usize;
    let mut cands: Vec<String> = Vec::new();
    let mut fixed: Vec<String> = Vec::new();
    while !args.is_empty() {
        let a = args.remove(0);
        match a.as_str() {
            "--native" => native = true,
            "--threads" => threads = args.remove(0).parse()?,
            "--list" => {
                let l = std::fs::read_to_string(args.remove(0))?;
                cands.extend(l.lines().filter(|x| !x.trim().is_empty()).map(|x| x.trim().to_string()));
            }
            _ if fixed.len() < 3 => fixed.push(a),
            _ => cands.push(a),
        }
    }
    anyhow::ensure!(fixed.len() == 3, "zk_rec_whole <reference> <application_vk.bin> <public_values.bin> ...");
    let prover = ZKMProver::<DefaultProverComponents>::uninitialized_with(Some(true));
    let reference = decode_zk_p2_strict(&std::fs::read(&fixed[0])?).map_err(|e| anyhow::anyhow!("reference: {e}"))?;
    let trusted = ZkP2VerifierData::from_trusted_key(reference.vk.clone());
    let app_vk: ZKMVerifyingKey = bincode::deserialize(&std::fs::read(&fixed[1])?)?;
    let raw = std::fs::read(&fixed[2])?;
    let pv = bincode::deserialize::<ZKMPublicValues>(&raw).unwrap_or_else(|_| ZKMPublicValues::from(&raw));
    let digest = pv.hash();
    let statement = prover.zk_shrink_statement_for_digest(&app_vk, &digest);

    // ---- the program, once
    let t = std::time::Instant::now();
    let zk = zk_p2_prover();
    let machine = zk.machine();
    let key = ZkShardKey::new(
        trusted.vk(),
        values(&reference).map_err(|e| anyhow::anyhow!("reference: {e}"))?,
        machine.max_log_row_count(),
        machine.num_pv_elts(),
        machine.has_public_value_buses(),
    )
    .map_err(|e| anyhow::anyhow!("key: {e}"))?;
    let mut builder = Builder::<InnerConfig>::default();
    let vars = key.template.read(&mut builder);
    let out = verify_zk_wrap_whole::<HP>(&mut builder, &key, &vars, prover.recursion_vk_root);
    // The outer verifier's statement check: the committed statement is the one for this key and digest.
    assert_eq!(vars.public_values.len(), statement.len(), "statement length");
    for (v, s) in vars.public_values.iter().zip(&statement) {
        builder.assert_felt_eq(*v, *s);
    }
    drop(out);
    let ops = builder.into_operations();
    let program =
        Arc::new(zkm_recursion_compiler::circuit::AsmCompiler::<InnerConfig>::default().compile(ops));
    println!(
        "KEY {} chips {} heights {:?} areas {:?} memory {}, built in {:.1}s",
        hex::encode(trusted.id()),
        key.chip_idx.len(),
        key.heights,
        key.round_areas,
        program.total_memory,
        t.elapsed().as_secs_f64()
    );

    let run = |path: &str| -> Result<(), String> {
        let bytes = std::fs::read(path).map_err(|e| format!("read: {e}"))?;
        let proof = decode_zk_p2_strict(&bytes).map_err(|e| format!("decode: {e}"))?;
        // The program has the key baked in and never reads the proof's; the proof's must be it.
        if zkm_pcs::zk_p2_key_digest(&proof.vk) != *trusted.id() {
            return Err("decode: the proof's key is not the trusted key".into());
        }
        let v = values(&proof).map_err(|e| format!("admit: {e}"))?;
        key.admit(&v).map_err(|e| format!("admit: {e}"))?;
        let mut ws: Vec<WitnessBlock<InnerConfig>> = Vec::new();
        Witnessable::<InnerConfig>::write(&v, &mut ws);
        let mut runtime = zkm_recursion_core::Runtime::<F, EF, _>::new(program.clone(), HP::default().perm.clone());
        runtime.witness_stream.extend(ws);
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| runtime.run()))
            .map_err(|e| format!("circuit: {}", panic_msg(&e)))?
            .map_err(|e| format!("circuit: {e:?}"))
    };
    let nat = |path: &str| -> Result<(), String> {
        let proof = decode_zk_p2_strict(&std::fs::read(path).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            prover.verify_zk_p2_for_digest(&proof, &app_vk, &trusted, &digest)
        }))
        .map_err(|_| "panic".to_string())?
        .map_err(|e| format!("{e:?}"))
    };
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;
    let lines: Vec<String> = pool.install(|| {
        cands
            .par_iter()
            .map(|path| {
                let c = run(path);
                let mut line = match &c {
                    Ok(()) => format!("ACCEPT {path}"),
                    Err(e) => format!("REFUSE {path} {}", e.chars().take(200).collect::<String>().replace('\n', " ")),
                };
                if native {
                    let n = nat(path);
                    line = format!(
                        "{}{line} native={}",
                        if n.is_ok() == c.is_ok() { "" } else { "DISAGREE " },
                        if n.is_ok() { "ACCEPT" } else { "REJECT" }
                    );
                }
                println!("{line}");
                line
            })
            .collect()
    });
    let acc = lines.iter().filter(|l| l.trim_start_matches("DISAGREE ").starts_with("ACCEPT")).count();
    let dis = lines.iter().filter(|l| l.starts_with("DISAGREE")).count();
    println!("TOTAL {} accept {acc} refuse {} disagree {dis}", lines.len(), lines.len() - acc);
    Ok(())
}
