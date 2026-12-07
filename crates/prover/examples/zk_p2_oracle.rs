//! Native oracle for the zk Poseidon2 wrap (the twin of the Keccak `zk_oracle`):
//!
//!   zk_p2_oracle <genuine zk_p2_wrap.bin> <application_vk.bin> <public_values.bin> <candidate>...
//!
//! The trusted key is the genuine proof's own key, the statement the genuine
//! public values' digest.  Each candidate prints `ACCEPT <path>` or `REJECT
//! <path> <reason>`: `decode_zk_p2_strict` then `verify_zk_p2_for_digest`.
//! With `ZK_TLOG=1` the transcript (`TLOG O`/`TLOG W` per field element) and
//! the stage markers go to stderr; with `ZK_STAGES=<dir>` the stage inputs
//! are written there.
use zkm_core_executor::ZKMReduceProof;
use zkm_pcs::{ZkP2VerifierData, ZkPoseidon2};
use zkm_primitives::io::ZKMPublicValues;
use zkm_prover::{
    components::DefaultProverComponents, shrink::zk_p2::decode_zk_p2_strict, ZKMProver,
    ZKMVerifyingKey,
};

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    anyhow::ensure!(a.len() >= 3, "zk_p2_oracle <genuine> <application_vk.bin> <public_values.bin> <candidate>...");
    let prover = ZKMProver::<DefaultProverComponents>::uninitialized_with(Some(true));
    let genuine: ZKMReduceProof<ZkPoseidon2> =
        decode_zk_p2_strict(&std::fs::read(&a[0])?).map_err(|e| anyhow::anyhow!("genuine: {e}"))?;
    let trusted = ZkP2VerifierData::from_trusted_key(genuine.vk.clone());
    let vk: ZKMVerifyingKey = bincode::deserialize(&std::fs::read(&a[1])?)?;
    let raw = std::fs::read(&a[2])?;
    let public_values =
        bincode::deserialize::<ZKMPublicValues>(&raw).unwrap_or_else(|_| ZKMPublicValues::from(&raw));
    let digest = public_values.hash();
    println!("KEY {}", hex::encode(trusted.id()));
    println!("DIGEST {}", hex::encode(digest));
    for path in &a[3..] {
        let verdict = std::fs::read(path)
            .map_err(|e| format!("read: {e}"))
            .and_then(|bytes| decode_zk_p2_strict(&bytes).map_err(|e| format!("decode: {e}")))
            .and_then(|proof| {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    prover.verify_zk_p2_for_digest(&proof, &vk, &trusted, &digest)
                }))
                .map_err(|_| "panic".to_string())?
                .map_err(|e| format!("{e:?}").replace('\n', " "))
            });
        match verdict {
            Ok(()) => println!("ACCEPT {path}"),
            Err(why) => println!("REJECT {path} {}", why.chars().take(300).collect::<String>()),
        }
    }
    Ok(())
}
