//! The zk wrap of a saved compress proof over Poseidon2-KoalaBear, proved
//! and checked by its native verifier, with its size, chip heights, time and
//! peak memory.
//!
//!   cargo run --release -p zkm-prover --features zk --example zk_p2_wrap -- \
//!       <proof.bin> <program.elf> <public_values.bin> <out dir>
//!   zk_p2_wrap --build-info   (prints `zk-test-hooks off`; the build fails with that feature on)
//!
//! The proof is decoded again with the strict decoder and verified with
//! `verify_zk_p2_for_digest` against the committed-value digest; a trailing
//! byte, and a flipped bit in each part of the shard proof, must be refused.
//! Peak memory is the process's `VmHWM` (Linux), printed after each phase.
use std::path::Path;
use std::time::Instant;

use zkm_core_executor::ZKMReduceProof;
use zkm_pcs::shard_level::shard_proof::EvaluationProof;
use zkm_pcs::{MachineProver, ZKMProverOpts, ZkP2VerifierData, ZkPoseidon2};
use zkm_primitives::io::ZKMPublicValues;
use zkm_prover::shrink::zk_p2::{
    decode_zk_p2_strict, zk_p2_prove_record, zk_p2_prover, zk_p2_record,
};
use zkm_prover::{components::DefaultProverComponents, CompressedSC, ZKMProver};

#[cfg(feature = "zk-test-hooks")]
compile_error!("zk_p2_wrap is a production prover: build it without zk-test-hooks");

fn peak() -> String {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("VmHWM")).map(|l| l.split_whitespace().nth(1).unwrap_or("?").to_string()))
        .map(|kb| format!("{:.2} GiB", kb.parse::<f64>().unwrap_or(0.0) / 1048576.0))
        .unwrap_or_else(|| "n/a".into())
}

fn main() -> anyhow::Result<()> {
    if std::env::args().nth(1).as_deref() == Some("--build-info") {
        println!("zk-test-hooks off");
        return Ok(());
    }
    zkm_core_machine::utils::setup_logger();
    let a: Vec<String> = std::env::args().skip(1).collect();
    anyhow::ensure!(a.len() == 4, "zk_p2_wrap <proof.bin> <program.elf> <public_values.bin> <out dir>");
    let out = Path::new(&a[3]);
    std::fs::create_dir_all(out)?;
    let t = Instant::now();
    let prover = ZKMProver::<DefaultProverComponents>::uninitialized_with(Some(true));
    let bytes = std::fs::read(&a[0])?;
    let tag = u32::from_le_bytes(bytes[..4].try_into()?);
    let compressed: ZKMReduceProof<CompressedSC> = match tag {
        1 => bincode::deserialize(&bytes[4..])?,
        _ => bincode::deserialize(&bytes)?,
    };
    let (_, _, _, vk) = prover.setup(&std::fs::read(&a[1])?);
    let raw = std::fs::read(&a[2])?;
    let public_values = bincode::deserialize::<ZKMPublicValues>(&raw)
        .unwrap_or_else(|_| ZKMPublicValues::from(&raw));
    let digest = public_values.hash();
    eprintln!("== setup done in {:.1?}; peak {}", t.elapsed(), peak());

    let t0 = Instant::now();
    let (program, record) = zk_p2_record(&prover, compressed)?;
    eprintln!(
        "== wrap program: total memory {}, executed in {:.1?}; peak {}",
        program.total_memory,
        t0.elapsed(),
        peak()
    );
    let zk_prover = zk_p2_prover();
    let t1 = Instant::now();
    let (pk, zk_vk) = zk_prover.setup(&program);
    eprintln!("== zk Poseidon2 key setup in {:.1?}; peak {}", t1.elapsed(), peak());
    let t2 = Instant::now();
    let zk = zk_p2_prove_record(&zk_prover, &pk, &zk_vk, record, ZKMProverOpts::default())?;
    let prove_time = t2.elapsed();
    eprintln!("== zk Poseidon2 wrap proved (and verified once) in {:.1?}; peak {}", prove_time, peak());
    drop(pk);

    let trusted = ZkP2VerifierData::from_trusted_key(zk_vk.clone());
    let zk_bytes = bincode::serialize(&zk)?;
    let key_bytes = bincode::serialized_size(&zk.vk)?;
    let shard_bytes = bincode::serialized_size(&zk.proof)?;
    let j = &zk.proof.jagged_shard_proof;
    let opening = match &j.evaluation_proof {
        EvaluationProof::Bytes(b) => b.len(),
        _ => anyhow::bail!("a zk wrap opens to bytes"),
    };
    eprintln!(
        "== size: {} bytes in all (bincode): key {key_bytes}, shard proof {shard_bytes} \
         (public values {}, LogUp-GKR {}, zerocheck {}, openings {}, chip heights {}, opening {opening})",
        zk_bytes.len(),
        (bincode::serialized_size(&zk.proof.public_values)?),
        (bincode::serialized_size(&j.logup_gkr_proof)?),
        (bincode::serialized_size(&j.zerocheck_proof)?),
        (bincode::serialized_size(&j.opened_values)?),
        (bincode::serialized_size(&j.chip_heights)?),
    );
    let random_rows = zkm_pcs::shard_level::zk::zk_random_rows::<
        zkm_pcs::Val<ZkPoseidon2>,
        zkm_pcs::Challenge<ZkPoseidon2>,
    >();
    eprintln!("== chip heights ({} chips; committed heights include {random_rows} random rows on a chip with main columns):", j.chip_heights.len());
    for (chip, h) in &j.chip_heights {
        let width = zk.vk.chip_information.iter().find(|c| &c.0 == chip).map(|c| c.2 .0);
        eprintln!("==   {chip}: {h}{}", width.map(|w| format!(" (preprocessed width {w})")).unwrap_or_default());
    }
    if let Ok(b) = zkm_pcs::jagged_pcs::jagged::JaggedPcsProofGeneric::<
        zkm_pcs::jagged_pcs::JaggedMmcs,
    >::from_bytes(match &j.evaluation_proof {
        EvaluationProof::Bytes(b) => b,
        _ => unreachable!(),
    })
    .ok_or(())
    {
        let w = &b.whir_proof.whir_proof;
        eprintln!(
            "== opening: area {}, {} stripes, {} WHIR oracles after the first, final vector {} entries",
            b.commit.area,
            b.whir_proof.batch_evaluations[0].len(),
            w.round_commitments.len(),
            w.final_poly.len()
        );
        for (r, o) in w.round_query_openings.iter().enumerate() {
            eprintln!(
                "==   queries of oracle {r}: {} queries, {} bytes",
                o.leaves.len(),
                bincode::serialized_size(o).unwrap_or(0)
            );
        }
    }

    let t3 = Instant::now();
    let again = decode_zk_p2_strict(&zk_bytes).map_err(|e| anyhow::anyhow!("strict decode: {e}"))?;
    prover
        .verify_zk_p2_for_digest(&again, &vk, &trusted, &digest)
        .map_err(|e| anyhow::anyhow!("zk wrap after the strict decode: {e:?}"))?;
    let verify_time = t3.elapsed();
    eprintln!("== strict decode + verify_zk_p2_for_digest passed in {verify_time:.1?}");
    eprintln!("== zk Poseidon2 key id {}", hex::encode(trusted.id()));

    let mut longer = zk_bytes.clone();
    longer.push(0);
    anyhow::ensure!(decode_zk_p2_strict(&longer).is_err(), "the strict decoder took a trailing byte");
    let mut wrong = digest;
    wrong[0] ^= 1;
    anyhow::ensure!(
        prover.verify_zk_p2_for_digest(&again, &vk, &trusted, &wrong).is_err(),
        "another committed digest was accepted"
    );
    // One flipped bit in the middle of each part of the shard proof.
    let key_len = key_bytes as usize;
    let mut flips = Vec::new();
    let parts: Vec<(&str, u64)> = vec![
        ("public values", bincode::serialized_size(&zk.proof.public_values)?),
        ("rest of the shard", shard_bytes - bincode::serialized_size(&zk.proof.public_values)?),
    ];
    let mut at = key_len;
    for (name, len) in &parts {
        flips.push((*name, at + (*len as usize) / 2));
        at += *len as usize;
    }
    let opening_bytes = match &zk.proof.jagged_shard_proof.evaluation_proof {
        EvaluationProof::Bytes(b) => b.clone(),
        _ => unreachable!(),
    };
    let opening_at = zk_bytes
        .windows(opening_bytes.len())
        .position(|w| w == opening_bytes.as_slice())
        .ok_or_else(|| anyhow::anyhow!("the opening's bytes are not in the encoding"))?;
    for k in [1usize, 4, 16, 64] {
        flips.push(("opening", opening_at + opening * k / 97));
    }
    let mut accepted = Vec::new();
    for (name, byte) in flips {
        if byte >= zk_bytes.len() {
            continue;
        }
        let mut b = zk_bytes.clone();
        b[byte] ^= 1;
        let verdict = match decode_zk_p2_strict(&b) {
            Err(e) => format!("refused by the decoder ({e})"),
            Ok(p) => match prover.verify_zk_p2_for_digest(&p, &vk, &trusted, &digest) {
                Err(e) => format!("rejected ({})", format!("{e:?}").chars().take(100).collect::<String>()),
                Ok(()) => {
                    accepted.push(byte);
                    "ACCEPTED".into()
                }
            },
        };
        eprintln!("== flip bit 0 of byte {byte} ({name}): {verdict}");
    }
    anyhow::ensure!(accepted.is_empty(), "accepted bit flips at {accepted:?}");
    eprintln!("== trailing byte, wrong digest and every bit flip refused");

    std::fs::write(out.join("zk_p2_wrap.bin"), &zk_bytes)?;
    std::fs::write(out.join("application_vk.bin"), bincode::serialize(&vk)?)?;
    std::fs::write(out.join("public_values.bin"), bincode::serialize(&public_values)?)?;
    eprintln!(
        "== SUMMARY proof {} bytes, opening {opening} bytes, prove {:.1?}, verify {:.1?}, peak {}, total {:.1?}",
        zk_bytes.len(),
        prove_time,
        verify_time,
        peak(),
        t.elapsed()
    );
    Ok(())
}
