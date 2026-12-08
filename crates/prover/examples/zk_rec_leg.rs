//! Steps 4 and 5 of the "zk inside, plain outside" leg over a saved zk
//! Poseidon2 wrap (`zk_p2_wrap`'s output dir): the step-4 recursion proof
//! that verifies it, then the plain compact Keccak shrink over that, verified
//! natively and saved in `zshrink`'s layout for `export_fixture replay`.
//!
//!   zk_rec_leg <zk wrap dir> <out dir>
//!   zk_rec_leg --serve <spool dir>
//!
//! Step 4 is the whole zk shard verifier (`verify_zk_wrap_whole`).
//!
//! `--serve` keeps the step-4 and step-5 proving keys across blocks (they are
//! fixed by the deployment; setting each up costs about a minute): it writes
//! `serve.pid` and `serve.exe` to the spool, then proves each `<name>.job` (two
//! lines: the zk wrap dir and the out dir) it finds there, one at a time, and
//! answers `<name>.ok` or `<name>.err` (the error).  The rec leg's script
//! hands its blocks to a running server (`ZK_REC_SERVE`).
use std::path::Path;
use std::time::Instant;

use zkm_pcs::shrink::{CompactShrink, Keccak256Suite, ShrinkVerifierData};
use zkm_pcs::ZKMProverOpts;
use zkm_primitives::io::ZKMPublicValues;
use zkm_prover::shrink::zk_p2::decode_zk_p2_strict;
use zkm_prover::shrink::zk_rec::{zk_rec_step4_with, zk_rec_step5_with, ZkRecKeys};
use zkm_prover::{components::DefaultProverComponents, ZKMProver, ZKMVerifyingKey};

type Shrink = CompactShrink<Keccak256Suite>;

fn peak() -> String {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("VmHWM")).map(|l| l.split_whitespace().nth(1).unwrap_or("?").to_string()))
        .map(|kb| format!("{:.2} GiB", kb.parse::<f64>().unwrap_or(0.0) / 1048576.0))
        .unwrap_or_else(|| "n/a".into())
}

#[cfg(feature = "zk-test-hooks")]
compile_error!("zk_rec_leg is a production prover: build it without zk-test-hooks");

fn main() -> anyhow::Result<()> {
    if std::env::args().nth(1).as_deref() == Some("--build-info") {
        println!("zk-test-hooks off");
        return Ok(());
    }
    zkm_core_machine::utils::setup_logger();
    let a: Vec<String> = std::env::args().skip(1).collect();
    anyhow::ensure!(a.len() == 2, "zk_rec_leg <zk wrap dir> <out dir>, or zk_rec_leg --serve <spool dir>");
    let prover = ZKMProver::<DefaultProverComponents>::uninitialized_with(Some(true));
    let mut keys = ZkRecKeys::default();
    if a[0] == "--serve" {
        return serve(&prover, &mut keys, Path::new(&a[1]));
    }
    leg(&prover, &mut keys, Path::new(&a[0]), Path::new(&a[1]))
}

fn write_atomic(path: &Path, body: &[u8]) -> std::io::Result<()> {
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, body)?;
    std::fs::rename(&tmp, path)
}

fn serve(
    prover: &ZKMProver<DefaultProverComponents>,
    keys: &mut ZkRecKeys<DefaultProverComponents, Keccak256Suite>,
    spool: &Path,
) -> anyhow::Result<()> {
    std::fs::create_dir_all(spool)?;
    write_atomic(&spool.join("serve.exe"), std::env::current_exe()?.to_string_lossy().as_bytes())?;
    write_atomic(&spool.join("serve.pid"), std::process::id().to_string().as_bytes())?;
    eprintln!("== serving {}", spool.display());
    loop {
        let mut jobs: Vec<_> = std::fs::read_dir(spool)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "job"))
            .collect();
        jobs.sort();
        let Some(job) = jobs.into_iter().next() else {
            std::thread::sleep(std::time::Duration::from_millis(500));
            continue;
        };
        let run = job.with_extension("run");
        if std::fs::rename(&job, &run).is_err() {
            continue;
        }
        let text = std::fs::read_to_string(&run).unwrap_or_default();
        let lines: Vec<&str> = text.lines().collect();
        let result = if lines.len() == 2 {
            leg(prover, keys, Path::new(lines[0]), Path::new(lines[1]))
        } else {
            Err(anyhow::anyhow!("a job is two lines: the zk wrap dir and the out dir"))
        };
        match result {
            Ok(()) => write_atomic(&run.with_extension("ok"), b"")?,
            Err(e) => {
                eprintln!("== job {} failed: {e:#}", run.display());
                write_atomic(&run.with_extension("err"), format!("{e:#}").as_bytes())?
            }
        }
        let _ = std::fs::remove_file(&run);
    }
}

fn leg(
    prover: &ZKMProver<DefaultProverComponents>,
    keys: &mut ZkRecKeys<DefaultProverComponents, Keccak256Suite>,
    src: &Path,
    out: &Path,
) -> anyhow::Result<()> {
    std::fs::create_dir_all(out)?;
    let zk = decode_zk_p2_strict(&std::fs::read(src.join("zk_p2_wrap.bin"))?)
        .map_err(|e| anyhow::anyhow!("strict decode: {e}"))?;
    let vk: ZKMVerifyingKey = bincode::deserialize(&std::fs::read(src.join("application_vk.bin"))?)?;
    let pv: ZKMPublicValues = bincode::deserialize(&std::fs::read(src.join("public_values.bin"))?)?;
    let opts = ZKMProverOpts::default();

    let t = Instant::now();
    let step4 = zk_rec_step4_with(prover, &zk, opts, keys)?;
    let s4 = bincode::serialized_size(&step4)?;
    eprintln!("== step 4 (whole zk verifier): {:.1?}, proof {s4} bytes, peak {}", t.elapsed(), peak());
    std::fs::write(out.join("step4.bin"), bincode::serialize(&step4)?)?;

    let t = Instant::now();
    let (shrink, _program) = zk_rec_step5_with(prover, step4, opts, keys)?;
    let s5 = bincode::serialized_size(&shrink)?;
    eprintln!("== step 5 Keccak shrink: {:.1?}, proof {s5} bytes, peak {}", t.elapsed(), peak());

    let trusted = ShrinkVerifierData::from_trusted_key(shrink.vk.clone());
    prover
        .verify_shrink_with::<Shrink>(&shrink, &vk, &trusted, &pv)
        .map_err(|e| anyhow::anyhow!("native verification of the final shrink: {e:?}"))?;
    eprintln!("== final shrink verified natively against the block's key and public values");
    // Step 5 commits exactly the statement step 4 rebuilt: native's zk shrink statement.
    let statement = prover.zk_shrink_statement_for_digest(&vk, &pv.hash());
    let committed = &shrink.proof.public_values;
    anyhow::ensure!(
        committed.len() >= statement.len() && committed[..statement.len()] == statement[..]
            && committed[statement.len()..].iter().all(|x| *x == Default::default()),
        "the final shrink's public values are not native's zk shrink statement"
    );
    eprintln!("== final public values equal native zk_shrink_statement_for_digest");
    std::fs::write(out.join("shrink.bin"), bincode::serialize(&shrink)?)?;
    std::fs::write(out.join("application_vk.bin"), bincode::serialize(&vk)?)?;
    std::fs::write(out.join("public_values.bin"), bincode::serialize(&pv)?)?;
    Ok(())
}
