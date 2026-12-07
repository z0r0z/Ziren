//! The zk compact shrink of a saved compressed proof, checked by its native
//! verifier, beside main's compact shrink of the same proof (whose bytes are
//! compared with a reference shrink when one is given).
//!
//!   cargo run --release -p zkm-prover --features zk --example zk_shrink -- \
//!       <proof.bin> <program.elf> <public_values.bin> <out dir> [reference shrink.bin]
//!
//! `--pv <program.elf> <n> <dir of an earlier run>` proves another statement
//! (the program on input `n`: core, compress, zk shrink, each saved in that
//! directory and reused when present) and checks it against the earlier run's
//! zk shrink: the same zk shrink key, both proofs accepted under it, every
//! public value outside the statement equal (and zero) and the statement's own
//! slots different.  The second statement's committed-value digest is the one
//! its compress root carries (`verify_zk_shrink_for_digest`), so a program
//! whose entrypoint hashes its public values differently is still checked.
//!
//! `--inspect <proof.bin>` prints where the bytes of a saved zk shrink go.
use std::path::Path;
use std::time::Instant;

use zkm_core_executor::ZKMReduceProof;
use zkm_pcs::shrink::{Keccak256Suite, ShrinkVerifierData, ZkShrinkVerifierData};
use zkm_pcs::ZKMProverOpts;
use zkm_primitives::io::ZKMPublicValues;
use zkm_prover::{components::DefaultProverComponents, CompactShrink, CompressedSC, ZKMProver};

type Plain = CompactShrink<Keccak256Suite>;
type Zk = zkm_pcs::ZkCompactShrink<Keccak256Suite>;

fn main() -> anyhow::Result<()> {
    zkm_core_machine::utils::setup_logger();
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.first().map(String::as_str) == Some("--pv") {
        return second_statement(&a[1..]);
    }
    if a.first().map(String::as_str) == Some("--inspect") {
        return inspect(&a[1..]);
    }
    anyhow::ensure!(a.len() >= 4, "zk_shrink <proof.bin> <program.elf> <public_values.bin> <out dir> [reference shrink.bin]");
    let out = Path::new(&a[3]);
    std::fs::create_dir_all(out)?;
    let skip_plain = std::env::var_os("ZK_SHRINK_SKIP_PLAIN").is_some();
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
    eprintln!("== setup done in {:.1?}", t.elapsed());

    if !skip_plain {
        let t0 = Instant::now();
        let plain = prover.shrink_with::<Plain>(compressed.clone(), ZKMProverOpts::default())?;
        let plain_time = t0.elapsed();
        let trusted = ShrinkVerifierData::from_trusted_key(plain.vk.clone());
        prover
            .verify_shrink_with::<Plain>(&plain, &vk, &trusted, &public_values)
            .map_err(|e| anyhow::anyhow!("plain shrink: {e:?}"))?;
        let plain_bytes = bincode::serialize(&plain)?;
        eprintln!(
            "== plain compact shrink: {:.1?}, {} bytes (bincode), native verification passed",
            plain_time,
            plain_bytes.len()
        );
        if let Some(reference) = a.get(4) {
            let reference = std::fs::read(reference)?;
            // The key's `chip_ordering` is a `HashMap`, serialized in the
            // process's random iteration order; compare it as a map and every
            // other byte as is.
            let canonical = |p: &ZKMReduceProof<Plain>| -> anyhow::Result<Vec<u8>> {
                let ordering: std::collections::BTreeMap<_, _> = p.vk.chip_ordering.iter().collect();
                Ok(bincode::serialize(&(
                    &p.vk.commit,
                    &p.vk.pc_start,
                    &p.vk.chip_information,
                    ordering,
                    &p.proof,
                ))?)
            };
            let decoded: ZKMReduceProof<Plain> = bincode::deserialize(&reference)?;
            eprintln!(
                "== plain compact shrink vs the reference: raw bytes identical {}, identical up to \
                 the key's chip-ordering map order {} ({} vs {} bytes)",
                reference == plain_bytes,
                canonical(&decoded)? == canonical(&plain)?,
                plain_bytes.len(),
                reference.len()
            );
        }
        std::fs::write(out.join("plain_shrink.bin"), &plain_bytes)?;
    }

    if std::env::var_os("ZK_SHRINK_SKIP_ZK").is_some() {
        return Ok(());
    }
    let t1 = Instant::now();
    let zk = prover.shrink_with::<Zk>(compressed, ZKMProverOpts::default())?;
    let zk_time = t1.elapsed();
    let trusted = ZkShrinkVerifierData::from_trusted_key(zk.vk.clone());
    let t2 = Instant::now();
    prover
        .verify_zk_shrink_with::<Keccak256Suite>(&zk, &vk, &trusted, &public_values)
        .map_err(|e| anyhow::anyhow!("zk shrink: {e:?}"))?;
    let verify_time = t2.elapsed();
    let zk_bytes = bincode::serialize(&zk)?;
    let opening = match &zk.proof.jagged_shard_proof.evaluation_proof {
        zkm_pcs::shard_level::shard_proof::EvaluationProof::Bytes(b) => b.len(),
        _ => 0,
    };
    eprintln!(
        "== zk compact shrink: {:.1?}, {} bytes (bincode; opening {} bytes), native zk verification passed in {:.1?}",
        zk_time,
        zk_bytes.len(),
        opening,
        verify_time
    );
    eprintln!("== zk shrink key id {}", hex::encode(trusted.id()));
    {
        use zkm_prover::shrink::zk::decode_zk_shrink_strict;
        let t3 = Instant::now();
        let again = decode_zk_shrink_strict::<Keccak256Suite>(&zk_bytes)
            .map_err(|e| anyhow::anyhow!("strict decode: {e}"))?;
        prover
            .verify_zk_shrink_with::<Keccak256Suite>(&again, &vk, &trusted, &public_values)
            .map_err(|e| anyhow::anyhow!("zk shrink after the strict decode: {e:?}"))?;
        let mut longer = zk_bytes.clone();
        longer.push(0);
        anyhow::ensure!(
            decode_zk_shrink_strict::<Keccak256Suite>(&longer).is_err(),
            "the strict decoder took a trailing byte"
        );
        eprintln!(
            "== strict decode + native zk verification passed in {:.1?}; a trailing byte is refused",
            t3.elapsed()
        );
    }
    std::fs::write(out.join("zk_shrink.bin"), &zk_bytes)?;
    std::fs::write(out.join("application_vk.bin"), bincode::serialize(&vk)?)?;
    std::fs::write(out.join("public_values.bin"), bincode::serialize(&public_values)?)?;
    eprintln!("== saved to {} ({:.1?} in all)", out.display(), t.elapsed());
    Ok(())
}

/// See the module documentation (`--pv`).
fn second_statement(a: &[String]) -> anyhow::Result<()> {
    use std::borrow::Borrow;
    use p3_field::PrimeField32;
    use p3_koala_bear::KoalaBear;
    use zkm_recursion_core::air::{RecursionPublicValues, RECURSION_PUBLIC_VALUES_COL_MAP as COL};
    anyhow::ensure!(a.len() == 3, "zk_shrink --pv <program.elf> <n> <dir of an earlier run>");
    let earlier = Path::new(&a[2]);
    let n: u32 = a[1].parse()?;
    let prover = ZKMProver::<DefaultProverComponents>::uninitialized_with(Some(true));
    let opts = ZKMProverOpts::default();
    let (_, pk_d, program, vk) = prover.setup(&std::fs::read(&a[0])?);
    let saved = earlier.join(format!("second_compressed_{n}.bin"));
    let (compressed, public_values): (ZKMReduceProof<CompressedSC>, ZKMPublicValues) =
        if saved.exists() {
            bincode::deserialize(&std::fs::read(&saved)?)?
        } else {
            let mut stdin = zkm_core_machine::io::ZKMStdin::new();
            stdin.write(&n);
            let t0 = Instant::now();
            let core = prover.prove_core(
                &pk_d,
                program,
                &stdin,
                opts,
                zkm_core_executor::ZKMContext::default(),
            )?;
            let public_values = core.public_values.clone();
            let compressed = prover.compress(&vk, core, vec![], opts)?;
            eprintln!("== second statement: core + compress in {:.1?}", t0.elapsed());
            std::fs::write(&saved, bincode::serialize(&(&compressed, &public_values))?)?;
            (compressed, public_values)
        };
    let root: &RecursionPublicValues<KoalaBear> = compressed.proof.public_values.as_slice().borrow();
    eprintln!(
        "== second statement root: exit code {}, complete {}, execution shard {}",
        root.exit_code, root.is_complete, root.contains_execution_shard
    );
    let mut digest = [0u8; 32];
    let limbs = root.committed_value_digest.iter().flat_map(|w| w.0);
    for (byte, limb) in digest.iter_mut().zip(limbs) {
        let value = limb.as_canonical_u32();
        anyhow::ensure!(value < 256, "a committed digest limb is not a byte");
        *byte = value as u8;
    }
    eprintln!(
        "== second statement committed digest {} (SHA-256 of its public values {}: equal {})",
        hex::encode(digest),
        hex::encode(public_values.hash()),
        digest == public_values.hash()
    );
    let saved_zk = earlier.join(format!("zk_shrink_second_{n}.bin"));
    let zk: ZKMReduceProof<Zk> = if saved_zk.exists() {
        eprintln!("== second statement: zk compact shrink loaded from {}", saved_zk.display());
        bincode::deserialize(&std::fs::read(&saved_zk)?)?
    } else {
        let t1 = Instant::now();
        let zk = prover.shrink_with::<Zk>(compressed, opts)?;
        eprintln!("== second statement: zk compact shrink in {:.1?}", t1.elapsed());
        std::fs::write(&saved_zk, bincode::serialize(&zk)?)?;
        zk
    };
    let trusted = ZkShrinkVerifierData::from_trusted_key(zk.vk.clone());
    let other: ZKMReduceProof<Zk> = bincode::deserialize(&std::fs::read(earlier.join("zk_shrink.bin"))?)?;
    eprintln!(
        "== zk shrink key ids: second {}, earlier {}",
        hex::encode(trusted.id()),
        hex::encode(zkm_pcs::shrink::zk_shrink_key_digest(&other.vk))
    );
    let expected = prover.zk_shrink_statement_for_digest(&vk, &digest);
    for (i, (got, want)) in zk.proof.public_values.iter().zip(&expected).enumerate() {
        if got != want {
            eprintln!("== slot {i} ({}): proof {got}, statement {want}", slot_name(i));
        }
    }
    let t2 = Instant::now();
    prover
        .verify_zk_shrink_for_digest::<Keccak256Suite>(&zk, &vk, &trusted, &digest)
        .map_err(|e| anyhow::anyhow!("second statement: {e:?}"))?;
    eprintln!("== second statement: native zk verification passed in {:.1?}", t2.elapsed());

    let other_vk: zkm_prover::ZKMVerifyingKey =
        bincode::deserialize(&std::fs::read(earlier.join("application_vk.bin"))?)?;
    let other_pv: ZKMPublicValues =
        bincode::deserialize(&std::fs::read(earlier.join("public_values.bin"))?)?;
    let same_key = zkm_pcs::shrink::zk_shrink_key_digest(&other.vk) == *trusted.id();
    eprintln!("== one zk shrink key for both statements: {same_key}");
    anyhow::ensure!(same_key, "the zk shrink key depends on the statement");
    prover
        .verify_zk_shrink_with::<Keccak256Suite>(&other, &other_vk, &trusted, &other_pv)
        .map_err(|e| anyhow::anyhow!("earlier statement under the second key: {e:?}"))?;

    let mut statement = std::collections::BTreeSet::new();
    statement.extend(COL.committed_value_digest.iter().flat_map(|w| w.0));
    statement.extend(COL.zkm_vk_digest);
    statement.extend(COL.vk_root);
    statement.extend(COL.digest);
    statement.extend([COL.is_complete, COL.contains_execution_shard, COL.exit_code]);
    let (x, y) = (&zk.proof.public_values, &other.proof.public_values);
    anyhow::ensure!(x.len() == y.len(), "public value vectors of different lengths");
    let outside: Vec<usize> = (0..x.len()).filter(|i| !statement.contains(i)).collect();
    let equal_outside = outside.iter().all(|&i| x[i] == y[i]);
    let zero_outside = outside.iter().all(|&i| x[i].as_canonical_u32() == 0);
    let differing_statement = statement.iter().filter(|&&i| x[i] != y[i]).count();
    let (px, py): (&RecursionPublicValues<_>, &RecursionPublicValues<_>) =
        (x.as_slice().borrow(), y.as_slice().borrow());
    eprintln!(
        "== public values: {} slots, {} outside the statement equal {equal_outside} and zero \
         {zero_outside}; {differing_statement} of {} statement slots differ (program keys equal {}, \
         committed digests equal {})",
        x.len(),
        outside.len(),
        statement.len(),
        px.zkm_vk_digest == py.zkm_vk_digest,
        px.committed_value_digest == py.committed_value_digest,
    );
    for &i in statement.iter().filter(|&&i| x[i] == y[i]) {
        eprintln!("== statement slot {i} ({}) equal in both: {}", slot_name(i), x[i]);
    }
    anyhow::ensure!(equal_outside && zero_outside, "a public value outside the statement moved");
    Ok(())
}

/// The field of the recursion public values that slot `i` belongs to.
fn slot_name(i: usize) -> &'static str {
    use zkm_recursion_core::air::RECURSION_PUBLIC_VALUES_COL_MAP as COL;
    let fields: [(&'static str, Vec<usize>); 8] = [
        ("committed_value_digest", COL.committed_value_digest.iter().flat_map(|w| w.0).collect()),
        ("zkm_vk_digest", COL.zkm_vk_digest.to_vec()),
        ("vk_root", COL.vk_root.to_vec()),
        ("digest", COL.digest.to_vec()),
        ("exit_code", vec![COL.exit_code]),
        ("is_complete", vec![COL.is_complete]),
        ("contains_execution_shard", vec![COL.contains_execution_shard]),
        ("deferred_proofs_digest", COL.deferred_proofs_digest.to_vec()),
    ];
    fields.iter().find(|(_, slots)| slots.contains(&i)).map_or("another field", |(name, _)| *name)
}

/// See the module documentation (`--inspect`).
fn inspect(a: &[String]) -> anyhow::Result<()> {
    anyhow::ensure!(a.len() == 1, "zk_shrink --inspect <zk_shrink.bin>");
    let proof: ZKMReduceProof<Zk> = bincode::deserialize(&std::fs::read(&a[0])?)?;
    let size = |v: &dyn erased::Bytes| v.bytes();
    let j = &proof.proof.jagged_shard_proof;
    eprintln!("== zk shrink: {} bytes in all", bincode::serialized_size(&proof)?);
    eprintln!(
        "== shard: public values {}, LogUp-GKR {} ({} rounds), zerocheck {} ({} messages), openings {}, heights {}",
        size(&proof.proof.public_values),
        size(&j.logup_gkr_proof),
        j.logup_gkr_proof.round_proofs.len(),
        size(&j.zerocheck_proof),
        j.zerocheck_proof.univariate_polys.len(),
        size(&j.opened_values),
        size(&j.chip_heights)
    );
    let bytes = match &j.evaluation_proof {
        zkm_pcs::shard_level::shard_proof::EvaluationProof::Bytes(b) => b,
        _ => anyhow::bail!("not a zk shrink opening"),
    };
    let b = zkm_pcs::jagged_pcs::jagged::JaggedPcsProofGeneric::<
        zkm_pcs::shrink::CompactMmcs<Keccak256Suite>,
    >::from_bytes(bytes)
    .ok_or_else(|| anyhow::anyhow!("bundle"))?;
    let w = &b.whir_proof.whir_proof;
    eprintln!(
        "== opening {} bytes (msgpack): reduction {} ({} rounds), column claims {}, jagged eval {}, packing {}, \
         stripe values {} ({} stripes), mask sums {}, fold messages {}, ood {}, commitments {}, final vector {} ({} entries)",
        bytes.len(),
        size(&b.reduction),
        b.reduction.rounds.len(),
        size(&b.y_per_chip),
        size(&b.jagged_eval),
        size(&b.packing),
        size(&b.whir_proof.batch_evaluations[0]),
        b.whir_proof.batch_evaluations[0].len(),
        size(&b.whir_proof.batch_evaluations[1]),
        size(&w.round_sumcheck_polys) + size(&w.final_sumcheck_polys),
        size(&w.round_ood_answers),
        size(&w.round_commitments),
        size(&w.final_poly),
        w.final_poly.len()
    );
    for (r, opening) in w.round_query_openings.iter().enumerate() {
        let widths: Vec<usize> =
            opening.leaves.first().map(|l| l.values.iter().map(Vec::len).collect()).unwrap_or_default();
        eprintln!(
            "== queries of oracle {r}: {} queries, leaf widths {widths:?} (base cells), {} bytes",
            opening.leaves.len(),
            size(opening)
        );
    }
    Ok(())
}

mod erased {
    /// `bincode::serialized_size` behind a trait object.
    pub trait Bytes {
        fn bytes(&self) -> u64;
    }
    impl<T: serde::Serialize> Bytes for T {
        fn bytes(&self) -> u64 {
            bincode::serialized_size(self).unwrap_or(0)
        }
    }
}
