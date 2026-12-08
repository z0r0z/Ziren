//! Step 5 commits exactly native's zk shrink statement: the real step 4 and
//! step 5 over a saved zk Poseidon2 wrap (`zk_p2_wrap`'s output dir in
//! `ZK_REC_P2_DIR`). About 20 minutes and 50 GB, so ignored by default:
//!
//!   ZK_REC_P2_DIR=... cargo test --release -p zkm-prover --features zk-circuit \
//!       --test zk_rec_statement -- --ignored
#![cfg(feature = "zk-circuit")]

use std::path::PathBuf;

use zkm_pcs::shrink::Keccak256Suite;
use zkm_pcs::ZKMProverOpts;
use zkm_primitives::io::ZKMPublicValues;
use zkm_prover::shrink::zk_p2::decode_zk_p2_strict;
use zkm_prover::shrink::zk_rec::{zk_rec_step4, zk_rec_step5};
use zkm_prover::{components::DefaultProverComponents, ZKMProver, ZKMVerifyingKey};

#[test]
#[ignore]
fn step5_commits_native_zk_shrink_statement() {
    let dir = PathBuf::from(std::env::var("ZK_REC_P2_DIR").expect("ZK_REC_P2_DIR"));
    let prover = ZKMProver::<DefaultProverComponents>::uninitialized_with(Some(true));
    let zk = decode_zk_p2_strict(&std::fs::read(dir.join("zk_p2_wrap.bin")).unwrap()).unwrap();
    let vk: ZKMVerifyingKey =
        bincode::deserialize(&std::fs::read(dir.join("application_vk.bin")).unwrap()).unwrap();
    let pv: ZKMPublicValues =
        bincode::deserialize(&std::fs::read(dir.join("public_values.bin")).unwrap()).unwrap();
    let opts = ZKMProverOpts::default();
    let step4 = zk_rec_step4(&prover, &zk, opts).unwrap();
    let (shrink, _) = zk_rec_step5::<_, Keccak256Suite>(&prover, step4, opts).unwrap();
    let statement = prover.zk_shrink_statement_for_digest(&vk, &pv.hash());
    let committed = &shrink.proof.public_values;
    assert_eq!(&committed[..statement.len()], &statement[..]);
    assert!(committed[statement.len()..].iter().all(|x| *x == Default::default()));
}
