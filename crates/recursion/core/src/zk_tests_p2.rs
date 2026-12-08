//! The zk shard suite (`zk_tests.rs`) on the zk Poseidon2-KoalaBear ring.

pub(crate) mod ring {
    use p3_field::PrimeCharacteristicRing;
    use p3_koala_bear::KoalaBear;

    pub(crate) type SC = zkm_pcs::ZkPoseidon2;
    pub(crate) type RingMmcs = zkm_pcs::jagged_pcs::JaggedMmcs;
    #[cfg(feature = "zk-test-hooks")]
    pub(crate) type FixedSC = zkm_pcs::zk_p2::ZkPoseidon2Fixed;
    #[cfg(feature = "zk-test-hooks")]
    pub(crate) type RecSC = zkm_pcs::zk_p2::ZkPoseidon2Recording;
    #[cfg(feature = "zk-test-hooks")]
    pub(crate) type RepSC = zkm_pcs::zk_p2::ZkPoseidon2Replay;

    /// Change one element of a Merkle root.
    pub(crate) fn flip_root(root: &mut [KoalaBear; 8]) {
        root[0] += KoalaBear::ONE;
    }
}

#[path = "zk_tests.rs"]
mod zk_tests;
