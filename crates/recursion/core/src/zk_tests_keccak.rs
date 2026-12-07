//! The zk shard suite (`zk_tests.rs`) on the compact Keccak zk ring.

pub(crate) mod ring {
    use zkm_pcs::shrink::{CompactMmcs, Keccak256Suite};

    pub(crate) type SC = zkm_pcs::ZkCompactShrink<Keccak256Suite>;
    pub(crate) type RingMmcs = CompactMmcs<Keccak256Suite>;
    #[cfg(feature = "zk-test-hooks")]
    pub(crate) type FixedSC = zkm_pcs::shrink::ZkCompactShrinkFixed<Keccak256Suite>;
    #[cfg(feature = "zk-test-hooks")]
    pub(crate) type RecSC = zkm_pcs::shrink::ZkCompactShrinkRecording<Keccak256Suite>;
    #[cfg(feature = "zk-test-hooks")]
    pub(crate) type RepSC = zkm_pcs::shrink::ZkCompactShrinkReplay<Keccak256Suite>;

    /// Flip one bit of a Merkle root.
    pub(crate) fn flip_root(root: &mut [u8; 32]) {
        root[0] ^= 1;
    }
}

#[path = "zk_tests.rs"]
mod zk_tests;
