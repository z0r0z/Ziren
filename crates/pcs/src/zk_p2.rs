//! The zero-knowledge Poseidon2-KoalaBear ring (feature `zk`).
//!
//! [`ZkPoseidon2`] is the zk ring of [`crate::shrink::ZkCompactShrink`] with
//! the Keccak suite replaced by the inner ring's own hash: the same
//! KoalaBear field, quintic challenge field, random rows, masked sumchecks
//! and hiding WHIR (under its own profile,
//! [`crate::whir::jagged::WhirProfile::ZkPoseidon2`], whose schedule is the
//! zk compact one), but every Merkle tree is the Poseidon2-KoalaBear
//! `JaggedMmcs` and the transcript is the inner ring's Poseidon2 duplex
//! sponge.  Both are what the recursion machine's `poseidon2_wide` chip
//! computes, so a recursion program can verify a proof of this ring; the
//! Keccak zk ring needs a Keccak chip the machine does not have.
//!
//! The transcript is [`ZkPoseidon2Challenger`], a newtype over the inner
//! ring's `DuplexChallenger` with the same bytes in and the same challenges
//! out.  It is a distinct type on purpose: the shard prover and verifier
//! route the plain inner ring by `TypeId::of::<SC::Challenger>() ==
//! JaggedChallenger` (geometry-bound commitments, a bundle opening), and a
//! zk shard must take the zk route (raw roots, a byte opening, the strict
//! decoder) instead.

use core::marker::PhantomData;

use p3_challenger::{CanObserve, CanSample, CanSampleBits, FieldChallenger, GrindingChallenger};
use p3_field::PrimeField32;
use p3_matrix::dense::RowMajorMatrix;
use p3_symmetric::{Hash, MerkleCap};
use serde::{Deserialize, Serialize};

use crate::config::{PrepCommitRoot, StarkGenericConfig, WhirRing, ZeroCommitment};
use crate::jagged_pcs::jagged::PrecomputedJaggedCommitGeneric;
use crate::jagged_pcs::{JaggedMmcs, JaggedVal};
use crate::koala_bear_poseidon2::{Challenge, Challenger as Duplex, KoalaBearPoseidon2, Pcs, Val};
use crate::Com;

/// The ring's Merkle digest: eight KoalaBear elements.
pub type P2Digest = [Val; 8];

/// The inner ring's Poseidon2 duplex transcript under its own type (see the
/// module documentation): every observation and sample is the wrapped
/// sponge's, and a zero-bit grind observes nothing.
#[derive(Clone, Debug)]
pub struct ZkPoseidon2Challenger(Duplex);

impl ZkPoseidon2Challenger {
    /// The inner ring's transcript from its initial state.
    #[must_use]
    pub fn new() -> Self {
        Self(Duplex::new(crate::koala_bear_poseidon2::my_perm()))
    }

    /// The wrapped sponge.
    #[must_use]
    pub fn sponge(&self) -> &Duplex {
        &self.0
    }
}

impl Default for ZkPoseidon2Challenger {
    fn default() -> Self {
        Self::new()
    }
}

fn tlog() -> bool {
    std::env::var_os("ZK_TLOG").is_some()
}

// Every observation and sample goes through one base element at a time, in
// the order the duplex sponge takes them (its array, hash and cap
// observations are element by element; its extension sample is its base
// samples in coordinate order; its bit sample masks one base sample), so
// that `ZK_TLOG` can log each: `TLOG O <felt>` per absorbed element and
// `TLOG W <felt>` per squeezed one, both as canonical u32 hex.
impl CanObserve<Val> for ZkPoseidon2Challenger {
    fn observe(&mut self, value: Val) {
        if tlog() {
            eprintln!("TLOG O {:08x}", value.as_canonical_u32());
        }
        self.0.observe(value);
    }
}

impl<const N: usize> CanObserve<[Val; N]> for ZkPoseidon2Challenger {
    fn observe(&mut self, values: [Val; N]) {
        for value in values {
            self.observe(value);
        }
    }
}

impl<const N: usize> CanObserve<Hash<Val, Val, N>> for ZkPoseidon2Challenger {
    fn observe(&mut self, value: Hash<Val, Val, N>) {
        for v in value {
            self.observe(v);
        }
    }
}

impl<const N: usize> CanObserve<&MerkleCap<Val, [Val; N]>> for ZkPoseidon2Challenger {
    fn observe(&mut self, cap: &MerkleCap<Val, [Val; N]>) {
        for root in cap.roots() {
            for v in root {
                self.observe(*v);
            }
        }
    }
}

impl<const N: usize> CanObserve<MerkleCap<Val, [Val; N]>> for ZkPoseidon2Challenger {
    fn observe(&mut self, cap: MerkleCap<Val, [Val; N]>) {
        self.observe(&cap);
    }
}

impl CanSample<Val> for ZkPoseidon2Challenger {
    fn sample(&mut self) -> Val {
        let v = CanSample::<Val>::sample(&mut self.0);
        if tlog() {
            eprintln!("TLOG W {:08x}", v.as_canonical_u32());
        }
        v
    }
}

impl CanSample<Challenge> for ZkPoseidon2Challenger {
    fn sample(&mut self) -> Challenge {
        <Challenge as p3_field::BasedVectorSpace<Val>>::from_basis_coefficients_fn(|_| {
            CanSample::<Val>::sample(self)
        })
    }
}

impl CanSampleBits<usize> for ZkPoseidon2Challenger {
    /// The duplex sponge's bit sample: the low `bits` of one base sample.
    fn sample_bits(&mut self, bits: usize) -> usize {
        assert!(bits < (usize::BITS as usize));
        assert!((1u64 << bits) < u64::from(Val::ORDER_U32));
        let v: Val = CanSample::<Val>::sample(self);
        (v.as_canonical_u32() as usize) & ((1 << bits) - 1)
    }
}

impl GrindingChallenger for ZkPoseidon2Challenger {
    type Witness = Val;

    fn grind(&mut self, bits: usize) -> Val {
        if bits == 0 {
            return <Val as p3_field::PrimeCharacteristicRing>::ZERO;
        }
        let witness = self.0.clone().grind(bits);
        assert!(self.check_witness(bits, witness));
        witness
    }

    fn check_witness(&mut self, bits: usize, witness: Val) -> bool {
        if bits == 0 {
            return true;
        }
        self.observe(witness);
        self.sample_bits(bits) == 0
    }
}

impl FieldChallenger<Val> for ZkPoseidon2Challenger {}

/// Defines a zk Poseidon2 ring `$ring` over the transcript `$challenger`
/// (`$start` builds a fresh one): the production ring, and for the tests the
/// rings whose challenges a test fixes, records or replays.
macro_rules! zk_p2_ring {
    ($(#[$doc:meta])* $ring:ident, $challenger:ty, $start:expr) => {
        $(#[$doc])*
        pub struct $ring {
            inner: KoalaBearPoseidon2,
        }

        impl $ring {
            #[must_use]
            pub fn new() -> Self {
                Self { inner: KoalaBearPoseidon2::new() }
            }
        }

        impl Default for $ring {
            fn default() -> Self {
                Self::new()
            }
        }

        impl Clone for $ring {
            fn clone(&self) -> Self {
                Self::new()
            }
        }

        impl Serialize for $ring {
            fn serialize<T>(&self, serializer: T) -> Result<T::Ok, T::Error>
            where
                T: serde::Serializer,
            {
                PhantomData::<$ring>.serialize(serializer)
            }
        }

        impl<'de> Deserialize<'de> for $ring {
            fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
            where
                D: serde::Deserializer<'de>,
            {
                PhantomData::<$ring>::deserialize(deserializer).map(|_| Self::new())
            }
        }

        impl StarkGenericConfig for $ring {
            type Val = Val;
            type Domain = <KoalaBearPoseidon2 as StarkGenericConfig>::Domain;
            type Pcs = Pcs;
            type Challenge = Challenge;
            type Challenger = $challenger;

            fn pcs(&self) -> &Self::Pcs {
                <KoalaBearPoseidon2 as StarkGenericConfig>::pcs(&self.inner)
            }

            fn challenger(&self) -> Self::Challenger {
                $start
            }

            fn prep_commit(
                named_preprocessed_traces: &[(alloc::string::String, RowMajorMatrix<JaggedVal>)],
                pin: Option<crate::jagged::AreaPin>,
            ) -> Com<Self> {
                <Self::PrepPrecomputed as PrepCommitRoot<Self>>::commit_root(
                    &Self::prep_precompute(named_preprocessed_traces, pin),
                )
            }

            type PrepPrecomputed = PrecomputedJaggedCommitGeneric<JaggedMmcs>;

            fn prep_precompute(
                named_preprocessed_traces: &[(alloc::string::String, RowMajorMatrix<JaggedVal>)],
                pin: Option<crate::jagged::AreaPin>,
            ) -> Self::PrepPrecomputed {
                let views = crate::jagged_pcs::jagged::views_over_traces(
                    named_preprocessed_traces.to_vec(),
                );
                crate::whir::zk::commit_multilinears_zk::<Self>(&views, pin, false)
            }
        }

        /// The key holds the raw preprocessed root, as on the Keccak zk ring:
        /// the zk verifier requires it to equal the root its opening
        /// authenticates (`vk_commit_is_preceding_root`) and checks the
        /// preprocessed geometry against the key's chip information.
        impl PrepCommitRoot<$ring> for PrecomputedJaggedCommitGeneric<JaggedMmcs> {
            fn commit_root(&self) -> Com<$ring> {
                self.commit.original_commitment.clone()
            }
        }

        impl ZeroCommitment<$ring> for Pcs {
            fn zero_commitment(&self) -> Com<$ring> {
                MerkleCap::new(alloc::vec![[<Val as p3_field::PrimeCharacteristicRing>::ZERO; 8]])
            }
        }

        impl WhirRing for $ring {
            const WHIR_PROFILE: crate::whir::jagged::WhirProfile =
                crate::whir::jagged::WhirProfile::ZkPoseidon2;

            fn prep_open_data(
                prep: &Self::PrepPrecomputed,
            ) -> &PrecomputedJaggedCommitGeneric<Self::WhirMmcs> {
                prep
            }

            type WhirMmcs = JaggedMmcs;

            fn whir_mmcs() -> Self::WhirMmcs {
                crate::jagged_pcs::jagged_mmcs()
            }

            fn vk_commit_is_preceding_root(
                vk_commit: &Com<Self>,
                raw: &<Self::WhirMmcs as p3_commit::Mmcs<JaggedVal>>::Commitment,
            ) -> Option<bool> {
                Some(vk_commit == raw)
            }

            /// The root itself: a Poseidon2 root is already eight field
            /// elements, so the transcript observes it with no projection.
            fn digest_felts(
                commit: &<Self::WhirMmcs as p3_commit::Mmcs<JaggedVal>>::Commitment,
            ) -> [JaggedVal; 8] {
                let roots = commit.roots();
                assert_eq!(roots.len(), 1, "the zk Poseidon2 ring uses a single-root cap");
                roots[0]
            }

            fn commit_multilinears(
                chip_traces: &[crate::jagged_pcs::jagged::ChipTraceView],
                pin: Option<crate::jagged::AreaPin>,
            ) -> PrecomputedJaggedCommitGeneric<Self::WhirMmcs> {
                crate::whir::zk::commit_multilinears_zk::<Self>(chip_traces, pin, false)
            }

            fn commit_main_multilinears(
                chip_traces: &[crate::jagged_pcs::jagged::ChipTraceView],
                pin: Option<crate::jagged::AreaPin>,
            ) -> PrecomputedJaggedCommitGeneric<Self::WhirMmcs> {
                crate::whir::zk::commit_multilinears_zk::<Self>(chip_traces, pin, true)
            }

            fn prove_jagged_open(
                _z_row: &[crate::InnerChallenge],
                _rounds: alloc::vec::Vec<
                    crate::jagged_pcs::jagged::JaggedOpenRound<'_, Self::WhirMmcs>,
                >,
                _challenger: &mut Self::Challenger,
            ) -> crate::shard_level::shard_proof::EvaluationProof {
                unreachable!("the zk ring opens only with its cell claims (prove_jagged_open_zk)")
            }

            fn prove_jagged_open_zk(
                z_row: &[crate::InnerChallenge],
                rounds: alloc::vec::Vec<
                    crate::jagged_pcs::jagged::JaggedOpenRound<'_, Self::WhirMmcs>,
                >,
                zk_claims: &[crate::zk_mask::ZkCellClaim<crate::InnerChallenge>],
                zk_layout: &crate::zk_mask::ZkCellLayout,
                challenger: &mut Self::Challenger,
            ) -> crate::shard_level::shard_proof::EvaluationProof {
                let lsh = rounds[0].precomputed.whir_data.log_stacking_height as usize;
                let bundle = crate::jagged_zk::prove_jagged_rounds_zk::<
                    $challenger,
                    JaggedMmcs,
                    crate::jagged_pcs::JaggedDft,
                >(
                    &rounds,
                    z_row,
                    challenger,
                    Self::whir_mmcs(),
                    alloc::sync::Arc::new(crate::jagged_pcs::JaggedDft::default()),
                    Self::whir_config(lsh),
                    zk_claims,
                    zk_layout,
                );
                crate::shard_level::shard_proof::EvaluationProof::Bytes(bundle.to_bytes())
            }
        }
    };
}

zk_p2_ring!(
    /// The zk ring over Poseidon2-KoalaBear: the production ring.
    ZkPoseidon2,
    ZkPoseidon2Challenger,
    ZkPoseidon2Challenger::new()
);

#[cfg(any(test, feature = "zk-test-hooks"))]
zk_p2_ring!(
    /// [`ZkPoseidon2`] under a transcript whose challenges are a fixed stream
    /// ([`crate::shrink::fixed::FixedChallenger`]).  Test-only.
    ZkPoseidon2Fixed,
    crate::shrink::fixed::FixedChallenger,
    crate::shrink::fixed::FixedChallenger::new()
);

#[cfg(any(test, feature = "zk-test-hooks"))]
zk_p2_ring!(
    /// [`ZkPoseidon2`] under its real transcript that also records its draws
    /// ([`crate::shrink::fixed::RecordingP2Challenger`]): its proofs are the
    /// production ring's.  Test-only.
    ZkPoseidon2Recording,
    crate::shrink::fixed::RecordingP2Challenger,
    crate::shrink::fixed::RecordingP2Challenger::new()
);

#[cfg(any(test, feature = "zk-test-hooks"))]
zk_p2_ring!(
    /// [`ZkPoseidon2`] under a replayed transcript
    /// ([`crate::shrink::fixed::ReplayChallenger`]).  Test-only.
    ZkPoseidon2Replay,
    crate::shrink::fixed::ReplayChallenger,
    crate::shrink::fixed::ReplayChallenger::new()
);

/// Independently approved zk Poseidon2 verifying key; construct at trusted
/// setup, never from a submitted proof.
#[derive(Clone)]
pub struct ZkP2VerifierData {
    vk: crate::StarkVerifyingKey<ZkPoseidon2>,
    id: [u8; 32],
}

impl ZkP2VerifierData {
    pub fn from_trusted_key(vk: crate::StarkVerifyingKey<ZkPoseidon2>) -> Self {
        let id = zk_p2_key_digest(&vk);
        Self { vk, id }
    }
    pub fn id(&self) -> &[u8; 32] {
        &self.id
    }
    pub fn vk(&self) -> &crate::StarkVerifyingKey<ZkPoseidon2> {
        &self.vk
    }
}

/// Stable fingerprint of a zk Poseidon2 key and its resolved verifier
/// parameters, as [`crate::shrink::zk_shrink_key_digest`] does for the Keccak
/// ring (SHA-256 under its own domain tag): the transcript profile, the
/// stacking height, the GKR grinding, the random-row count, the mask region,
/// the WHIR schedule, the preprocessed root (eight canonical field elements)
/// and the chip shapes.
#[must_use]
pub fn zk_p2_key_digest(vk: &crate::StarkVerifyingKey<ZkPoseidon2>) -> [u8; 32] {
    let lsh = crate::jagged_pcs::DEFAULT_LOG_STACKING_HEIGHT as usize;
    zk_p2_key_digest_for(vk, &<ZkPoseidon2 as WhirRing>::whir_config(lsh))
}

/// [`zk_p2_key_digest`] over an explicit resolved schedule (the digest
/// serializes it whole, so the final-mix grind, the query counts and the OOD
/// samples are all in the identity).
#[must_use]
pub(crate) fn zk_p2_key_digest_for(
    vk: &crate::StarkVerifyingKey<ZkPoseidon2>,
    whir_config: &crate::whir::config::WhirConfig,
) -> [u8; 32] {
    use crate::shrink::HashSuite;
    fn integer(bytes: &mut alloc::vec::Vec<u8>, value: usize) {
        bytes.extend(u64::try_from(value).expect("key integer fits u64").to_le_bytes());
    }
    fn name(bytes: &mut alloc::vec::Vec<u8>, value: &str) {
        integer(bytes, value.len());
        bytes.extend(value.as_bytes());
    }
    let mut bytes = b"ziren-zk-poseidon2-key-v1".to_vec();
    for value in crate::profile::transcript_profile_digest() {
        bytes.extend(value.as_canonical_u32().to_le_bytes());
    }
    let profile = crate::profile::transcript_profile();
    integer(&mut bytes, profile.len());
    for (entry, value) in profile {
        name(&mut bytes, entry);
        bytes.extend(value.to_le_bytes());
    }
    let lsh = crate::jagged_pcs::DEFAULT_LOG_STACKING_HEIGHT as usize;
    integer(&mut bytes, lsh);
    integer(&mut bytes, crate::logup_gkr::gkr_grinding_bits());
    integer(&mut bytes, crate::shard_level::zk::zk_random_rows::<Val, Challenge>());
    integer(&mut bytes, crate::zk_mask::ZK_MASK_CELLS);
    let config = bincode::serialize(whir_config).expect("WHIR parameters serialize");
    integer(&mut bytes, config.len());
    bytes.extend(config);
    integer(&mut bytes, vk.commit.roots().len());
    for root in vk.commit.roots() {
        for felt in root {
            bytes.extend(felt.as_canonical_u32().to_le_bytes());
        }
    }
    bytes.extend(vk.pc_start.as_canonical_u32().to_le_bytes());
    integer(&mut bytes, vk.chip_information.len());
    for (chip, domain, (width, height)) in &vk.chip_information {
        name(&mut bytes, chip);
        bytes.extend(domain.shift.as_canonical_u32().to_le_bytes());
        integer(&mut bytes, domain.log_size);
        integer(&mut bytes, *width);
        integer(&mut bytes, *height);
    }
    let mut ordering: alloc::vec::Vec<_> = vk.chip_ordering.iter().collect();
    ordering.sort_by(|a, b| a.0.cmp(b.0));
    integer(&mut bytes, ordering.len());
    for (chip, index) in ordering {
        name(&mut bytes, chip);
        integer(&mut bytes, *index);
    }
    crate::shrink::Sha256Suite::hash(&bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use p3_field::PrimeCharacteristicRing;

    /// The newtype is the inner ring's transcript: the same observations
    /// give the same challenges, bits and grinding witness.
    #[test]
    fn the_challenger_is_the_inner_duplex() {
        let mut a = ZkPoseidon2Challenger::new();
        let mut b = Duplex::new(crate::koala_bear_poseidon2::my_perm());
        for i in 0..37u32 {
            a.observe(Val::from_u32(i * 7919));
            b.observe(Val::from_u32(i * 7919));
        }
        let root = [Val::from_u32(5); 8];
        a.observe(MerkleCap::new(alloc::vec![root]));
        b.observe(MerkleCap::new(alloc::vec![root]));
        let (x, y): (Challenge, Challenge) = (a.sample(), b.sample());
        assert_eq!(x, y);
        assert_eq!(a.sample_bits(17), b.sample_bits(17));
        assert_eq!(a.grind(6), b.grind(6));
        assert_eq!(CanSample::<Val>::sample(&mut a), CanSample::<Val>::sample(&mut b));
    }

    /// A zero-bit grind observes nothing and its witness is zero.
    #[test]
    fn zero_bit_grind_observes_nothing() {
        let mut a = ZkPoseidon2Challenger::new();
        let mut b = ZkPoseidon2Challenger::new();
        assert_eq!(a.grind(0), Val::ZERO);
        assert!(a.check_witness(0, Val::ONE));
        let (x, y): (Val, Val) = (a.sample(), b.sample());
        assert_eq!(x, y);
    }

    /// The key digest binds the preprocessed root and the start pc, and
    /// differs from the Keccak ring's tag.
    #[test]
    fn key_digest_binds_the_key() {
        let key = crate::StarkVerifyingKey::<ZkPoseidon2> {
            commit: MerkleCap::new(alloc::vec![[Val::from_u32(7); 8]]),
            pc_start: Val::ONE,
            chip_information: alloc::vec![],
            chip_ordering: Default::default(),
        };
        let approved = ZkP2VerifierData::from_trusted_key(key.clone());
        let mut moved = key.clone();
        moved.pc_start += Val::ONE;
        assert_ne!(approved.id(), &zk_p2_key_digest(&moved));
        let mut root = key;
        root.commit = MerkleCap::new(alloc::vec![[Val::from_u32(8); 8]]);
        assert_ne!(approved.id(), &zk_p2_key_digest(&root));
        assert_eq!(approved.id(), &zk_p2_key_digest(approved.vk()));
    }

    /// The key identity follows the resolved schedule: the final-mix grind
    /// (capped `final_pow_bits`), a query count (what the pad-row rule moves)
    /// and the OOD samples each change the digest.
    #[test]
    fn key_digest_follows_the_schedule() {
        let key = crate::StarkVerifyingKey::<ZkPoseidon2> {
            commit: MerkleCap::new(alloc::vec![[Val::from_u32(7); 8]]),
            pc_start: Val::ONE,
            chip_information: alloc::vec![],
            chip_ordering: Default::default(),
        };
        let lsh = crate::jagged_pcs::DEFAULT_LOG_STACKING_HEIGHT as usize;
        let base = <ZkPoseidon2 as WhirRing>::whir_config(lsh);
        let id = zk_p2_key_digest_for(&key, &base);
        assert_eq!(id, zk_p2_key_digest(&key));
        assert!(base.final_pow_bits > 20, "the shipped grind is above the cap's reach");
        let mut c = base.clone();
        c.final_pow_bits = 20;
        assert_ne!(id, zk_p2_key_digest_for(&key, &c), "final-mix grind bits");
        let mut c = base.clone();
        c.final_queries += 1;
        assert_ne!(id, zk_p2_key_digest_for(&key, &c), "final queries");
        let mut c = base.clone();
        c.round_parameters[1].num_queries += 1;
        assert_ne!(id, zk_p2_key_digest_for(&key, &c), "a query count");
        let mut c = base.clone();
        c.round_parameters[0].ood_samples += 1;
        assert_ne!(id, zk_p2_key_digest_for(&key, &c), "OOD samples");
        let mut c = base;
        c.round_parameters[2].pow_bits[0] -= 1;
        assert_ne!(id, zk_p2_key_digest_for(&key, &c), "folding grind");
    }
}
