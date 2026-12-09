//! The zero-knowledge compact shrink ring (feature `zk`).
//!
//! [`ZkCompactShrink`] is [`super::CompactShrink`] with every shard proof
//! zero-knowledge: the same KoalaBear field, quintic challenge field, suite
//! hash, Merkle commitments and transcript, under its own WHIR profile
//! ([`crate::whir::jagged::WhirProfile::ZkCompactShrink`]), so a zk proof and
//! key are a distinct type from the compact shrink's.  Its shard proof
//! carries random rows ([`crate::shard_level::zk`]), masks every sumcheck
//! ([`crate::zk_mask`]) and opens under the hiding WHIR
//! ([`crate::whir::zk`], [`crate::jagged_zk`]).
//!
//! The challenger is a type parameter so that tests can run the ring under a
//! transcript whose challenges they fix; production uses the suite's
//! [`CompactChallenger`].

use core::marker::PhantomData;

use p3_matrix::dense::RowMajorMatrix;
use serde::{Deserialize, Serialize};

use super::compact::{
    compact_mmcs, root_felts, Challenge, CompactChallenger, CompactMmcs, CompactPcs, Val,
    DIGEST_FELTS,
};
use super::suites::HashSuite;
use crate::config::{PrepCommitRoot, StarkGenericConfig, WhirRing, ZeroCommitment};
use crate::jagged_pcs::jagged::PrecomputedJaggedCommitGeneric;
use crate::jagged_pcs::JaggedVal;
use crate::Com;

/// Defines a zk compact shrink ring `$ring<S>` over the transcript
/// `$challenger` (`$start` builds a fresh one): the production ring over the
/// suite's [`CompactChallenger`], and, for the tests, one whose challenges a
/// test fixes.
macro_rules! zk_compact_ring {
    ($(#[$doc:meta])* $ring:ident, $challenger:ty, $start:expr) => {
        $(#[$doc])*
        #[derive(Deserialize)]
        #[serde(bound = "")]
        #[serde(from = "PhantomData<S>")]
        pub struct $ring<S: HashSuite> {
            inner: super::CompactShrink<S>,
        }

        impl<S: HashSuite> $ring<S> {
            #[must_use]
            pub fn new() -> Self {
                Self { inner: super::CompactShrink::<S>::new() }
            }
        }

        impl<S: HashSuite> Default for $ring<S> {
            fn default() -> Self {
                Self::new()
            }
        }

        impl<S: HashSuite> Clone for $ring<S> {
            fn clone(&self) -> Self {
                Self::new()
            }
        }

        impl<S: HashSuite> Serialize for $ring<S> {
            fn serialize<T>(&self, serializer: T) -> Result<T::Ok, T::Error>
            where
                T: serde::Serializer,
            {
                PhantomData::<S>.serialize(serializer)
            }
        }

        impl<S: HashSuite> From<PhantomData<S>> for $ring<S> {
            fn from(_: PhantomData<S>) -> Self {
                Self::new()
            }
        }

        impl<S: HashSuite> StarkGenericConfig for $ring<S> {
            type Val = Val;
            type Domain = <CompactPcs<S> as p3_commit::Pcs<Challenge, CompactChallenger<S>>>::Domain;
            type Pcs = CompactPcs<S>;
            type Challenge = Challenge;
            type Challenger = $challenger;

            fn pcs(&self) -> &Self::Pcs {
                <super::CompactShrink<S> as StarkGenericConfig>::pcs(&self.inner)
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

            type PrepPrecomputed = PrecomputedJaggedCommitGeneric<CompactMmcs<S>>;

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

        impl<S: HashSuite> PrepCommitRoot<$ring<S>>
            for PrecomputedJaggedCommitGeneric<CompactMmcs<S>>
        {
            fn commit_root(&self) -> Com<$ring<S>> {
                self.commit.original_commitment.clone()
            }
        }

        impl<S: HashSuite> ZeroCommitment<$ring<S>> for CompactPcs<S> {
            fn zero_commitment(&self) -> Com<$ring<S>> {
                p3_symmetric::MerkleCap::new(alloc::vec![[0u8; super::compact::DIGEST_BYTES]])
            }
        }

        impl<S: HashSuite> WhirRing for $ring<S> {
            const WHIR_PROFILE: crate::whir::jagged::WhirProfile =
                crate::whir::jagged::WhirProfile::ZkCompactShrink;

            fn prep_open_data(
                prep: &Self::PrepPrecomputed,
            ) -> &PrecomputedJaggedCommitGeneric<Self::WhirMmcs> {
                prep
            }

            type WhirMmcs = CompactMmcs<S>;

            fn whir_mmcs() -> Self::WhirMmcs {
                compact_mmcs::<S>()
            }

            fn vk_commit_is_preceding_root(
                vk_commit: &Com<Self>,
                raw: &<Self::WhirMmcs as p3_commit::Mmcs<JaggedVal>>::Commitment,
            ) -> Option<bool> {
                Some(vk_commit == raw)
            }

            fn digest_felts(
                commit: &<Self::WhirMmcs as p3_commit::Mmcs<JaggedVal>>::Commitment,
            ) -> [JaggedVal; DIGEST_FELTS] {
                let roots = commit.roots();
                assert_eq!(roots.len(), 1, "the zk compact shrinker uses a single-root cap");
                root_felts::<S>(&roots[0])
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
                    CompactMmcs<S>,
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

zk_compact_ring!(
    /// The zk compact shrink configuration over KoalaBear with a selected
    /// hash suite: the production ring.
    ZkCompactShrink,
    CompactChallenger<S>,
    CompactChallenger::<S>::new()
);

#[cfg(any(test, feature = "zk-test-hooks"))]
zk_compact_ring!(
    /// The zk compact shrink ring under a transcript whose challenges are a
    /// fixed stream ([`super::fixed::FixedChallenger`]): two proofs of one
    /// statement then meet the same challenges whatever their witnesses, which
    /// is what the zero-knowledge tests compare.  Test-only.
    ZkCompactShrinkFixed,
    super::fixed::FixedChallenger,
    super::fixed::FixedChallenger::new()
);

#[cfg(any(test, feature = "zk-test-hooks"))]
zk_compact_ring!(
    /// The zk compact shrink ring under the suite's real transcript that also
    /// records its draws ([`super::fixed::RecordingChallenger`]): its proofs
    /// are the production ring's.  Test-only.
    ZkCompactShrinkRecording,
    super::fixed::RecordingChallenger<S>,
    super::fixed::RecordingChallenger::<S>::new()
);

#[cfg(any(test, feature = "zk-test-hooks"))]
zk_compact_ring!(
    /// The zk compact shrink ring under a replayed transcript
    /// ([`super::fixed::ReplayChallenger`]).  Test-only.
    ZkCompactShrinkReplay,
    super::fixed::ReplayChallenger,
    super::fixed::ReplayChallenger::new()
);

/// Independently approved zk shrink verifying key; construct at trusted
/// setup, never from a submitted proof.
#[derive(Clone)]
pub struct ZkShrinkVerifierData<S: HashSuite> {
    vk: crate::StarkVerifyingKey<ZkCompactShrink<S>>,
    id: [u8; 32],
}

impl<S: HashSuite> ZkShrinkVerifierData<S> {
    pub fn from_trusted_key(vk: crate::StarkVerifyingKey<ZkCompactShrink<S>>) -> Self {
        let id = zk_shrink_key_digest(&vk);
        Self { vk, id }
    }
    pub fn id(&self) -> &[u8; 32] {
        &self.id
    }
    pub fn vk(&self) -> &crate::StarkVerifyingKey<ZkCompactShrink<S>> {
        &self.vk
    }
}

/// Stable fingerprint of a zk compact shrink key and its resolved verifier
/// parameters: [`super::shrink_key_digest`]'s codec under its own domain tag,
/// binding the zk schedule, the random-row count and the mask region.
#[must_use]
pub fn zk_shrink_key_digest<S: HashSuite>(
    vk: &crate::StarkVerifyingKey<ZkCompactShrink<S>>,
) -> [u8; 32] {
    use p3_field::PrimeField32;
    fn integer(bytes: &mut alloc::vec::Vec<u8>, value: usize) {
        bytes.extend(u64::try_from(value).expect("key integer fits u64").to_le_bytes());
    }
    fn name(bytes: &mut alloc::vec::Vec<u8>, value: &str) {
        integer(bytes, value.len());
        bytes.extend(value.as_bytes());
    }
    let mut bytes = b"ziren-zk-compact-shrink-key-v2".to_vec();
    name(&mut bytes, S::ID);
    integer(&mut bytes, S::ABSORB_CAP_BYTES);
    for domain in [S::KEY_DOMAIN, S::ROOT_DOMAIN, S::TRANSCRIPT_DOMAIN] {
        integer(&mut bytes, domain.len());
        bytes.extend(domain);
    }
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
    let config = bincode::serialize(&crate::whir::zk::zk_compact_whir_config(lsh))
        .expect("WHIR parameters serialize");
    integer(&mut bytes, config.len());
    bytes.extend(config);
    integer(&mut bytes, vk.commit.roots().len());
    for root in vk.commit.roots() {
        bytes.extend(root);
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
    S::hash(&bytes)
}
