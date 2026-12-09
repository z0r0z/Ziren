#![allow(missing_docs)]

use p3_challenger::DuplexChallenger;
use p3_field::{extension::QuinticTrinomialExtensionField, Field};
use p3_koala_bear::{KoalaBear, Poseidon2KoalaBear};
use p3_merkle_tree::MerkleTreeMmcs;
use p3_symmetric::{CryptographicPermutation, PaddingFreeSponge, PseudoCompressionFunction};
use zkm_primitives::poseidon2_init;

pub const DIGEST_SIZE: usize = 8;

/// A configuration for inner recursion.
pub type InnerVal = KoalaBear;
pub type InnerChallenge = QuinticTrinomialExtensionField<InnerVal>;
pub type InnerPerm = Poseidon2KoalaBear<16>;
pub type InnerHash = PaddingFreeSponge<InnerPerm, 16, 8, DIGEST_SIZE>;
pub type InnerCompress = FeedForwardCompress<InnerPerm, 2, 8, 16>;
pub type InnerValMmcs = MerkleTreeMmcs<
    <InnerVal as Field>::Packing,
    <InnerVal as Field>::Packing,
    InnerHash,
    InnerCompress,
    2,
    8,
>;
pub type InnerChallenger = DuplexChallenger<InnerVal, InnerPerm, 16, 8>;

/// The Merkle compression of every inner-ring tree: **feed-forward truncation**,
/// `C(L, R) = prefix_8(P(x) + x)` with `x = L || R`.
///
/// A plain truncated permutation `prefix_8(P(x))` is invertible on demand
/// (`x = P^-1(d || s)` is a chosen-output preimage, two suffixes a collision).
/// The feed-forward (Davies-Meyer shape) removes that construction: a preimage
/// of `d` must solve `P(x)[0..8] + x[0..8] = d`, with no inverse-permutation
/// shortcut.  It costs `CHUNK` additions per compression and no change to the
/// permutation (or its AIR).
///
/// All `WIDTH` lanes of a compression input are payload, so there is no spare
/// capacity lane for a domain tag.  The feed-forward makes this a different
/// function from leaf hashing and from the duplex (both return the raw
/// permutation output), which removes the inverse-permutation preimages and
/// collisions of the raw form and gives a clear proof target.  It is NOT a
/// proof of independent domains, and not a quantum extraction theorem.
///
/// Every in-circuit and host copy must agree: see
/// [`compress_digests`] (host), the recursion compiler's
/// `poseidon2_compress_v2` (circuit).
#[derive(Clone, Debug)]
pub struct FeedForwardCompress<P, const N: usize, const CHUNK: usize, const WIDTH: usize> {
    perm: P,
}

impl<P, const N: usize, const CHUNK: usize, const WIDTH: usize>
    FeedForwardCompress<P, N, CHUNK, WIDTH>
{
    pub const fn new(perm: P) -> Self {
        const {
            assert!(N > 0);
            assert!(CHUNK > 0);
            assert!(CHUNK * N <= WIDTH);
        }
        Self { perm }
    }
}

impl<T, P, const N: usize, const CHUNK: usize, const WIDTH: usize>
    PseudoCompressionFunction<[T; CHUNK], N> for FeedForwardCompress<P, N, CHUNK, WIDTH>
where
    T: Copy + Default + core::ops::Add<Output = T>,
    P: CryptographicPermutation<[T; WIDTH]>,
{
    fn compress(&self, input: [[T; CHUNK]; N]) -> [T; CHUNK] {
        let mut pre = [T::default(); WIDTH];
        for i in 0..N {
            pre[i * CHUNK..(i + 1) * CHUNK].copy_from_slice(&input[i]);
        }
        let post = self.perm.permute(pre);
        core::array::from_fn(|i| post[i] + pre[i])
    }
}

/// The host compression of two inner-ring digests under `perm`: the one
/// definition the constant (vk-tree) compressions share with the MMCS type.
#[must_use]
pub fn compress_digests(perm: &InnerPerm, input: [[InnerVal; 8]; 2]) -> [InnerVal; 8] {
    FeedForwardCompress::<InnerPerm, 2, 8, 16>::new(perm.clone()).compress(input)
}

/// The permutation for inner recursion.
#[must_use]
pub fn inner_perm() -> InnerPerm {
    poseidon2_init()
}

/// The recursion config used for recursive reduce circuit.
pub mod koala_bear_poseidon2 {

    use p3_challenger::DuplexChallenger;
    use p3_commit::ExtensionMmcs;
    use p3_dft::Radix2DitParallel;
    use p3_field::{extension::QuinticTrinomialExtensionField, Field, PrimeCharacteristicRing};
    use p3_fri::{FriParameters, TwoAdicFriPcs};
    use p3_koala_bear::{KoalaBear, Poseidon2KoalaBear};
    use p3_merkle_tree::MerkleTreeMmcs;
    use p3_symmetric::{Hash, PaddingFreeSponge};
    use serde::{Deserialize, Serialize};

    use crate::{Com, FeedForwardCompress, StarkGenericConfig, ZeroCommitment, DIGEST_SIZE};

    pub type Val = KoalaBear;
    pub type Challenge = QuinticTrinomialExtensionField<Val>;

    pub type Perm = Poseidon2KoalaBear<16>;
    pub type MyHash = PaddingFreeSponge<Perm, 16, 8, DIGEST_SIZE>;
    pub type DigestHash = Hash<Val, Val, DIGEST_SIZE>;
    pub type MyCompress = FeedForwardCompress<Perm, 2, 8, 16>;
    pub type ValMmcs =
        MerkleTreeMmcs<<Val as Field>::Packing, <Val as Field>::Packing, MyHash, MyCompress, 2, 8>;
    pub type ChallengeMmcs = ExtensionMmcs<Val, Challenge, ValMmcs>;
    pub type Dft = Radix2DitParallel<Val>;
    pub type Challenger = DuplexChallenger<Val, Perm, 16, 8>;
    pub(crate) type Pcs = TwoAdicFriPcs<Val, Dft, ValMmcs, ChallengeMmcs>;

    /// The same permutation as everywhere else: `zkm_primitives::poseidon2_init`
    /// (its round counts and constants are the ones every AIR proves).
    #[must_use]
    pub fn my_perm() -> Perm {
        zkm_primitives::poseidon2_init()
    }

    #[must_use]
    /// This targets by default 100 bits of security.
    pub fn default_fri_config() -> FriParameters<ChallengeMmcs> {
        let perm = my_perm();
        let hash = MyHash::new(perm.clone());
        let compress = MyCompress::new(perm.clone());
        let challenge_mmcs = ChallengeMmcs::new(ValMmcs::new(hash, compress, 0));
        let num_queries = match std::env::var("FRI_QUERIES") {
            Ok(value) => value.parse().unwrap(),
            Err(_) => 84,
        };
        FriParameters {
            log_blowup: 1,
            log_final_poly_len: 0,
            max_log_arity: 1,
            num_queries,
            batch_proof_of_work_bits: 0,
            commit_proof_of_work_bits: 0,
            query_proof_of_work_bits: 16,
            mmcs: challenge_mmcs,
        }
    }

    #[must_use]
    /// This targets by default 100 bits of security.
    pub fn compressed_fri_config() -> FriParameters<ChallengeMmcs> {
        let perm = my_perm();
        let hash = MyHash::new(perm.clone());
        let compress = MyCompress::new(perm.clone());
        let challenge_mmcs = ChallengeMmcs::new(ValMmcs::new(hash, compress, 0));
        let num_queries = match std::env::var("FRI_QUERIES") {
            Ok(value) => value.parse().unwrap(),
            Err(_) => 42,
        };
        FriParameters {
            log_blowup: 2,
            log_final_poly_len: 0,
            max_log_arity: 1,
            num_queries,
            batch_proof_of_work_bits: 0,
            commit_proof_of_work_bits: 0,
            query_proof_of_work_bits: 16,
            mmcs: challenge_mmcs,
        }
    }

    #[must_use]
    /// This targets by default 100 bits of security.
    pub fn ultra_compressed_fri_config() -> FriParameters<ChallengeMmcs> {
        let perm = my_perm();
        let hash = MyHash::new(perm.clone());
        let compress = MyCompress::new(perm.clone());
        let challenge_mmcs = ChallengeMmcs::new(ValMmcs::new(hash, compress, 0));
        let num_queries = match std::env::var("FRI_QUERIES") {
            Ok(value) => value.parse().unwrap(),
            Err(_) => 28,
        };
        FriParameters {
            log_blowup: 3,
            log_final_poly_len: 0,
            max_log_arity: 1,
            num_queries,
            batch_proof_of_work_bits: 0,
            commit_proof_of_work_bits: 0,
            query_proof_of_work_bits: 16,
            mmcs: challenge_mmcs,
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum KoalaBearPoseidon2Type {
        Default,
        Compressed,
        UltraCompressed,
    }

    /// The `P` of the ring that proves under the core WHIR schedule
    /// ([`crate::whir::jagged::WhirProfile::Core`]): the core shards.
    pub const WHIR_PROFILE_CORE: u8 = 0;

    /// The `P` of the ring that proves under the compress WHIR schedule
    /// ([`crate::whir::jagged::WhirProfile::Compress`]): every recursion
    /// stage below wrap.
    pub const WHIR_PROFILE_COMPRESS: u8 = 1;

    /// The `P` of the ring that proves under the shrink WHIR schedule
    /// ([`crate::whir::jagged::WhirProfile::Shrink`]): the shrink proof.
    pub const WHIR_PROFILE_SHRINK: u8 = 2;

    /// The inner ring: KoalaBear, its quartic extension, the Poseidon2
    /// sponge, and the jagged-WHIR PCS.  `P` selects the WHIR schedule the
    /// ring commits, opens and verifies under; the hash, the field and the
    /// transcript are the same for every `P`, so a proof of one ring is a
    /// proof over the other's field and hash but under a different schedule,
    /// which the other ring's verifier rejects.
    #[derive(Deserialize)]
    #[serde(from = "std::marker::PhantomData<KoalaBearPoseidon2Ring<P>>")]
    pub struct KoalaBearPoseidon2Ring<const P: u8> {
        pub perm: Perm,
        pcs: Pcs,
        fri_config: FriParameters<ChallengeMmcs>,
        config_type: KoalaBearPoseidon2Type,
    }

    /// The inner ring under the core schedule: the core machine.
    pub type KoalaBearPoseidon2 = KoalaBearPoseidon2Ring<WHIR_PROFILE_CORE>;

    /// The inner ring under the compress schedule: the recursion machines
    /// (normalize, compose, shrink).
    pub type KoalaBearPoseidon2Compress = KoalaBearPoseidon2Ring<WHIR_PROFILE_COMPRESS>;

    /// The inner ring under the shrink schedule: the shrink machine.
    pub type KoalaBearPoseidon2Shrink = KoalaBearPoseidon2Ring<WHIR_PROFILE_SHRINK>;

    /// A shard proof of ring `P` as a shard proof of ring `Q`.  The two rings
    /// share the field, the hash and the commitment type, so the proof's data
    /// is the same; only the WHIR schedule a verifier must check it under
    /// differs, and that is the caller's to keep straight.
    pub fn retype_shard_proof<const P: u8, const Q: u8>(
        proof: crate::ShardProof<KoalaBearPoseidon2Ring<P>>,
    ) -> crate::ShardProof<KoalaBearPoseidon2Ring<Q>> {
        crate::ShardProof {
            public_values: proof.public_values,
            jagged_shard_proof: proof.jagged_shard_proof,
            global_chain_lane: proof.global_chain_lane,
        }
    }

    /// A verifying key of ring `P` as one of ring `Q`; see
    /// [`retype_shard_proof`].
    pub fn retype_vk<const P: u8, const Q: u8>(
        vk: crate::StarkVerifyingKey<KoalaBearPoseidon2Ring<P>>,
    ) -> crate::StarkVerifyingKey<KoalaBearPoseidon2Ring<Q>> {
        crate::StarkVerifyingKey {
            commit: vk.commit,
            pc_start: vk.pc_start,
            chip_information: vk.chip_information,
            chip_ordering: vk.chip_ordering,
        }
    }

    impl<const P: u8> KoalaBearPoseidon2Ring<P> {
        #[must_use]
        pub fn new() -> Self {
            let perm = my_perm();
            let hash = MyHash::new(perm.clone());
            let compress = MyCompress::new(perm.clone());
            let val_mmcs = ValMmcs::new(hash, compress, 0);
            let dft = Dft::default();
            let fri_config = default_fri_config();
            let pcs = Pcs::new(dft, val_mmcs, fri_config.clone());
            Self { pcs, perm, fri_config, config_type: KoalaBearPoseidon2Type::Default }
        }

        #[must_use]
        pub fn compressed() -> Self {
            let perm = my_perm();
            let hash = MyHash::new(perm.clone());
            let compress = MyCompress::new(perm.clone());
            let val_mmcs = ValMmcs::new(hash, compress, 0);
            let dft = Dft::default();
            let fri_config = compressed_fri_config();
            let pcs = Pcs::new(dft, val_mmcs, fri_config.clone());
            Self { pcs, perm, fri_config, config_type: KoalaBearPoseidon2Type::Compressed }
        }

        #[must_use]
        pub fn ultra_compressed() -> Self {
            let perm = my_perm();
            let hash = MyHash::new(perm.clone());
            let compress = MyCompress::new(perm.clone());
            let val_mmcs = ValMmcs::new(hash, compress, 0);
            let dft = Dft::default();
            let fri_config = ultra_compressed_fri_config();
            let pcs = Pcs::new(dft, val_mmcs, fri_config.clone());
            Self { pcs, perm, fri_config, config_type: KoalaBearPoseidon2Type::UltraCompressed }
        }

        /// Get a reference to the FRI configuration.
        pub fn get_fri_config(&self) -> &FriParameters<ChallengeMmcs> {
            &self.fri_config
        }
    }

    impl<const P: u8> Clone for KoalaBearPoseidon2Ring<P> {
        fn clone(&self) -> Self {
            // Copy the already resolved parameters: re-calling a constructor
            // would change the mode (ultra-compressed) and re-read `FRI_QUERIES`.
            let perm = self.perm.clone();
            let hash = MyHash::new(perm.clone());
            let compress = MyCompress::new(perm.clone());
            let val_mmcs = ValMmcs::new(hash, compress, 0);
            let fri_config = self.fri_config.clone();
            let pcs = Pcs::new(Dft::default(), val_mmcs, fri_config.clone());
            Self { pcs, perm, fri_config, config_type: self.config_type }
        }
    }

    impl<const P: u8> Default for KoalaBearPoseidon2Ring<P> {
        fn default() -> Self {
            Self::new()
        }
    }

    /// Implement serialization manually instead of using serde to avoid cloning the config.
    ///
    /// The wire form is only the marker (kept byte-for-byte), so the selected
    /// mode and parameters are NOT carried: `Deserialize` always rebuilds
    /// [`KoalaBearPoseidon2Ring::new`].  A `Compressed` config therefore comes
    /// back as the default one, and the caller must rebuild it with the same
    /// constructor.  The `UltraCompressed` mode, which no production path
    /// uses, refuses to serialize rather than silently change mode.
    impl<const P: u8> Serialize for KoalaBearPoseidon2Ring<P> {
        fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
        where
            S: serde::Serializer,
        {
            if self.config_type == KoalaBearPoseidon2Type::UltraCompressed {
                return Err(serde::ser::Error::custom(
                    "the ultra-compressed config cannot be serialized: the wire form drops the mode",
                ));
            }
            std::marker::PhantomData::<KoalaBearPoseidon2Ring<P>>.serialize(serializer)
        }
    }

    impl<const P: u8> From<std::marker::PhantomData<KoalaBearPoseidon2Ring<P>>>
        for KoalaBearPoseidon2Ring<P>
    {
        fn from(_: std::marker::PhantomData<KoalaBearPoseidon2Ring<P>>) -> Self {
            Self::new()
        }
    }

    impl<const P: u8> StarkGenericConfig for KoalaBearPoseidon2Ring<P> {
        type Val = KoalaBear;
        type Domain = <Pcs as p3_commit::Pcs<Challenge, Challenger>>::Domain;
        type Pcs = Pcs;
        type Challenge = Challenge;
        type Challenger = Challenger;

        fn pcs(&self) -> &Self::Pcs {
            &self.pcs
        }

        fn challenger(&self) -> Self::Challenger {
            Challenger::new(self.perm.clone())
        }

        fn prep_commit(
            named_preprocessed_traces: &[(
                String,
                p3_matrix::dense::RowMajorMatrix<crate::jagged_pcs::JaggedVal>,
            )],
            pin: Option<crate::jagged::AreaPin>,
        ) -> Com<Self> {
            <Self::PrepPrecomputed as crate::config::PrepCommitRoot<Self>>::commit_root(
                &Self::prep_precompute(named_preprocessed_traces, pin),
            )
        }

        type PrepPrecomputed = crate::jagged_pcs::jagged::PrecomputedJaggedCommit;

        fn prep_precompute(
            named_preprocessed_traces: &[(
                String,
                p3_matrix::dense::RowMajorMatrix<crate::jagged_pcs::JaggedVal>,
            )],
            pin: Option<crate::jagged::AreaPin>,
        ) -> Self::PrepPrecomputed {
            let views =
                crate::jagged_pcs::jagged::views_over_traces(named_preprocessed_traces.to_vec());
            <Self as crate::config::WhirRing>::commit_multilinears(&views, pin)
        }
    }

    /// PREPROCESSED-trace setup commit for the inner
    /// (`KoalaBearPoseidon2`) core/compress/shrink config: stacked WHIR
    /// over the Poseidon2-KoalaBear `JaggedMmcs` (no two-adic coset LDE, so no
    /// `2^(TWO_ADICITY - log_blowup)` ceiling).  Mirrors `outer_prep_commit`
    /// (recursion-core, BN254 ring).  Returns the
    /// `JaggedMmcs::Commitment` — equal to `Com<KoalaBearPoseidon2>` since the
    /// inner `Pcs` is `TwoAdicFriPcs<_, _, InnerValMmcs, _>` and
    /// `JaggedMmcs == InnerValMmcs` (same Poseidon2-KoalaBear Merkle root).
    impl<const P: u8> crate::config::PrepCommitRoot<KoalaBearPoseidon2Ring<P>>
        for crate::jagged_pcs::jagged::PrecomputedJaggedCommit
    {
        /// The HASH-BOUND commitment: the raw WHIR root with the committed
        /// GEOMETRY folded in,
        /// `compress([root, hash(row_counts ++ column_counts)])` — the same
        /// binding the MAIN round uses.
        ///
        /// The geometry binding is what makes a verifying key say anything
        /// about the shape of what it committed: a verifier that cannot see
        /// the traces (the recursion circuit) pins the preprocessed row
        /// counts against this digest.  The raw root travels in the PROOF,
        /// and the verifier re-derives the digest from it.
        fn commit_root(&self) -> Com<KoalaBearPoseidon2Ring<P>> {
            let raw = crate::jagged_pcs::whir_commit_digest(&self.commit);
            let modified =
                crate::jagged_pcs::jagged_hash_bind_from_jagged_packing(raw, &self.packing);
            Com::<KoalaBearPoseidon2Ring<P>>::new(alloc::vec![modified])
        }
    }

    pub fn inner_prep_commit(
        chip_traces: &[(String, p3_matrix::dense::RowMajorMatrix<crate::jagged_pcs::JaggedVal>)],
        pin: Option<crate::jagged::AreaPin>,
    ) -> Com<KoalaBearPoseidon2> {
        <crate::jagged_pcs::jagged::PrecomputedJaggedCommit as crate::config::PrepCommitRoot<
            KoalaBearPoseidon2,
        >>::commit_root(&inner_prep_precompute(chip_traces, pin))
    }

    /// Same commit as [`inner_prep_commit`], keeping the WHIR prover data
    /// and jagged packing so the preprocessed round can be OPENED, not just
    /// observed.  See `StarkGenericConfig::PrepPrecomputed`.
    pub fn inner_prep_precompute(
        chip_traces: &[(String, p3_matrix::dense::RowMajorMatrix<crate::jagged_pcs::JaggedVal>)],
        pin: Option<crate::jagged::AreaPin>,
    ) -> crate::jagged_pcs::jagged::PrecomputedJaggedCommit {
        inner_prep_precompute_owned(chip_traces.to_vec(), pin)
    }

    /// [`inner_prep_precompute`] consuming the traces, for a caller done with
    /// them: the cells move into the commit's views with no copy.
    pub fn inner_prep_precompute_owned(
        chip_traces: Vec<(String, p3_matrix::dense::RowMajorMatrix<crate::jagged_pcs::JaggedVal>)>,
        pin: Option<crate::jagged::AreaPin>,
    ) -> crate::jagged_pcs::jagged::PrecomputedJaggedCommit {
        let chip_trace_views = crate::jagged_pcs::jagged::views_over_traces(chip_traces);
        <KoalaBearPoseidon2 as crate::config::WhirRing>::commit_multilinears(&chip_trace_views, pin)
    }

    impl<const P: u8> ZeroCommitment<KoalaBearPoseidon2Ring<P>> for Pcs {
        fn zero_commitment(&self) -> Com<KoalaBearPoseidon2Ring<P>> {
            DigestHash::from([Val::ZERO; DIGEST_SIZE]).into()
        }
    }

    // The inner (core / compress / shrink) configs prove via the WHIR
    // jagged-PCS over the Poseidon2-KoalaBear Merkle MMCS (`JaggedMmcs`), so
    // the generic WHIR cores can be driven through this trait.
    impl<const P: u8> crate::config::WhirRing for KoalaBearPoseidon2Ring<P> {
        const WHIR_PROFILE: crate::whir::jagged::WhirProfile = if P == WHIR_PROFILE_COMPRESS {
            crate::whir::jagged::WhirProfile::Compress
        } else if P == WHIR_PROFILE_SHRINK {
            crate::whir::jagged::WhirProfile::Shrink
        } else {
            crate::whir::jagged::WhirProfile::Core
        };

        fn prep_open_data(
            prep: &Self::PrepPrecomputed,
        ) -> &crate::jagged_pcs::jagged::PrecomputedJaggedCommitGeneric<Self::WhirMmcs> {
            prep
        }

        type WhirMmcs = crate::jagged_pcs::JaggedMmcs;

        fn whir_mmcs() -> Self::WhirMmcs {
            crate::jagged_pcs::jagged_mmcs()
        }

        fn digest_felts(
            commit: &<Self::WhirMmcs as p3_commit::Mmcs<crate::jagged_pcs::JaggedVal>>::Commitment,
        ) -> [crate::jagged_pcs::JaggedVal; 8] {
            crate::jagged_pcs::whir_commit_digest_felts(commit)
        }

        // `commit_multilinears` — the ring commit — is the trait DEFAULT
        // (this ring's `whir_mmcs()` and `WHIR_PROFILE` are what it reads).

        /// Ring-native jagged WHIR open.  `Self::WhirMmcs == JaggedMmcs` and
        /// `Self::Challenger == JaggedChallenger` CONCRETELY here, so the shared
        /// inner body takes both directly — no `Box<dyn Any>` / `downcast_mut`.
        fn prove_jagged_open(
            z_row: &[crate::InnerChallenge],
            rounds: alloc::vec::Vec<crate::jagged_pcs::jagged::JaggedOpenRound<'_, Self::WhirMmcs>>,
            challenger: &mut Self::Challenger,
        ) -> crate::shard_level::shard_proof::EvaluationProof {
            let bundle = crate::jagged_pcs::jagged::prove_jagged_rounds_with_profile(
                &rounds,
                z_row,
                challenger,
                Self::WHIR_PROFILE,
            );
            crate::shard_level::shard_proof::EvaluationProof::Bundle(bundle)
        }
    }
}

#[cfg(test)]
mod feed_forward_tests {
    use p3_commit::Mmcs;
    use p3_field::PrimeCharacteristicRing;
    use p3_koala_bear::{GenericPoseidon2LinearLayersKoalaBear, KoalaBear};
    use p3_matrix::{dense::RowMajorMatrix, Dimensions};
    use p3_poseidon2::GenericPoseidon2LinearLayers;
    use p3_symmetric::{CryptographicHasher, Permutation};
    use zkm_primitives::{poseidon2_init, POSEIDON2_ROUNDS_F, POSEIDON2_ROUNDS_P, RC_16_38};

    use super::*;

    type F = KoalaBear;
    type Lin = GenericPoseidon2LinearLayersKoalaBear;

    /// A tiny deterministic generator (no extra dependency).
    struct Lcg(u64);
    impl Lcg {
        fn felt(&mut self) -> F {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            F::from_u32(((self.0 >> 33) as u32) % 2_130_706_433)
        }
        fn digest(&mut self) -> [F; 8] {
            core::array::from_fn(|_| self.felt())
        }
    }

    type Mat = [[F; 16]; 16];

    /// The 16x16 matrix of a linear layer, by its action on the basis.
    fn matrix_of(layer: impl Fn(&mut [F; 16])) -> Mat {
        let mut m = [[F::ZERO; 16]; 16];
        for j in 0..16 {
            let mut e = [F::ZERO; 16];
            e[j] = F::ONE;
            layer(&mut e);
            for i in 0..16 {
                m[i][j] = e[i];
            }
        }
        m
    }

    fn invert(m: &Mat) -> Mat {
        let mut a = *m;
        let mut inv = [[F::ZERO; 16]; 16];
        for i in 0..16 {
            inv[i][i] = F::ONE;
        }
        for c in 0..16 {
            let p = (c..16).find(|&r| a[r][c] != F::ZERO).expect("invertible");
            a.swap(c, p);
            inv.swap(c, p);
            let d = a[c][c].inverse();
            for k in 0..16 {
                a[c][k] *= d;
                inv[c][k] *= d;
            }
            for r in 0..16 {
                if r != c && a[r][c] != F::ZERO {
                    let f = a[r][c];
                    for k in 0..16 {
                        let (x, y) = (a[c][k], inv[c][k]);
                        a[r][k] -= f * x;
                        inv[r][k] -= f * y;
                    }
                }
            }
        }
        inv
    }

    fn apply(m: &Mat, s: &[F; 16]) -> [F; 16] {
        core::array::from_fn(|i| (0..16).map(|j| m[i][j] * s[j]).sum())
    }

    /// Reference Poseidon2 and its inverse, from the repo's own constants.
    struct Ref {
        me: Mat,
        me_inv: Mat,
        mi: Mat,
        mi_inv: Mat,
    }
    impl Ref {
        fn new() -> Self {
            let me = matrix_of(|s| Lin::external_linear_layer(s));
            let mi = matrix_of(|s| Lin::internal_linear_layer(s));
            Self { me_inv: invert(&me), mi_inv: invert(&mi), me, mi }
        }
        fn forward(&self, mut s: [F; 16]) -> [F; 16] {
            let half = POSEIDON2_ROUNDS_F / 2;
            s = apply(&self.me, &s);
            for r in 0..half {
                for i in 0..16 {
                    s[i] = (s[i] + RC_16_38[r][i]).cube();
                }
                s = apply(&self.me, &s);
            }
            for r in half..half + POSEIDON2_ROUNDS_P {
                s[0] = (s[0] + RC_16_38[r][0]).cube();
                s = apply(&self.mi, &s);
            }
            for r in half + POSEIDON2_ROUNDS_P..POSEIDON2_ROUNDS_F + POSEIDON2_ROUNDS_P {
                for i in 0..16 {
                    s[i] = (s[i] + RC_16_38[r][i]).cube();
                }
                s = apply(&self.me, &s);
            }
            s
        }
        fn inverse(&self, mut s: [F; 16]) -> [F; 16] {
            // 3 * 1420470955 = 1 mod (p - 1): the cube root.
            let cbrt = |x: F| x.exp_u64(1_420_470_955);
            let half = POSEIDON2_ROUNDS_F / 2;
            for r in (half + POSEIDON2_ROUNDS_P..POSEIDON2_ROUNDS_F + POSEIDON2_ROUNDS_P).rev() {
                s = apply(&self.me_inv, &s);
                for i in 0..16 {
                    s[i] = cbrt(s[i]) - RC_16_38[r][i];
                }
            }
            for r in (half..half + POSEIDON2_ROUNDS_P).rev() {
                s = apply(&self.mi_inv, &s);
                s[0] = cbrt(s[0]) - RC_16_38[r][0];
            }
            for r in (0..half).rev() {
                s = apply(&self.me_inv, &s);
                for i in 0..16 {
                    s[i] = cbrt(s[i]) - RC_16_38[r][i];
                }
            }
            apply(&self.me_inv, &s)
        }
    }

    /// The old compressor: the truncated bare permutation.
    fn old_compress(perm: &InnerPerm, [l, r]: [[F; 8]; 2]) -> [F; 8] {
        let mut pre = [F::ZERO; 16];
        pre[..8].copy_from_slice(&l);
        pre[8..].copy_from_slice(&r);
        perm.permute(pre)[..8].try_into().unwrap()
    }

    #[test]
    fn reference_permutation_and_inverse_match_the_real_one() {
        let perm = poseidon2_init();
        let r = Ref::new();
        let mut g = Lcg(1);
        for _ in 0..8 {
            let x: [F; 16] = core::array::from_fn(|_| g.felt());
            assert_eq!(r.forward(x), perm.permute(x), "reference forward == the real permutation");
            assert_eq!(r.inverse(perm.permute(x)), x, "inverse rounds invert it");
        }
    }

    #[test]
    fn new_compression_differs_and_the_inverse_construction_fails() {
        let perm = poseidon2_init();
        let r = Ref::new();
        let mut g = Lcg(7);
        for _ in 0..8 {
            let (d, s, s2) = (g.digest(), g.digest(), g.digest());
            let pre = |suffix: [F; 8]| {
                let mut st = [F::ZERO; 16];
                st[..8].copy_from_slice(&d);
                st[8..].copy_from_slice(&suffix);
                r.inverse(st)
            };
            let (x, x2) = (pre(s), pre(s2));
            let split = |x: [F; 16]| -> [[F; 8]; 2] {
                [x[..8].try_into().unwrap(), x[8..].try_into().unwrap()]
            };
            assert_ne!(x, x2);
            // The attack on the OLD compressor: a chosen-output preimage and a collision.
            assert_eq!(old_compress(&perm, split(x)), d);
            assert_eq!(old_compress(&perm, split(x2)), d);
            // The same inputs under the NEW compressor hit neither.
            let (c, c2) = (compress_digests(&perm, split(x)), compress_digests(&perm, split(x2)));
            assert_ne!(c, d, "chosen-output preimage is gone");
            assert_ne!(c, c2, "the two-inverse collision is gone");
            assert_ne!(c, old_compress(&perm, split(x)), "new differs from old");
        }
    }

    #[test]
    fn compression_is_prefix_of_permutation_plus_input() {
        let perm = poseidon2_init();
        let mut g = Lcg(9);
        let (l, r) = (g.digest(), g.digest());
        let mut pre = [F::ZERO; 16];
        pre[..8].copy_from_slice(&l);
        pre[8..].copy_from_slice(&r);
        let post = perm.permute(pre);
        let expect: [F; 8] = core::array::from_fn(|i| post[i] + pre[i]);
        assert_eq!(compress_digests(&perm, [l, r]), expect);
        let c = FeedForwardCompress::<InnerPerm, 2, 8, 16>::new(perm);
        assert_eq!(c.compress([l, r]), expect);
    }

    /// Domain separation: a leaf of one block is `P(m || 0)[..8]`, which the old
    /// compressor reproduced as `C(m, 0)`; the feed-forward compressor does not.
    #[test]
    fn leaf_hash_and_compression_are_separated() {
        let perm = poseidon2_init();
        let hasher = InnerHash::new(perm.clone());
        let mut g = Lcg(11);
        let m = g.digest();
        let leaf: [F; 8] = hasher.hash_iter(m);
        let zero = [F::ZERO; 8];
        assert_eq!(old_compress(&perm, [m, zero]), leaf, "old: a leaf collides with C(m, 0)");
        assert_ne!(compress_digests(&perm, [m, zero]), leaf, "new: separated");
    }

    /// Merkle round trip on the real MMCS (packed commit, scalar verify).
    #[test]
    fn merkle_round_trip_and_tamper() {
        let perm = poseidon2_init();
        let mmcs = InnerValMmcs::new(InnerHash::new(perm.clone()), InnerCompress::new(perm), 0);
        let mut g = Lcg(13);
        for log_h in [1usize, 3, 6, 9] {
            let h = 1usize << log_h;
            let m = RowMajorMatrix::new((0..h * 5).map(|_| g.felt()).collect::<Vec<_>>(), 5);
            let (commit, data) = mmcs.commit_matrix(m);
            let dims = [Dimensions { width: 5, height: h }];
            for idx in [0, h / 2, h - 1] {
                let opening = mmcs.open_batch(idx, &data);
                mmcs.verify_batch(&commit, &dims, idx, (&opening).into()).unwrap();
                let mut bad = opening.clone();
                bad.opened_values[0][0] += F::ONE;
                assert!(mmcs.verify_batch(&commit, &dims, idx, (&bad).into()).is_err());
            }
        }
    }

    #[test]
    fn hash_bind_matches_the_compressor() {
        let mut g = Lcg(17);
        let raw = g.digest();
        let (rc, cc) = (vec![4usize, 8], vec![3usize, 5]);
        let hash = crate::jagged_pcs::jagged_geometry_hash(&rc, &cc);
        let perm = poseidon2_init();
        assert_eq!(
            crate::jagged_pcs::jagged_hash_bind_modified(raw, &rc, &cc),
            compress_digests(&perm, [raw, hash])
        );
    }

    /// Every constructor keeps the same effective config through `clone` and
    /// serde, including with an explicit `FRI_QUERIES` override set.
    #[test]
    fn config_clone_and_serde_keep_the_resolved_parameters() {
        use crate::koala_bear_poseidon2::KoalaBearPoseidon2Ring as R;
        type C = R<0>;
        let sig = |c: &C| {
            let f = c.get_fri_config();
            (f.log_blowup, f.num_queries, f.query_proof_of_work_bits)
        };
        let ctors: [(&str, fn() -> C); 3] =
            [("default", C::new), ("compressed", C::compressed), ("ultra", C::ultra_compressed)];
        for (name, mk) in ctors {
            let c = mk();
            let before = sig(&c);
            // Clone while the env override is set: must not re-read it.
            std::env::set_var("FRI_QUERIES", "7");
            let d = c.clone();
            let e = d.clone();
            std::env::remove_var("FRI_QUERIES");
            assert_eq!(sig(&d), before, "{name}: clone keeps parameters");
            assert_eq!(sig(&e), before, "{name}: clone of a clone keeps parameters");
            match name {
                "ultra" => {
                    assert_eq!(before.0, 3);
                    assert!(bincode::serialize(&c).is_err(), "ultra refuses to serialize");
                }
                _ => {
                    // Documented: the wire form carries only the marker, so the
                    // result is the default config.
                    let back: C = bincode::deserialize(&bincode::serialize(&c).unwrap()).unwrap();
                    assert_eq!(sig(&back), sig(&C::new()));
                }
            }
        }
        assert_eq!(sig(&C::compressed()).0, 2);
        assert_eq!(sig(&C::ultra_compressed()).1, 28);
    }
}
