//! zkm-primitives contains types and functions that are used in both zkm-core and zkm-zkvm.
//! Because it is imported in the zkvm entrypoint, it should be kept minimal.

use lazy_static::lazy_static;
use p3_field::PrimeCharacteristicRing;
use p3_koala_bear::{KoalaBear, Poseidon2KoalaBear};
use p3_poseidon2::{ExternalLayerConstants, Poseidon2};
//use p3_monty_31::{Poseidon2InternalLayerMonty31, Poseidon2ExternalLayerMonty31};

pub mod consts;
pub mod io;
pub mod types;

/// Full (external) rounds of the KoalaBear width-16 Poseidon2 permutation.
///
/// Every implementation of the permutation must use these counts and
/// [`RC_16_38_U32`]: the host hasher ([`poseidon2_init`]), the core machine's
/// Poseidon2 operation and precompile, the recursion `Poseidon2Wide` chip, its
/// C++ trace generator (`crates/recursion/core/include`) and the gnark circuit
/// (`crates/recursion/gnark-ffi/go/zkm/poseidon2`).  Otherwise an AIR proves a
/// different hash than the transcript and the Merkle commitments use.
pub const POSEIDON2_ROUNDS_F: usize = 8;

/// Partial (internal) rounds of the KoalaBear width-16 Poseidon2 permutation.
///
/// The Poseidon2 paper's round-number script (and Plonky3's) gives 20 for this
/// field, width and S-box degree, which already includes its 7.5% margin over
/// the 18 the attacks it models need.  30 keeps a wide margin over the
/// published algebraic attacks on reduced-round Poseidon2 (Groebner-basis and
/// resultant CICO solvers, subspace trails that linearize up to t - 1 = 15
/// partial rounds): at most 15 can be bypassed that way, and 15 non-linear
/// ones still remain, besides the 8 full rounds.  A partial round costs one
/// S-box, so 10 more cost little against the 8 * 16 of the full rounds.
pub const POSEIDON2_ROUNDS_P: usize = 30;

/// All rounds.
pub const POSEIDON2_NUM_ROUNDS: usize = POSEIDON2_ROUNDS_F + POSEIDON2_ROUNDS_P;

/// The round constants of the KoalaBear width-16 Poseidon2 permutation, one
/// row of 16 per round: rows `0..4` the initial full rounds, row `4 + r` the
/// partial round `r` (its constant is element 0; the other 15 are zero and
/// unused) and the last 4 rows the final full rounds.
///
/// Generated, not typed: `scripts/poseidon2_rc.py` runs Plonky3's
/// `poseidon2/generate_constants.py` (the Grain LFSR of the Poseidon paper,
/// seeded with GF(p), x^3, n = 31, t = 16, R_F = 8, R_P = 30) after checking
/// that the same generator with Plonky3's default (8, 20) reproduces Plonky3's
/// literal KoalaBear constants.
pub const RC_16_38_U32: [[u32; 16]; POSEIDON2_NUM_ROUNDS] = [
    [0x7db8413c, 0x44479339, 0x16ce6d84, 0x2ab6ded0, 0x05a501d9, 0x238bb5fc, 0x038f04ec, 0x4175c782, 0x46c385e1, 0x2f1c22c9, 0x36c7271b, 0x6e9a9af1, 0x23c3a8b4, 0x0c4d45a8, 0x6e7378c8, 0x08b0860e],
    [0x000d1e38, 0x4eab8705, 0x2fb2b564, 0x2ac2ff19, 0x19766480, 0x72188b0d, 0x1e7bb519, 0x60fb4e77, 0x2ba3f580, 0x53020523, 0x48049242, 0x2e2c47a4, 0x25541a9f, 0x1e8070a2, 0x4465c719, 0x40e413d3],
    [0x5c3a271b, 0x7d3d4cd5, 0x31aa4e16, 0x589d1345, 0x5035225b, 0x577e7080, 0x1523e153, 0x57ee4307, 0x234016cc, 0x40c0b07a, 0x1e3c85a8, 0x48a5f68e, 0x10eba1d8, 0x4ec09a74, 0x7dcd5b04, 0x7b3860c3],
    [0x0ca154d1, 0x551f946b, 0x1b49fcd8, 0x5e71aecf, 0x72f3acdd, 0x7a6242ee, 0x322720fa, 0x03a37cca, 0x6c5f3d9b, 0x5735b473, 0x6958b790, 0x543b326d, 0x0d62fddd, 0x32346893, 0x1c184c9a, 0x673d527d],
    [0x30b0b222, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000],
    [0x0e57ab72, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000],
    [0x3480f4f0, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000],
    [0x29f79467, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000],
    [0x7834871e, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000],
    [0x12eae97d, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000],
    [0x27c7ce6a, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000],
    [0x1eafa036, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000],
    [0x78f86136, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000],
    [0x5ad1d98f, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000],
    [0x2f642d86, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000],
    [0x3e54f344, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000],
    [0x722d99db, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000],
    [0x3fa09afc, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000],
    [0x51816f30, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000],
    [0x0451e873, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000],
    [0x4dbd3a31, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000],
    [0x654d8de8, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000],
    [0x35f714c2, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000],
    [0x4e496142, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000],
    [0x5e413972, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000],
    [0x214d144f, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000],
    [0x67d0e83d, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000],
    [0x6ddabe76, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000],
    [0x4cb375f5, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000],
    [0x7702c19e, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000],
    [0x04daa855, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000],
    [0x435f0a7e, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000],
    [0x5064a54c, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000],
    [0x7e8e763b, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000],
    [0x04f7aea7, 0x6ae8967a, 0x7083723f, 0x64cc505e, 0x421d748e, 0x10a3d384, 0x1924482a, 0x6ab703a2, 0x6bbbb928, 0x3200a7de, 0x2b3442f4, 0x13f051ab, 0x23f96a78, 0x1e156670, 0x42ee365a, 0x62a4be05],
    [0x3055e006, 0x3c8d2b01, 0x55a3e0ed, 0x046e8ffa, 0x48c0ed22, 0x52ddd837, 0x1cebb2f8, 0x08f85c96, 0x3f587558, 0x70d22bd8, 0x09e5f3a5, 0x12ce579b, 0x0e269706, 0x0597937c, 0x6d55f8b3, 0x6a4efb2a],
    [0x4981a3bf, 0x3e5ca65d, 0x297e0dda, 0x22271078, 0x0ab7c215, 0x3cda66a3, 0x6024486b, 0x23bf528c, 0x21e87ecd, 0x330acad4, 0x1cb7fb8a, 0x2b4eb2ec, 0x2f8305a5, 0x1c60509e, 0x55db7397, 0x6726c7b0],
    [0x24a90817, 0x33ba6587, 0x14f64adc, 0x4736aa09, 0x680d93b5, 0x6540d27f, 0x0d5c8ae5, 0x3d61fe4d, 0x3a87f66b, 0x632f8200, 0x7ec808c0, 0x7cb529fc, 0x4b960261, 0x361c330d, 0x0e26dced, 0x5afba024],
];

lazy_static! {
    /// [`RC_16_38_U32`] as field elements.
    pub static ref RC_16_38: [[KoalaBear; 16]; POSEIDON2_NUM_ROUNDS] =
        RC_16_38_U32.map(|row| row.map(KoalaBear::from_u32));
}

pub fn poseidon2_init() -> Poseidon2KoalaBear<16> {
    const ROUNDS_F: usize = POSEIDON2_ROUNDS_F;
    const ROUNDS_P: usize = POSEIDON2_ROUNDS_P;
    let round_constants = RC_16_38.to_vec();
    let internal_start = ROUNDS_F / 2;
    let internal_end = (ROUNDS_F / 2) + ROUNDS_P;
    let internal_round_constants =
        round_constants[internal_start..internal_end].iter().map(|row| row[0]).collect::<Vec<_>>();

    let external_round_constants = ExternalLayerConstants::new(
        round_constants[..internal_start].to_vec(),
        round_constants[internal_end..].to_vec(),
    );
    Poseidon2::new(external_round_constants, internal_round_constants)
}

use p3_symmetric::{CryptographicHasher, PaddingFreeSponge};

pub fn poseidon2_hash(input: Vec<KoalaBear>) -> [KoalaBear; 8] {
    POSEIDON2_HASHER.hash_iter(input)
}

/// The canonical single-felt digest of a
/// preprocessed chip NAME, folded into `vk.hash` (alongside the preprocessed
/// width) in place of the per-prep-domain height block.  Used by the
/// host (prover/src/types.rs), the host-verifier (verifier/src/stark/mod.rs),
/// and WITNESSED for the in-circuit fold (recursion witness) — all three MUST
/// agree, so the encoding lives here.  `poseidon2(name bytes as felts)[0]`.
pub fn prep_chip_name_digest(name: &str) -> KoalaBear {
    let bytes: Vec<KoalaBear> = name.as_bytes().iter().map(|&b| KoalaBear::from_u8(b)).collect();
    poseidon2_hash(bytes)[0]
}

pub fn poseidon2_hasher() -> PaddingFreeSponge<Poseidon2KoalaBear<16>, 16, 8, 8> {
    let hasher = poseidon2_init();
    PaddingFreeSponge::<Poseidon2KoalaBear<16>, 16, 8, 8>::new(hasher)
}

lazy_static! {
    pub static ref POSEIDON2_HASHER: PaddingFreeSponge::<Poseidon2KoalaBear<16>, 16, 8, 8> =
        poseidon2_hasher();
}

/// Append a single deferred proof to a hash chain of deferred proofs.
pub fn hash_deferred_proof(
    prev_digest: &[KoalaBear; 8],
    vk_digest: &[KoalaBear; 8],
    pv_digest: &[KoalaBear; 32],
) -> [KoalaBear; 8] {
    let mut inputs = Vec::with_capacity(48);
    inputs.extend_from_slice(prev_digest);
    inputs.extend_from_slice(vk_digest);
    inputs.extend_from_slice(pv_digest);
    poseidon2_hash(inputs.to_vec())
}

/// Known answers of the (8, 30) permutation, computed by Plonky3's Python
/// reference permutation (`poseidon2_permutation` in
/// poseidon2/generate_constants.py, run by `scripts/poseidon2_rc.py`) with
/// the Grain constants and Plonky3's KoalaBear M_E and internal diagonal,
/// independently of the Rust code.
pub const POSEIDON2_KAT_16: [([u32; 16], [u32; 16]); 3] = [
    ([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], [1641899840, 1231373634, 580561860, 997178538, 740310451, 656282341, 1915602958, 134333836, 2004367245, 2095272468, 1252954746, 1568674048, 600519675, 2075295688, 613519865, 2091774704]),
    ([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1188758307, 1146673987, 1383177796, 2016101600, 553375387, 518294897, 602401861, 1274055561, 2071490890, 1611587856, 932475900, 1269362747, 795610799, 762773948, 294680648, 790706678]),
    ([2130706432, 2130706431, 2130706430, 2130706429, 2130706428, 2130706427, 2130706426, 2130706425, 2130706424, 2130706423, 2130706422, 2130706421, 2130706420, 2130706419, 2130706418, 2130706417], [809608587, 1273545733, 1830114168, 73003168, 1638346785, 1295191090, 1764045252, 166731545, 355970117, 1961171726, 856873743, 1436109878, 827752712, 1526688621, 1964055505, 1045900401]),
];

#[cfg(test)]
mod poseidon2_kat {
    use p3_field::PrimeField32;
    use p3_symmetric::Permutation;

    use super::*;


    #[test]
    fn poseidon2_init_matches_reference_permutation() {
        let perm = poseidon2_init();
        for (input, output) in POSEIDON2_KAT_16 {
            let mut state = input.map(KoalaBear::from_u32);
            perm.permute_mut(&mut state);
            assert_eq!(state.map(|x| x.as_canonical_u32()), output);
        }
    }

    #[test]
    fn table_layout() {
        assert_eq!(POSEIDON2_ROUNDS_F, 8);
        assert_eq!(RC_16_38_U32.len(), POSEIDON2_ROUNDS_F + POSEIDON2_ROUNDS_P);
        for row in &RC_16_38_U32 {
            assert!(row.iter().all(|&x| x < KoalaBear::ORDER_U32));
        }
        for row in &RC_16_38_U32[4..4 + POSEIDON2_ROUNDS_P] {
            assert!(row[1..].iter().all(|&x| x == 0));
        }
    }
}
