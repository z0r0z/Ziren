use permutation::Poseidon2Degree3Cols;
use zkm_derive::AlignedBorrow;

pub mod air;
pub mod permutation;
pub mod trace;

/// The width of the permutation.
pub const WIDTH: usize = 16;

/// The rate of the permutation.
pub const RATE: usize = WIDTH / 2;

/// The number of external rounds.
pub const NUM_EXTERNAL_ROUNDS: usize = 8;

/// The number of internal rounds.
///
/// `zkm_primitives::POSEIDON2_ROUNDS_P` (30; see there why).  A literal so
/// that cbindgen can export it; the assertion below holds it to the host
/// permutation's, and the C++ trace generator and the gnark circuit must use
/// the same, or the AIR proves a different hash.
pub const NUM_INTERNAL_ROUNDS: usize = 30;
const _: () = assert!(
    NUM_INTERNAL_ROUNDS == zkm_primitives::POSEIDON2_ROUNDS_P
        && NUM_EXTERNAL_ROUNDS == zkm_primitives::POSEIDON2_ROUNDS_F
);

/// The total number of rounds.
pub const NUM_ROUNDS: usize = NUM_EXTERNAL_ROUNDS + NUM_INTERNAL_ROUNDS;

/// The number of columns in the Poseidon2 operation.
pub const NUM_POSEIDON2_OPERATION_COLUMNS: usize = std::mem::size_of::<Poseidon2Operation<u8>>();

/// A set of columns needed to compute the Poseidon2 operation.
#[derive(AlignedBorrow, Debug, Clone, Copy)]
#[repr(C)]
pub struct Poseidon2Operation<T: Copy> {
    /// The permutation.
    pub permutation: Poseidon2Degree3Cols<T>,
}
