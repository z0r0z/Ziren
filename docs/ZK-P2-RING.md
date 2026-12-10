# The zk Poseidon2-KoalaBear ring

This is the first step of the "zk inside, plain outside" recursion path. The zero-knowledge shard proof that the
Keccak zk shrink makes (`ZkCompactShrink<Keccak256Suite>`) is now also made over Poseidon2-KoalaBear: same
random rows, masked sumchecks and hiding WHIR, but with Merkle trees and a transcript that the recursion
machine's `poseidon2_wide` chip computes. A recursion program can therefore verify it later. The Keccak ring
cannot be verified that way, because the machine has no Keccak chip.

## What changed (branch `zk-p2`, off `zk-main` e8f7f17)

- `crates/pcs/src/zk_p2.rs`: the new ring.
  - `ZkPoseidon2` is the production ring. It holds the same `Pcs` type as `KoalaBearPoseidon2`.
    - `WhirMmcs = JaggedMmcs`: the inner ring's Poseidon2-KoalaBear Merkle tree, with
      `PaddingFreeSponge<Poseidon2<16>, 16, 8, 8>` leaves and `FeedForwardCompress<_, 2, 8, 16>` nodes
      (`C(L, R) = prefix_8(P(x) + x)`, `x = L || R`; see `kb31_poseidon2.rs`). The measurements below
      were taken at an earlier commit and schedule: sizes, heights, query counts and the key id there
      do not describe the final release.
    - `WHIR_PROFILE = ZkPoseidon2`, a new profile whose schedule is `zk_compact_whir_config`.
    - The preprocessed commitment in the key is the raw root, as on the Keccak zk ring, so
      `vk_commit_is_preceding_root` returns `Some(==)`.
    - `digest_felts` is the root itself: eight felts, with no projection hash.
  - `ZkPoseidon2Challenger` wraps the inner ring's `DuplexChallenger<KoalaBear, Poseidon2<16>, 16, 8>` with
    `my_perm()` in a new type, with the same absorbs and squeezes. A zero-bit grind observes nothing and
    returns zero.
    - It is a distinct type on purpose. The shard prover and verifier route by
      `TypeId::of::<SC::Challenger>() == JaggedChallenger`, and that route is the plain inner ring
      (geometry-bound commitments, a bundle opening). A zk shard must take the zk route: raw roots, a byte
      opening and the strict decoder.
    - With `ZK_TLOG` set it logs `TLOG O <felt>` for each absorbed element and `TLOG W <felt>` for each
      squeezed base element.
  - `ZkP2VerifierData` and `zk_p2_key_digest`: the trusted key, with a SHA-256 digest under the domain tag
    `ziren-zk-poseidon2-key-v1`. The digest binds the same parameters as the Keccak key digest.
  - Test rings `ZkPoseidon2Fixed`, `...Recording` and `...Replay`. `shrink/fixed.rs` gains the eight-felt
    commitment observations and `RecordingP2Challenger`.
- `whir/jagged.rs`: `WhirProfile::ZkPoseidon2`, which `is_zk()` covers.
- `crates/prover/src/shrink/zk_p2.rs`:
  - `ShrinkStrategy for ZkPoseidon2`, with the same recursion program as the Keccak zk shrink
    (`zk_compact_shrink_program`, `ReduceToStatement`).
  - `decode_zk_p2_strict`.
  - `verify_zk_p2_with` and `verify_zk_p2_for_digest`. These are the twins of the Keccak verifiers and keep
    every check: the trusted key id, the whole public-value vector equal to the statement, a single-root
    opening, the zk shard verifier and the root digest.
- Examples:
  - `zk_p2_wrap` proves, measures and verifies.
  - `zk_p2_oracle` gives the ACCEPT/REJECT verdict and, with `ZK_TLOG` and `ZK_STAGES`, the stage dumps.
  - `zk_p2_export_air` writes `zk_machine.json`.
- The stage hooks from `starfish/e2e/zk/stage-hooks.diff` are applied. They are env-gated, so verification
  is unchanged when the variables are unset.
- Tests:
  - `whir::zk` tests run under both rings (`tests`, `tests_p2`), with a macro over the Merkle tree and the
    transcript.
  - The recursion zk suites (`zk_tests.rs`, `zk_tests_hooked.rs`) are included once per ring:
    `zk_tests_keccak` and `zk_tests_p2`. These cover the round trip, every mutation, violations on real rows,
    random rows, the fixed-challenge linear leakage, the dishonest provers, the real-transcript leakage and
    bit flips by field.
  - New `zk_p2` unit tests: the newtype equals the duplex, a zero-bit grind, and that the key digest binds
    the key.

## Measured: one zk wrap of a real compress root (`/root/zk/input/proof.bin`)

Box: 64 cores, shared with another agent's 74 GB prover. The run used `RAYON_NUM_THREADS=32`.

| | Poseidon2 zk wrap | Keccak zk shrink (earlier run, out_c) |
|---|---|---|
| proof (bincode, key + shard) | 330,385 B | 324,421 B |
| opening (hiding WHIR + jagged) | 245,574 B | 239,610 B |
| prove | 748.7 s (32 threads, shared box) | 215 s (64 threads) |
| peak RSS | 8.49 GiB | 8.96 GiB |
| native verify | 38 ms | 27 ms |

Breakdown of the 329,825-byte shard proof:

| part | bytes |
|---|---|
| public values | 1,000 |
| LogUp-GKR | 66,245 |
| zerocheck | 3,412 |
| openings | 12,252 |
| chip heights | 188 |
| opening | 245,574 |

The key is 560 bytes.

Chip heights. Each committed height includes 10 random rows.

| chip | height |
|---|---|
| BaseAlu | 38,218 |
| ExtAlu | 64,650 |
| MemoryConst | 266 |
| MemoryVar | 41,546 |
| Poseidon2WideDeg3 | 7,562 |
| PublicValues | 26 |
| Select | 28,810 |

WHIR:

- Committed area: 6,291,456 cells in 6 stripes.
- 3 folded oracles after the first.
- Queries per oracle: 74, 25, 18 and 16 (70,456 + 26,208 + 18,296 + 15,752 bytes of openings).
- The final vector has 53 entries.

The query counts are the zk compact schedule's, unchanged. They were tuned for Keccak paths. Poseidon2
leaves and paths cost the same bytes per felt here, but they cost different work in a recursion verifier, so
the schedule is the first thing to tune for the circuit.

Key id: `bd7474948d2a6f8510a77d1d06bd6bd4e13916e59e36554e7785ba5b5928cbb9`.

Statement digest: `07ba6994db1810971d5ac01f0c9cde852f7c6927e168ecabac2b7e516524ac2e`.

The strict decoder plus `verify_zk_p2_for_digest` accept the proof. The following are refused: a trailing
byte, a wrong digest, and bit flips in the public values, the shard and four places in the opening.

The stage dumps are on the box in `/root/zk/p2-stages`: `transcript.log`, `opening_in.json`,
`reduction_out.json`, `whir_in.json` and `zk_machine.json`. The proof and its inputs are in
`/root/zk/p2-out`. The JSON uses the Keccak dumps' format. The transcript log is per felt, not per byte, so
the Keccak `transcript.py split` does not replay it.

## What a recursion-circuit verifier for this proof must implement

The spec is the native code. Its entry points are `ZKMProver::verify_zk_p2_for_digest` and then
`StarkMachine::verify` → `shard_level::zk_verifier::verify_shard_zk`. In order:

1. **Statement.**
   - The public-value vector must equal `zk_shrink_statement_for_digest(app_vk, digest)`: the
     committed-value digest bytes, `zkm_vk_digest`, `vk_root`, exit code 0, both flags 1, and every other
     slot 0.
   - The root digest must hold: `is_root_public_values_valid`, which is the Poseidon2 hash of the root
     public values.
   - The key is pinned as constants of the circuit: the preprocessed root (8 felts), `pc_start`, and the chip
     information and order. The SHA-256 key id is a host convenience. The circuit pins the values themselves.
2. **Shape.**
   - One shard and no global proofs.
   - The heights name exactly the machine's 7 chips, and each height is at most `2^max_log_row_count`.
   - The canonical-encoding rules of `check_canonical_shard`, which in a circuit become "these fields are not
     witnessed":
     - no `next` rows and no permutation openings;
     - one quotient entry, equal to the height's bits;
     - a zero cumulative sum and `log_degree = ceil(log2 h)`;
     - the main original commitment equal to the main commitment;
     - all other counts empty.
   - The constrained height is the committed height minus 10 random rows. A chip without main columns must
     be exactly its preprocessed height. A chip's preprocessed height must equal its constrained height.
3. **Prologue transcript.** Starting from a fresh duplex sponge with `my_perm()`, absorb in this order:
   - the key (`observe_into`);
   - the public values;
   - the main commitment: the 8-felt root itself;
   - the chip count;
   - for each chip: height, name length, name bytes.
4. **LogUp-GKR, zk** (`row_gkr::zk::verify_logup_gkr_zk_host`). This includes:
   - the grinding check (a zero witness at zero bits);
   - the masked rounds;
   - the virtual leaves on the random rows;
   - the cell claims it returns.
5. **Zerocheck, zk** (`zk_zerocheck::verify_zerocheck_zk_host`):
   - the univariate skip message, the masked multilinear rounds, the claimed sum and the final evaluation;
   - the AIR constraints evaluated at `z*` for the 7 chips (the RPN in `zk_machine.json`);
   - the mask claim.
6. **Opening** (`verify_zk_opening`, then `jagged_zk::verify_jagged_inner_zk`):
   - Bundle-level rules:
     - The bundle is the canonical msgpack. In a circuit it is a typed witness.
     - The commit's shape is its area's.
     - The commitment equals the observed main commitment.
     - The rounds (preprocessed, then main) are the machine's.
     - The preprocessed root is the key's.
   - Cross-bind the openings with `z_col`.
   - The masked jagged reduction (`q_at_z = 0`).
   - The **full** jagged-eval sumcheck (`verify_jagged_evaluation_full`), not a trusted value.
7. **Hiding WHIR** (`whir::zk::verify_zk_whir_rounds`, profile `ZkPoseidon2`):
   - the blinded stripe values and the mask sums;
   - the batching grind;
   - per round: Poseidon2 Merkle paths of the queried leaves against each commitment (`JaggedMmcs`), OOD
     answers, fold sumcheck messages, fold grinds and query grinds;
   - the final vector and the final queries.

   Every grind uses `check_witness_canonical`: at zero bits only the zero witness passes.
8. **Degenerate challenges** are rejections. The honest prover re-proves on them (`ZK_SHRINK_ATTEMPTS`).

Transcript primitives are those the recursion machine already has for the inner ring: the duplex sponge,
observe felt, sample felt, sample ext (5 base samples), and sample bits (low bits of one base sample). The new
pieces for the circuit are steps 4 to 7 in their masked forms, and the stage dumps give their per-stage
inputs and outputs as test vectors.
