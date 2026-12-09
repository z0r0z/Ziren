# Why the OOD answers can skip the fresh seed block

This note covers the zero-knowledge stacked WHIR opening in `crates/pcs/src/whir/zk.rs`, at commit `bccc9c9` on branch `zk-main`.
Line numbers refer to that file unless another file is named.
Every claim below was checked against the code, not against its comments.
No Rust was compiled or run for this note.
The stage sizes in §2 were worked out by hand-porting the logic of `zk_stages` and `zk_compact_whir_config` to a script, not by running them.
The census (`crates/prover/scripts/soundcalc_params.rs`) prints the real values and should agree.

## 1. Verdict

**Soundness: sound.**
In every round, the out-of-domain (OOD) answers on the new oracle cover its main and auxiliary blocks but not its fresh seed block.
This is sound because none of the constraints that a round hands to the next stage puts any weight on that block.
Two codewords that differ only in their seeds therefore look the same to every check the round makes.
The seeds are fixed by the Merkle root, and they are checked by the next round's queries, which read whole rows.
The round's soundness error has the same form as WHIR's, with the OOD term taken over main and aux only.

**Hiding: hiding.**
The OOD answers are hidden by the uniform pad at the end of the auxiliary block.
The query openings are hidden by the seeds.
Leaving the seeds out of the OOD keeps those two sources of randomness apart.
Putting the seeds into the OOD would not leak them either, so hiding is not why they are left out.
Judging from the code, the reason is verifier cost: the verifier holds no weight for the seed block at all (§4).

**Two findings near the question.** Neither breaks the protocol today.

- **F1. One direction the OOD answer cannot see.**
  The answer is `⟨eq(pt), main⟩ + ⟨eq(pt_aux)[..aux_len], aux⟩`.
  When `aux_len` is a power of two, it gives the same value for `(main + c·1, aux − c·1)` as for `(main, aux)`, for every `c`.
  This happens in the shipped schedule: the last folded oracle has `aux_len = 64` at `lsh = 21`.
  There, telling candidates apart depends on the claim weight carried into the oracle.
  That weight separates the blind direction except with probability about `5/|EF| ≈ 2^-152`.
  That term is not in the budget, and it holds only because of where the stage masks sit.
  §3.6 has the details and §6.4 a fix.
- **F2. The base case's `γ⋆` is not budgeted.** This is outside the question.
  Combining the mask row with the fold is a proximity-gap step on two functions.
  By the code's own formula (`fold_soundness_bits_at`) it is worth about 107.6 bits at the last oracle.
  No grinding comes before `γ⋆`, and `ZkErrors` counts it as one unit of `1/|EF|`.
  See §8.

## 2. The layout

### 2.1 Rows and messages

A stage `t` oracle (`ZkStage`, lines 129-189) has the following shape:

- `w = 2^k` rows.
- Each row has `T` seed coefficients, then `ℓ` main coefficients, then `a` auxiliary coefficients.
  Row `b` is the polynomial
  `p_b(X) = Σ_{q<T} s_{q,b} X^q + X^T·Σ_{q<ℓ} m_{q,b} X^q + X^{T+ℓ}·Σ_{q<a} x_{q,b} X^q`.
- Message entry `q·w + b` is coefficient `q` of row `b`.
  The message therefore lists, in this order:
  - the seed block, `[0, T·w)` (`main_offset`, line 155);
  - the main block (`aux_offset`, line 159);
  - the auxiliary block.
- Each row is encoded on `2^domain_log` points; the domain size and the rate are set in `zk_stages`, lines 199-247.

The folding sumcheck (`WhirFolder::fold_variables`, `sumcheck.rs`) folds the low `k` bits of the index, which means it folds the rows.
After round `s` with challenges `γ`, `folded[q] = Σ_b eq(γ, b)·msg[q·w + b]`.
These are the coefficients of the folded polynomial `F = Σ_b eq(γ, b)·p_b`, in the order (folded seeds `T`, folded main `ℓ`, folded aux `a`).
The folded weight `fw` is folded the same way.

### 2.2 What the next oracle holds (`next_message`, lines 638-658)

| Block of stage `s+1` | Contents | Line |
|---|---|---|
| seed block `B_{s+1} = [0, T'·w')` | fresh uniform elements | 643 |
| main block | folded main of stage `s` | 644-645 |
| aux `[0, 2w')` | this stage's own mask coordinates `ŝ_0(b)`, `ŝ_1(b)` | 648-651 |
| aux `[2w', 2w'+a)` | folded aux of stage `s` | 653 |
| aux `[2w'+a, 2w'+a+T)` | folded **seeds** of stage `s` ("carried seeds") | 654 |
| aux rest | uniform pad, at least `ood_samples` elements (`zk_stages` 219-223) | 655-656 |

Write `Φ_s` for the map that reads `F`'s coefficients back out of the next message: carried seeds, then main, then carried aux.
**`Φ_s` reads nothing from `B_{s+1}`, from the stage masks, or from the pad.**

Stage 0 is the input oracle `G` and works differently:

- Its seed block is `Σ_j λ^j·seeds_j` over the main round's stripes (792-798).
- Preprocessed stripes have zero seeds (577-583).
- Its main block is the λ-combination of the stripes (799-809).
- Its aux block is `λ^L·(masks, mask region)` (810-813).
- There is no OOD on stage 0 (`starting_ood_samples == 0`, asserted at 721-724 and checked at 1112).

At the last folded oracle (`s + 2 == n`), the prover also commits one uniform mask row `g`.
It has full row length and sits as a second matrix in the same tree (927-930).

### 2.3 The shipped schedule (`zk_compact_whir_config(21)`)

These figures are worked out by hand from `zk_stages` and `zk_compact_whir_config`, with `EF_DIM = 5`, `ZK_MASK_CELLS = 2^14`, folds `[4,4,4,4]`, two OOD samples per committed round and Johnson multiplicity `m = 3`.

| stage | rows `w` | queries `t` | seeds `T` | main_len | aux / aux_len | carried | pad | log 1/ρ | list bound `log2 ℓ` | OOD on it |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 (`G`) | 16 | 37 | 38 | 2^21 | 1034 / 16544 | 0 | - | 5.99 | 4.80 | none |
| 1 | 16 | 25 | 26 | 2^17 | 70 / 1120 | 1072 | 6 | 8.98 | 6.30 | round 0, 2 samples |
| 2 | 16 | 18 | 19 | 2^13 | 9 / 144 | 96 | 12 | 11.92 | 7.77 | round 1, 2 samples |
| 3 (last, + `g`) | 16 | 16 | 17 | 2^9 | 4 / **64** | 28 | 15 | 13.27 | 8.44 | round 2, 2 samples |

The pad column is recomputed from the current `zk_stages` (pad = `aux·w − 2·w − carried`: 6, 12, 15 at stages 1-3 for `zk_compact_whir_config(21)`); the other columns are the earlier hand-worked figures and were not re-derived (the shipped schedule has since changed seeds and the F1 extra row).

The list bound is `ℓ ≤ (m + ½)/√ρ`.
This is the `list` term of `fold_soundness_bits_at` (line 1494), at the rate the query accounting uses (`bits_per_query_johnson_at`, 1479-1481).
The query phases are worth 129.55, 133.73, 130.31 and 129.62 bits, grinding included.

## 3. Soundness, step by step

### 3.1 Notation and the state between rounds

- `C_t` is the `w_t`-interleaved Reed–Solomon code on `2^{domain_log_t}` points, with rows of degree less than `coefficients_t`.
- `ρ_t` is its rate.
- `δ_t = 1 − √ρ_t·(1 + 1/2m)` is the proximity the query accounting uses.
- `ℓ_t` is the list size at `δ_t`.

As in WHIR, the state after round `s` is the oracle `f_{s+1}`, a weight `W_{s+1}` on its message and a value `σ_{s+1}`.
The state is **bad** if `f_{s+1}` is `δ_{s+1}`-far from the constrained code `CRS_{s+1} = {u ∈ C_{s+1} : ⟨W_{s+1}, msg(u)⟩ = σ_{s+1}}`.

The weight is
`W_{s+1} = Φ_s^T(fw_s) + Σ_j ρ^j·O_j + Σ_i ρ^{o+i}·Q_i`.
It has three parts:

- **The carried claim.** The prover builds it in `next_real`, lines 987-997.
  The verifier keeps the main part as `MainConstraint`s and the aux part as `next_aux`, lines 1374-1377.
- **`O_j`, the OOD weights.** `eq(pt_j)` on main and `eq(pt_aux_j)` on aux: prover 998-1010, verifier 1379-1390.
- **`Q_i`, the query weights.** Prover 1011-1027, verifier 1391-1406:
  - `x_i^{T+m}` on main entry `m`;
  - `x_i^{T+ℓ+q}` on carried aux `q`;
  - `x_i^q` on carried seed `q`.

  So `⟨Q_i, msg⟩ = Φ_s(msg)(x_i)`, which the verifier compares with `F(x_i)`, computed from the opened rows (1370).

Round `s+1` then starts with the stage mask:
the prover sends `µ̃`, the verifier draws `ε`, and the weight becomes `ε·W_{s+1} + U-weights` (prover 872-881, verifier 1265-1279).

### 3.2 The condition (S2) and where the code meets it

The omission is harmless when the following holds.

> **(S2) Seed-blindness.**
> For every round `s ≤ n−2`, every linear functional in `W_{s+1}` is zero on the fresh seed block `B_{s+1}`.
> This covers the carried claim, each `O_j`, each `Q_i` taken alone, and the stage `s+1` mask weights added at the start of round `s+1`.
> In the base case, the final weight check must also give `B_{n−1}` zero weight.

It needs one companion property.

> **(S1) The fold stays out of the seed block.**
> `Φ_s` reads nothing from `B_{s+1}`, and `B_{s+1}` does not depend on the fold.

And one property of the OOD answers themselves.

> **(S4) OOD injectivity on main ⊕ aux.**
> For every nonzero difference `Δ` of (main, aux) blocks, a random OOD sample gives `Δ` a nonzero answer, except with probability at most `d/|EF|`, where `d = max(main_vars, aux_vars)`.

The code meets (S1) and (S2) in every round, the last one included:

| Item | Prover | Verifier | Weight on `B_{s+1}` |
|---|---|---|---|
| carried claim | `next_real` starts at zero and is written only from `main_offset` on (987-997) | no seed representation: `MainConstraint` covers main, `next_aux` covers aux (1374-1377) | 0 |
| OOD `O_j` | 998-1010: main and aux | 1379-1390: main and aux | 0 |
| queries `Q_i` | 1011-1027: main, carried aux, carried seeds | 1391-1406: the same | 0 |
| mask `U` of stage `s+1` | 872-881: aux only | 1275-1278: aux only | 0 |
| input `G` (stage 0) | `real` is written only on main (818) and aux (826, 836) | `aux_real` plus the `sp` constraint | 0 |
| base case `µ⋆` | `⟨fw, g⟩` (897), with `fw[..T] = 0` | final weight check reads only `D[T..]` (1464-1470) | 0 |

Because the weight on every stage's own seed block is zero, so is the folded weight on its seeds: `folded_weight[..stage.seeds] = 0` at every stage.
The prover copies those zeros into the carried-seed slot (995-996), and the verifier leaves the copy out (1376-1377).
The two sides agree only because the copied vector is zero.
If it ever became nonzero, honest proofs would fail to verify, and the existing round-trip test would catch it.

The code meets (S1) in `next_message` (643-656), and test T1 in §7 checks it on the real function.

The code meets (S4) on stages 1 and 2 but not on stage 3; see §3.6.

### 3.3 Round `s`: the OOD only has to pin the projection

Suppose round `s` starts from a bad state.
Let `L = List(f_{s+1}, δ_{s+1})`, so `|L| ≤ ℓ_{s+1}`.
`L` is fixed once the commitment is observed (931-932 and 1319-1321), before any OOD point is drawn.
Let `π` drop the seed block from a message.
The round goes wrong if some `u ∈ L` lies in `CRS_{s+1}`.

1. **Combination with `ρ`.**
   `ρ` is drawn after the query indices (986 and 1373).
   If `u` fails any one summand's own equation, the `ρ`-combination holds with probability at most `(o+t_s)/|EF|`.
   By (S2) every summand depends on `u` only through `π(u)`, so a union over the distinct values of `π` gives at most `ℓ_{s+1}·(o+t_s)/|EF|`.
2. Otherwise, `u` satisfies all of the following:
   - the carried claim, `⟨fw_s, Φ_s(msg u)⟩ = claim_s`;
   - every OOD answer;
   - `Φ_s(msg u)(x_i) = F(x_i)` for every query `i`.
3. **OOD.**
   Take `u, u' ∈ L` with `π(u) ≠ π(u')`, and let `Δ = π(u) − π(u')`.
   The two answers to sample `j` differ by `M_Δ(pt_j) + A_Δ(pt_aux_j)`, where:
   - `M_Δ` and `A_Δ` are the multilinear extensions of the main and aux parts of `Δ`;
   - the aux part is padded with zeros to `2^{aux_vars}` entries;
   - the two use disjoint variables.

   If (S4) holds for `Δ`, each sample misses it with probability at most `d/|EF|`.
   The samples are independent, so a union over pairs gives at most `C(ℓ_{s+1}, 2)·(d/|EF|)^o`.
   **This is the only place the seeds could matter.**
   Two codewords that differ only on `B_{s+1}` have the same `π` and pass the OOD together, but by (S2) no check in this round can tell them apart either.
4. **One candidate.**
   Every surviving `u` has the same `π(u)`, so all of them give one polynomial `P = Φ_s(π(u))`, because `Φ_s` ignores `B_{s+1}` (S1).
5. **Queries.**
   `P` satisfies the folded claim.
   By the fold step, `F = Fold(f_s, γ)` is `δ_s`-far from every polynomial that satisfies it.
   So `P` and `F` disagree on at least a `δ_s` fraction of the stage `s` domain.
   The `t_s` indices are drawn after the OOD answers and the query grind (952-958 and 1336-1344).
   All of them land in the agreement set with probability at most `(1 − δ_s)^{t_s}`.

The round's error is the WHIR iteration's: an OOD term, plus `(1−δ_s)^{t_s}` and the `ρ` term.
The only change is that the OOD term counts pairs of distinct projections and uses the multilinear degree `d`.

### 3.4 Round `s+1` does not need the seeds pinned

Round `s+1` starts from the bad state.
That is a statement about every codeword near `f_{s+1}`, not about one codeword picked out by the OOD.

- **The `ε` step.**
  Every `u ∈ L` fails `⟨W_{s+1}, ·⟩ = σ_{s+1}`.
  So `ε·W_{s+1} + U` holds at `µ̃ + ε·σ_{s+1}` for at most one `ε` per `u`, which gives at most `ℓ_{s+1}/|EF|`.
- **The fold.**
  The sumcheck's soundness is a union over `L`: each `u` has its own round polynomial.
  The proximity gap of each folding step (`fold_soundness_bits_at` plus `pow_bits`, checked at 1558-1569) is about the whole word, seeds included.
  Neither uses OOD uniqueness.
- **Where the seeds get checked.**
  The fold `F' = Fold(f_{s+1}, γ')` includes the folded seeds of `f_{s+1}`.
  `next_message` carries them into the carried-seed slot of stage `s+2`'s aux block (654).
  That slot is inside round `s+1`'s OOD answers, and round `s+1`'s query weights put `x^0..x^{T−1}` on it (1025 and 1399).
  So each fresh seed block is checked once, through proximity: round `s+1`'s queries read whole rows (1353-1371), and `F'(x)` includes `Σ_{q<T} seeds'_q(γ')·x^q`.

The constrained code `CRS_{s+1}` does not care what the seed block holds, since any values there satisfy it equally.
That is harmless: being far from such a code is still a property of the whole word.

### 3.5 The last folded oracle and the mask row `g`

Round `n−2`'s OOD answers on stage `n−1` leave out both `B_{n−1}` and `g`.
Neither is weighted before `γ⋆`.

The base case runs as follows (prover 895-919, verifier 1410-1473):

- `µ⋆ = ⟨fw, g⟩`, and `γ⋆` is drawn.
- `D = g + γ⋆·folded` is observed (902-904 and 1415-1417).
- The final grind runs, then the final indices are drawn (911-917 and 1430-1431).
- Each query checks `D(x) = g(x) + γ⋆·F(x)` over **all** of `D` (1434).
- The weight check `⟨fw_main, D_main⟩ + ⟨fw_aux, D_aux⟩ = µ⋆ + γ⋆·claim` reads only `D[T..]` (1464-1471).

The argument has two cases:

- **`D` is near `g + γ⋆·F`.**
  Apply the proximity gap (correlated agreement) to the line `g + γ⋆·F`.
  Then every codeword `D` within `δ` of `g + γ⋆·F` equals `ĝ + γ⋆·F̂`, with `ĝ ∈ List(g)` and `F̂ ∈ List(F)` agreeing with `g` and `F` on one common set.
  `F̂` fails the folded claim, so the weight check holds for at most one `γ⋆` per pair.
- **`D` is not near it.**
  Then `D` is `δ`-far from `g + γ⋆·F`, and the final queries miss that with probability at most `(1−δ_{n−1})^{t_final}`.

`g` needs no OOD because no oracle is committed after it: nothing later relies on `g` being unique.
The proximity-gap error for the line `g + γ⋆·F` is finding F2 (§8).

### 3.6 Finding F1: a direction the OOD answer cannot see

`Σ_b eq(pt, b) = 1` for every point `pt`.
When `aux_len = 2^{aux_vars}`, the aux table sums to one as well.
So the difference `Δ0 = (B: 0, main: 1, aux: −1)` gives `1 − 1 = 0` on **every** sample.
This is the whole of the answer's blind spot:

- Suppose `M(pt) + A(pt_aux) ≡ 0` with disjoint variables.
- Then `M` and `A` are constants `c` and `−c`.
- So every main entry is `c` and every padded aux entry is `−c`.
- The zero padding forces `c = 0` whenever `aux_len` is not a power of two.

In the shipped schedule, stage 3 has `aux = 4`, `aux_len = 64 = 2^6`.
The size is stable: `aux_3 = 2 + ⌈(9 + T_2 + 2)/16⌉ = 4` for any `T_2` from 6 to 21.
Stages 1 and 2 (`aux_len` 1120 and 144) and the unit-test schedule (`aux_len` 104 and 40) are not affected.

**Why it is harmless today.**
In round 2, step 3 of §3.3 can be repeated with the carried claim added.
Candidates `u` and `u + c·Δ0` both pass the claim only if `c·⟨fw_2, Φ_2(Δ0)⟩ = 0`.
That value is the sum of `fw_2` over main, minus its sums over the folded aux and the folded seeds (the last is zero).

The stage 2 mask weights (872-881) put weight 1 on aux coefficient 0 and `popcount(b)` on aux coefficient 1.
After folding, they contribute `−(1 + Σ_j γ_j)`.
So `⟨fw_2, Φ_2(Δ0)⟩ = (ε_2·A_0 − 1 − Σ_{j<3} γ_j) + γ_3·(ε_2·A_1 − 1)`, where `A_0` and `A_1` are multilinear in `γ_0..γ_2`.
`γ_3` is drawn last, so this is zero with probability at most about `5/|EF| ≈ 2^-152`.
Away from that event, the OOD and the claim together pin the projection, and §3.3 goes through.

**Why it still needs fixing.**

- The term is not in any budget.
- Uniqueness then rests on where the stage masks sit, not on the OOD.
- If (S4) and that rescue both failed, round 2's query bound would fall back to `ℓ_3·(1−δ_2)^{t_2}`: 130.31 − 8.44 ≈ 121.9 bits.

§6.4 has a fix and §7 a guard test (T3).

### 3.7 Error terms against the budget (`crates/pcs/src/zk_budget.rs`)

`ZkBudget::for_schedule` scores each stage's query phase as `t·bits_per_query + pow` (line 153).
That is exactly `(1−δ)^t·2^{-pow}`, the bound with a unique candidate.
So the budget relies on (S1), (S2) and (S4) without saying so.

Leaving out the seeds changes no budgeted term.
The terms the budget does not carry are all small at `|EF| = p^5 ≈ 2^{154.9}`:

| Term | Size |
|---|---|
| OOD | `C(ℓ,2)·(17/|EF|)^2 ≈ 2^-286` |
| `ρ` combination | `ℓ·(o+t)/|EF| ≲ 2^-142` |
| F1 | `≈ 2^-152` |

`ZkErrors::new` counts the `ε` of each stage and the `γ⋆` step as one unit each of `1/|EF|` (line 307).
Done properly, they carry list factors: `ℓ_{s+1}/|EF|` and `ℓ_g·ℓ_F/|EF| ≈ 2^-138`.
Both are still above 128 bits, so this is bookkeeping, not a gap.
F2 (§8) is the term that does fall short.

## 4. Hiding

What the verifier learns about stage `s+1`'s message:

1. the `o` OOD answers of round `s`;
2. round `s+1`'s sumcheck messages, which the stage mask `U` hides (the budget checks `1 + 2k` revealed values against `2(k+1)` mask coefficients);
3. round `s+1`'s query openings `p_b(x_i)`, `t` points per row;
4. the fold, carried onward and hidden in the later stages, and at the end by `g`.

- **The OOD answers are uniform.**
  The pad `P` (`|P| ≥ o`; 15 at stage 3, 12 at stage 2, 6 at stage 1, and the budget's `samples <= pad` check) is fresh and uniform.
  Each answer is `⟨eq(pt_aux_j)|_P, P⟩ + (terms not involving P)`.
  The `o × |P|` matrix of pad weights has rank `o` except with probability about `o·aux_vars/|EF|`.
  Away from that event, the answers are uniform and independent of everything else.
- **The openings are uniform.**
  Each row has `T = t+1` uniform seeds at `X^0..X^{T−1}`.
  At `t` distinct points their Vandermonde matrix has rank `t`.
  By (S2), the seeds enter **no other** functional the verifier sees about this stage.
  So the openings are uniform given items 1, 2 and 4.
  One seed dimension per row is left over; it is the entropy of an unopened leaf, which needs no salt (`leaf_bits` in the budget).

**Would putting the seeds into the OOD leak them? No.**
The pad term makes the answers uniform for every value of the seeds, so the answers say nothing about the seeds.
Given the answers, the seeds stay uniform and the openings stay uniform.
The spare seed dimension also stays free, because any change along it can be offset by a change of the pad that keeps the answers fixed.
So hiding does not call for leaving the seeds out.

**The actual reason, from the code.**
The verifier keeps no weight for any seed block:

- main is kept as compact `MainConstraint`s;
- aux is kept as a dense vector of a few hundred to a few thousand entries.

Putting the seeds into the OOD would add a dense `T·w` vector per stage, fold it, and carry a nonzero folded-seed weight forward.
That is cost with no gain in soundness.

**Is anything leaked by the current choice? No.**
The only probability not covered is the pad rank failure above, about `2^-150`, and the simulation-error budget does not count it.
F1 has no effect on hiding.
Leaving `g` out of the OOD does not hurt hiding either, because `g` is uniform over the full row length.

## 5. What the argument assumes

1. **WHIR's round-by-round structure.**
   A bad state means the oracle is far from the constrained code.
   OOD uniqueness is used only inside the round that draws the samples.
2. **List decoding at `δ_t = 1 − √ρ_t(1 + 1/2m)`** for every interleaved RS code in the schedule, with list size `ℓ_t ≤ (m+½)/√ρ_t`.
3. **The fold step.**
   If `f_s` is far from `CRS_s`, its fold is far from the folded constrained code, except with the per-step error of `fold_soundness_bits_at` (BCHKS25), lowered by the grinding.
   This is unchanged from the non-zk schedule.
4. **A proximity gap for the line `g + γ⋆·F`** in the base case (§3.5; see F2 for its size).
5. **Transcript order** (Fiat–Shamir in the random-oracle model):
   - each folded oracle's root, seeds included, is observed before its OOD points;
   - OOD answers come before the query grind and indices;
   - `ρ` comes after the indices;
   - `D`, seeds included, is observed before the final indices.
6. **The code properties (S1), (S2) and (S4).**
   On stage 3, (S4) is replaced by the claim-weight argument of §3.6, which assumes the stage masks stay in aux coefficients 0 and 1 with weights `1` and `popcount(b)`.
7. **Field size.** `|EF| = p^5`, `p = 2^31 − 2^24 + 1`.
8. **Honest key generation** for the preprocessed commitment (zero seeds, an exact codeword).

## 6. What would break it

### 6.1 A silent downgrade: weight on a fresh seed block

**The tempting edit.** "The folded seeds are already uniform, so reuse them as the next stage's seed block instead of carrying them in aux."

**What it changes.**

- `next_message` would write `folded[..stage.seeds]` into `msg[..next.main_offset()]`.
- The query weights at 1025 and 1399 would move there with it.
- The OOD would still answer over main and aux only.

**What goes wrong.**

- The `Q_i` now weigh `B_{s+1}` while the OOD does not, so (S2) fails.
- Codewords in `L` that differ only on `B_{s+1}` pass the OOD and the claim (the claim weight there is still zero), yet they give different `P`.
- Step 4 of §3.3 fails, and the query bound falls back to `ℓ_{s+1}·(1−δ_s)^{t_s}`.
- That loses up to 6.30, 7.77 and 8.44 bits in rounds 0, 1 and 2, giving roughly 123.3, 126.0 and 121.9 bits.
- A prover can realize a few of those bits directly, by building `F` to agree with several such `P` on disjoint parts of the domain.
- The budget would still print at least 129.5 bits, since `query_bits` has no list factor.
- It would also reuse seed entropy that stage `s`'s openings have already used, which puts hiding at risk.

**Related edit.** Taking the **carried** folded seeds (aux `[2w'+a, 2w'+a+T)`) out of the OOD has the same effect.
"Seeds need no OOD" applies only to the fresh block `B_{s+1}`, never to the carried one, which the query weights use.

**How far this can go.**
A wrong choice of OOD coverage alone cannot make the protocol fully unsound.
`L` stays bounded, so the worst case is WHIR without OOD, `ℓ·(1−δ)^t`.
But it does break the claimed 128 bits, without any test noticing.

### 6.2 A hiding break: narrowing the OOD to main

If the OOD answered over main only (dropping aux, and the pad with it), each answer would be `⟨eq(pt), folded main⟩`.
That is a public linear functional of the witness, with nothing hiding it.
The pad must stay inside every OOD answer, with `|pad| ≥ o`.

### 6.3 Full unsoundness: binding the seeds late

The seeds are free in every linear constraint.
They are held in place only by the transcript order: the root binds them, and the next round's queries read them.

**The edit.** Make any seed coordinate choosable after the query positions are known.
For example: "`D`'s seed block is in no constraint, so send it with the query answers," that is, observe `D[..T]` after line 1431 (prover: after 913).

**The attack.**

1. The prover picks `D[T..]` to pass the weight check.
2. After seeing `x_1..x_t`, it solves `Σ_{q<T} d_q x_i^q = g(x_i) + γ⋆F(x_i) − x_i^T·R(x_i)` for `D`'s seed block `d`, where `R` is the polynomial whose coefficients are `D[T..]`, chosen in step 1.
   That is `t` equations in `T = t+1` unknowns, with a full-rank Vandermonde matrix.
3. Every final query passes, whatever was committed.

**The result.** Soundness is lost entirely, and honest proofs still verify.

**What catches it.**
The existing mutation of `final_poly[0]` (lines 1791-1795) catches a seed block that is never checked, but it does not catch one that is bound late.
For intermediate oracles, the same rule applies: never move a seed block into a commitment or message that comes after the indices it masks.

### 6.4 Fix for F1, and what to keep in mind

**Option (a), any layout.**
Draw a fresh `τ` per sample and reject `τ = 0`, as is already done for `λ` at 1152.
Answer `⟨eq(pt), main⟩ + τ·⟨eq(pt_aux)[..aux_len], aux⟩`, and weight aux by `c·τ·eq(pt_aux)` on both sides.

- Injectivity: `M + τ·A ≡ 0` in `(pt, pt_aux, τ)` forces `M ≡ A ≡ 0`.
- Hiding: the pad term is `τ·(…)`, which is uniform because `τ ≠ 0`.

**Option (b), smallest.**
In `zk_stages`, add one pad row when `aux·width` is a power of two.

**Either way:**

- Stage sizes and transcripts change.
- `shrink_key_digest` (`crates/pcs/src/shrink/zk.rs`, around line 291) serializes `WhirConfig` but not the stage layout `zk_stages` derives from it.
- The schedule the digest serializes carries the query counts and grind bits these changes move, so the key identity changes with them; the version string is not bumped (it versions the key domain, pre-launch).

## 7. Tests (proposal: add to `mod tests` in `zk.rs`)

T1 runs on today's code with no other change.
T2 needs two `#[cfg(test)]` hook lines in the prover; they could also move into the new `zk_test_hooks` module.
T3 records F1 and fails today, so it is `#[ignore]` until §6.4 lands.
T1 catches the §6.1 edit in `next_message`, and T2 catches it in the weights.

### T1: the fold never lands in a fresh seed block (runs today)

```rust
/// ZK-OOD-SEEDS.md (S1): the real `next_message` puts the fold only in the
/// main block and the carried part of the auxiliary block; the fresh seed
/// block, the stage masks and the pad do not depend on the fold; and a
/// query's constraint, built with the opening's own `add_powers` calls
/// (lines 1011–1027 / 1391–1406), weighs no fresh seed and reads F(x).
#[test]
fn the_fold_never_lands_in_a_fresh_seed_block() {
    for (cfg, lsh) in [(config(), LSH), (zk_compact_whir_config(21), 21)] {
        let stages = zk_stages(&cfg, lsh);
        let mut rng = StdRng::seed_from_u64(0x5eed);
        for s in 0..stages.len() - 1 {
            let (stage, next) = (stages[s], stages[s + 1]);
            let a: Vec<EF> = (0..stage.coefficients()).map(|_| rand_ef(&mut rng)).collect();
            let b: Vec<EF> = (0..stage.coefficients()).map(|_| rand_ef(&mut rng)).collect();
            // The same prover randomness, two different folds.
            let msg_a = next_message(&mut StdRng::seed_from_u64(s as u64), &stage, &next, &a);
            let msg_b = next_message(&mut StdRng::seed_from_u64(s as u64), &stage, &next, &b);
            let carried = next.aux_offset() + next.carried_offset();
            let main_block = next.main_offset()..next.aux_offset();
            let carried_aux = carried..carried + stage.aux;
            let carried_seeds = carried + stage.aux..carried + next.carried;
            // Φ: the fold's coefficients read back in order (seeds, main, aux).
            let phi = |m: &[EF]| -> Vec<EF> {
                [&m[carried_seeds.clone()], &m[main_block.clone()], &m[carried_aux.clone()]]
                    .concat()
            };
            assert_eq!(phi(&msg_a), a, "stage {}: Φ does not read the fold back", s + 1);
            assert_eq!(phi(&msg_b), b, "stage {}: Φ does not read the fold back", s + 1);
            for i in 0..next.len() {
                let in_phi = main_block.contains(&i)
                    || carried_aux.contains(&i)
                    || carried_seeds.contains(&i);
                if !in_phi {
                    assert_eq!(
                        msg_a[i], msg_b[i],
                        "stage {}: entry {i}, outside Φ, depends on the fold",
                        s + 1
                    );
                }
            }
            let generator = EF::two_adic_generator(stage.domain_log);
            for idx in [1u64, 3, (1u64 << stage.domain_log) - 1] {
                let x = generator.exp_u64(idx);
                let mut weight = alloc::vec![EF::ZERO; next.len()];
                add_powers(&mut weight[main_block.clone()], EF::ONE, x, stage.seeds as u64);
                add_powers(
                    &mut weight[carried_aux.clone()],
                    EF::ONE,
                    x,
                    (stage.seeds + stage.main) as u64,
                );
                add_powers(&mut weight[carried_seeds.clone()], EF::ONE, x, 0);
                assert!(weight[..next.main_offset()].iter().all(|w| *w == EF::ZERO));
                assert_eq!(dot(&weight, &msg_a), horner(&a, x), "stage {}: query", s + 1);
            }
        }
    }
}
```

### T2: no constraint the real prover builds weighs a fresh seed block (needs two hook lines)

Add the two hooks in `open_zk_whir_rounds`:

```rust
// right after line 893, `let WhirFolder { f_vec: folded, weight: folded_weight, .. } = folder;`
#[cfg(test)]
tests::trace_fold(&stage, &folded_weight);

// right before line 1029, `msg = next_msg;`
#[cfg(test)]
tests::trace_next(&next, &next_real);
```

Then add this to `mod tests`:

```rust
std::thread_local! {
    static FOLDS: core::cell::RefCell<Vec<(ZkStage, Vec<EF>)>> =
        core::cell::RefCell::new(Vec::new());
    static NEXTS: core::cell::RefCell<Vec<(ZkStage, Vec<EF>)>> =
        core::cell::RefCell::new(Vec::new());
}

pub(super) fn trace_fold(stage: &ZkStage, folded_weight: &[EF]) {
    FOLDS.with(|t| t.borrow_mut().push((*stage, folded_weight.to_vec())));
}

pub(super) fn trace_next(next: &ZkStage, next_real: &[EF]) {
    NEXTS.with(|t| t.borrow_mut().push((*next, next_real.to_vec())));
}

/// ZK-OOD-SEEDS.md (S2) on the real prover: the weight handed to every
/// folded oracle is zero on its fresh seed block (the block the OOD answers
/// skip), and every stage's folded weight is zero on its own seeds, so the
/// prover's copy at lines 995–996 copies zeros and the verifier may omit it.
#[test]
fn no_constraint_weighs_a_fresh_seed_block() {
    FOLDS.with(|t| t.borrow_mut().clear());
    NEXTS.with(|t| t.borrow_mut().clear());
    let inst = instance(23, false);
    let proof = open(&inst);
    assert_eq!(verify(&inst, &proof), Ok(()));
    let folds = FOLDS.with(|t| t.take());
    let nexts = NEXTS.with(|t| t.take());
    let n = zk_stages(&config(), LSH).len();
    assert_eq!((folds.len(), nexts.len()), (n, n - 1));
    for (s, (stage, folded_weight)) in folds.iter().enumerate() {
        assert!(
            folded_weight[..stage.seeds].iter().all(|w| *w == EF::ZERO),
            "stage {s}: its own seed block carries weight"
        );
    }
    for (i, (next, next_real)) in nexts.iter().enumerate() {
        assert!(
            next_real[..next.main_offset()].iter().all(|w| *w == EF::ZERO),
            "stage {}: a constraint weighs the fresh seed block the OOD answers skip",
            i + 1
        );
        assert!(next_real[next.main_offset()..].iter().any(|w| *w != EF::ZERO));
    }
}
```

### T3: every OOD sample separates main from aux (F1; fails today on stage 3)

When §6.4 (a) lands, change the two sums to the new answer.

```rust
/// ZK-OOD-SEEDS.md (S4): an OOD sample must tell any two different (main,
/// aux) blocks apart.  The answer of lines 944–945 / 1379–1389 cannot tell
/// (main + c·1, aux − c·1) from (main, aux) when aux_len is a power of two.
#[test]
#[ignore = "fails until the OOD answer separates main from aux (ZK-OOD-SEEDS.md §6.4)"]
fn every_ood_sample_separates_main_from_aux() {
    let mut rng = StdRng::seed_from_u64(0x00d);
    let mut blind = Vec::new();
    for (name, cfg, lsh) in
        [("test", config(), LSH), ("zk_compact", zk_compact_whir_config(21), 21)]
    {
        let stages = zk_stages(&cfg, lsh);
        for s in 0..stages.len() - 1 {
            if cfg.round_parameters[s].ood_samples == 0 {
                continue;
            }
            let next = stages[s + 1];
            let pt: Vec<EF> = (0..next.main_vars()).map(|_| rand_ef(&mut rng)).collect();
            let pt_aux: Vec<EF> = (0..next.aux_vars()).map(|_| rand_ef(&mut rng)).collect();
            // The answer on the difference (seeds 0, main 1, aux −1).
            let on_main: EF = eq_lsb(&pt).iter().copied().sum();
            let on_aux: EF = eq_lsb(&pt_aux)[..next.aux_len()].iter().copied().sum();
            if on_main - on_aux == EF::ZERO {
                blind.push(alloc::format!("{name}: stage {}, aux_len {}", s + 1, next.aux_len()));
            }
        }
    }
    assert!(blind.is_empty(), "OOD answers blind to (main + c, aux − c): {blind:?}");
}
```

Expected today: T1 and T2 pass.
T3, run with `--ignored`, fails with `zk_compact: stage 3, aux_len 64`.

## 8. Other observations (outside the question)

### F2: the base case's `γ⋆` is a proximity-gap step with no grind

`D = g + γ⋆·Fold(f_{n−1}, γ)` combines two separate words, the mask row `g` and the fold, on a random line.
The argument in §3.5 needs a proximity gap (or mutual correlated agreement) for that line.
That is the same kind of term `fold_soundness_bits_at` charges for every folding step.

At the last oracle (`log 1/ρ = 13.27`, `2^19` points), the formula gives **107.58 bits**.
Unlike the folding steps, which each get 27 bits of grinding, nothing is ground between `µ⋆` and `γ⋆` (897-900 and 1411-1413).
`ZkErrors` counts `γ⋆` as one unit of `1/|EF|`, which is only the Schwartz–Zippel part.

By the schedule's own model, this component sits about 22 bits below the 129.5 target.

Two fixes:

- grind at least 23 bits before `γ⋆` (107 + 23 ≥ 129.5);
- or add the term to `zk_compact_whir_config`'s checks and to `ZkBudget`.

A check to add once fixed (add `+ grind` when a grind exists):

```rust
#[test]
#[ignore = "fails until γ⋆ is ground or budgeted (ZK-OOD-SEEDS.md §8)"]
fn the_base_case_combination_meets_the_target() {
    let params = zk_compact_parameters();
    let cfg = zk_compact_whir_config(21);
    let last = *zk_stages(&cfg, 21).last().unwrap();
    let bits =
        fold_soundness_bits_at(last.log_inv_rate(), last.domain_log, params.johnson_m).floor();
    assert!(bits >= params.component_target_bits, "γ⋆ step at {bits} bits");
}
```

It is worth checking whether Construction 11.1 of the hiding-WHIR paper states this term for its base case.
I could not read the paper (see §9).

### Smaller points

- **Dead copy.** The copy at 995-996 copies a vector that is always zero.
  A `debug_assert!` that it is zero would record the invariant the verifier relies on.
- **List factors.** `ZkErrors` ignores the list factors on `ε`, `µ` and `γ⋆` (§3.7).
  They are still above 128 bits; this only matters for an exact statement.
- **No OOD on stage 0.** The input oracle `G` has no OOD (`starting_ood_samples == 0`) and is queried in the Johnson regime.
  So a committed main round is bound only up to its list, `ℓ_0 ≤ 2^{4.8}`.
  This was a deliberate design choice made before the zk work (see `WhirProfile::unique_decoding` in `jagged.rs`).
  I did not review it here.

## 9. Sources and what was checked

- **WHIR, ePrint 2024/1586** (Arnon, Chiesa, Fenzi, Yogev).
  The PDF returned HTTP 403, so the comparison is from memory of its round-by-round theorem.
  In that theorem the OOD answer is the whole folded polynomial at `pow(z)`.
  The error has an OOD term `(list size)² × (degree/|F|)^{#samples}`, and a shift term `(1−δ)^t` plus `(list size)·(t+1)/|F|`.
  Uniqueness is used only inside the round, as in §3.3.
  Check the exact constants against the paper.
- **Hiding WHIR, ePrint 2026/391** (Chiesa, Fenzi, Weissenberg).
  **I could not read the paper itself**: `eprint.iacr.org/2026/391.pdf` and the archive page both returned 403, and a direct download was not allowed in this session.
  The only description I had is an unreviewed third-party note (hackmd.io/@ocdbytes/ryBoT_UA-e) on another implementation.
  It numbers things differently (Construction 9.7, Theorem 9.10).
  By that note, the paper's codeword is `Enc([f; r])` with a separate mask oracle `s`, and the OOD answers cover `f`, `r` **and** `s`.
  In other words, there the hiding randomness is included in the OOD.
  This code departs from that: it leaves its seeds (the analogue of `r`) out, and keeps its pad inside the same oracle.
  §3 shows why that is sound under (S1) and (S2).
  Have someone who has the paper confirm that reading.
- **The code.** `crates/pcs/src/whir/zk.rs`, `sumcheck.rs`, `compact_params.rs`, `jagged.rs` (schedule helpers), `crates/pcs/src/zk_budget.rs`, `zk_mask.rs`, `zk_rng.rs`.

## 10. Status after the fixes (zkfix branch)

- **F1 fixed** with option (b) of §6.4: `zk_stages` adds one pad row whenever `aux * width` is a power of two.
  Stage 3 now has `aux = 5` (`aux_len = 80`), 18 seeds, 17 final queries and a 55-coefficient final polynomial (before: 4, 17, 16, 53); its rate moves from `2^-13.272` to `2^-13.219`.
  Stages 0 to 2 are unchanged.
  T3 is now the ordinary test `every_ood_sample_separates_main_from_aux`, plus `no_stage_has_a_power_of_two_aux_block` for every shipped stage.
  The key string stays `ziren-zk-compact-shrink-key-v1` (the tag versions the key domain, nothing has launched; identity comes from the serialized schedule, which the final-mix grind and the query counts reach).
- **F2 fixed** with a grind BEFORE `γ⋆` (`final_mix_pow_bits`, 23 bits at the shipped schedule, the last entry of `folding_pow`).
  A grind after `γ⋆` is known cannot price the event that `γ⋆` is bad (the existing final grind sits after `D` and prices the queries only).
  The proximity-gap term of the last oracle is 107.66 bits at the new geometry (107.58 at the old one, which is the review's figure); 107 + 23 = 130 >= 129.5.
  `ZkBudget::final_mix_bits` carries the term and `violations()` checks it; the ignored test became `the_final_mix_meets_the_target`.
  `ZkErrors` still counts only the Schwartz-Zippel unit of `γ⋆`.
- **F3**: `ood_pad_weight_matrix_has_full_rank` (rank of the pad weights of the OOD samples at the shipped geometry) and `each_randomness_family_is_wired_into_the_transcript` (renamed: it shows wiring, not hiding; hooks `whir_off`: seeds, stage masks, pads, mask row).
- **F4**: `zk_stages` asserts `ZkBudget::stage_violations` (seeds against queries, mask revealed against coefficients, pad against OOD samples) for the prover, the verifier and the circuit.

## 11. The next stage's fresh mask stays in the OOD projection: the joint invariant

**The mismatch is real, and is a theorem-mapping gap, not a leak.**
In the code `next_message` puts the next stage's fresh mask coordinates in the first `2*width` cells of its auxiliary block and the OOD answer weighs every auxiliary cell (`eq(pt_aux)` over all `aux_len` cells), so an answer is a linear functional of the fresh mask.
CFW26 Construction 11.1 eq (14) evaluates the message only, with the mask and seeds as separate encoding randomness, and Lemma 9.10's fresh-output argument relies on that.
Three reviews flagged it; the first response judged the alternative projection "not worth building".
Decision (z, from the proof team's answer, FREEZE-FOLLOWUP.md section 3): keep the projection as it is (the fresh mask stays inside it, the row seeds stay outside) and prove the joint invariant directly.
Option A (exclude the mask, two pad cells through an independently sampled invertible `2x2` matrix) was built and run in an earlier pass and is not part of this change; the prototype diff is kept outside the repository.
Why not: a FIXED invertible pad matrix is not a zero-evader replacement (a constant main difference `c` is cancelled for every challenge by the pad difference `-P^-1 (c, c)`), and a matrix sampled by rejection makes the transcript length variable; a rejection-free `L*U` matrix works but changes the prover, the verifier and the circuit for a property the joint argument already gives.

**Checked against our code** (shipped geometry: width 16, `k = 4`, `o = 2`, pads of 16, 16 and 20 cells at stages 1 to 3).
For one code switch into stage `s` and the masked sumcheck that follows it, fix the incoming folded message, the OOD points, the earlier query indices, the batching coins and `gamma`.
Let `sigma` be the `2(k+1)` independent mask coordinates (`random_sigma`; the mask cells are `mask_rows(sigma)`, a linear image), `p` the `d` fresh pad cells (`d >= o`), `z` the fresh row seeds.

- OOD vector: `Y = B*sigma + A*p + a`.
  `B` is `eq(pt_aux)` on the mask cells composed with `mask_rows`; `A` is `eq(pt_aux)` on the pad cells, an `o x d` matrix; `a` collects the incoming message.
  The answers carry no weight on `z` (the seeds sit before the main block and are not in the projection).
  Confirmed.
- Sumcheck: `weight = eps*real + mask_weights`, `mask_weights` (weights `1` and `popcount(b)` on the mask cells) is independent of `eps`, and `real` (`next_real`) holds `rho^j * (eq main, eq aux)` of the OOD samples on the aux block, hence weight on the mask cells and the pad, plus the carried and STIR terms on old information.
  Neither weight touches `z` (`next_real` is zero on the seed block, `add_mask_weights` writes only the aux block).
  The free coordinates `T` are the mask sum `mu_tilde` and the `c0`, `c2` of each of the `k` rounds: `2k + 1`; `c1` follows from the running claim `mu_tilde + eps*target` whose `target` is public given `Y`, the queries and the coins (`verify_zk_whir_rounds`: `claim = mu_tilde + eps * target`).
  So `T = L*sigma + eps*(D*sigma + E*p + b)`, where the mask-sum row has no `eps` term.
  Confirmed, and `2k + 1 = 9 <= 2(k+1) = 10 = mask_coefficients` is the same count `structural_counts` enforces (`mask_revealed <= mask_coefficients`).
- `L` has rank `2k + 1` for every `gamma` (CFW26 Lemma 6.2 for the structured mask; the toy-field exhaustive check in the earlier reproduction is the same fact).
- `J(eps) = [[B, A], [L + eps*D, eps*E]]`.
  Take `o` pad columns where `A` has full rank (the pad-rank event) and `2k + 1` sigma columns where `L` has full rank.
  At `eps = 0` that minor is `[[B_s, A_p], [L_s, 0]]`, block triangular, determinant `+- det(A_p) det(L_s) != 0`.
  Only the `2k` coefficient rows depend on `eps`, so `det J` is a nonzero polynomial in `eps` of degree `<= 2k` and `Pr_eps[rank J < o + 2k + 1] <= 2k/|E|`.
  Confirmed.
- On the full-rank event `(Y, T)` is uniform on `E^(o+2k+1)` for every incoming message (the shifts do not change that), a JOINT statement; the later folded outputs and queries are simulated after replacing `(Y, T)` by uniform coordinates, as in CFW26's round-by-round HVZK composition.

**One number to correct.**
The proof team's total `74/|E|` adds `50/|E|` (pad rank) to `24/|E|`.
The pad-rank bound is `o*v` summed over the stages with `v` the auxiliary variable count: after F1 the counts are `11, 8, 7` (aux blocks of 1120, 144 and 80 cells), so `2*(11+8+7) = 52`, not `50` (50 is the pre-F1 `64`-cell stage 3 with `v = 6`).
The sufficient local interactive loss is `52 + 3*2k = 52 + 24 = 76` over `|E|`, about `2^-148.8` at `|E| = p^5`.

**Finite-instance support** (`privacy_tests.rs`, unit tests, not proofs):
`the_code_switch_and_following_sumcheck_have_full_joint_rank` builds `J(eps)` for each transition at the toy four-stage geometry and checks rank `o + 2k + 1` at random `eps` and at `eps = 0`;
`the_disclosed_view_hides_witness_differences` checks the whole disclosed linear view (mask claims, every sumcheck message, OOD answers, opened rows, final vector) at fixed challenges: `A*(w - w')` lies in `im(B)` for every same-statement witness difference;
`the_privacy_check_fails_without_each_randomness_family` shows the check has power (seeds, stage masks, mask row off: it fails).
Switching the pads off does not fail the whole-view check at this geometry: carried masks and carried seeds keep spare dimensions that also cover two answers.

**What is proved here, in the ideal-randomness interactive hybrid.**
With every random object an independent uniform extension element, the verifier's challenges independent and uniform, and each code switch plus following sumcheck as above: the joint view of the switch (OOD answers, the sumcheck's free coordinates) is uniform on the pad-rank and `det J` good events, at the losses `52/|E|` and `24/|E|`.

**What is not proved.**
The PRG expansion of the prover's randomness (`StdRng` seeded from OS entropy; a quantum-secure PRG hybrid is needed).
Merkle commitment hiding and opening simulation, and QROM extraction/simulation of the compiled protocol (the hash-based commitments are the compilation step's job).
Fiat-Shamir: the bounds average over independent verifier coins; the concrete transcript derives them by hashing, and the transfer needs the compilation theorem, not the Schwartz-Zippel step above.
Stage 0's stripe batching and base-field cells, the final-mask simulator's composition with this lemma, rejected-transcript retries, and the soundness side (the list-decoding step uses the OOD answers as they are, with the mask inside the projection, as CFW's Lemma 9.10 does not cover).
The key tags stay `v1` for both rings; the transcript is unchanged by this section.
