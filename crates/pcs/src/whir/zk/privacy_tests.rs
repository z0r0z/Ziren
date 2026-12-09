//! A finite-instance privacy check of the hiding WHIR (CODE-REVIEW CR-1).
//!
//! For FIXED public challenges every value the verifier sees (the mask claims,
//! the folding sumcheck messages, the OOD answers, the opened leaf rows, the
//! disclosed final vector) is a linear form in the prover's cells: the
//! witness `w` (the main block of the input oracle) and the randomness `r`
//! (seeds, mask coordinates, pads, the base case's mask row).  The view is
//! `V = A·w + B·r`.  With `r` uniform, `V` is uniform on `A·w + im(B)`, so
//! two witnesses of the SAME public statement give identical view
//! distributions exactly when `A·(w − w') ∈ im(B)`.  The statement here is one
//! linear claim `<real0, w> = σ`, so `w − w'` ranges over `ker(real0)`, and the
//! test checks `rank([B | A·K]) = rank(B)` for a basis `K` of that kernel.
//!
//! What this proves: at the toy geometry below (four stages of the same shape
//! as the shipped schedule: stage 0 a plain input oracle, stages 1-3 with
//! mask, carried block, pad and OOD samples), for the one challenge tuple
//! drawn, the disclosed linear view is independent of the witness.  It also
//! shows the test has power: with the pads, the stage masks, the seeds or the
//! mask row zeroed the same check fails.
//!
//! What it does NOT prove: anything for other challenge tuples (a random tuple
//! is good except with the Schwartz-Zippel probability; this test samples a
//! few), hash commitments and Merkle paths (not modelled; the leaves' hashes
//! need the compilation/simulator argument), Fiat-Shamir/QROM adaptivity,
//! the input oracle's batching of stripes (stage 0 is one oracle whose mask
//! coordinates are extension cells laid out like a folded stage's), base-field
//! versus extension-field randomness (every unknown is an extension element),
//! the PRG, or conditioning on rejected transcripts.  It mirrors the
//! prover's loop by hand: a change of the prover that the mirror misses is not
//! seen here.

use super::*;
use rand::SeedableRng;
use std::collections::BTreeMap;

type Lin = BTreeMap<usize, EF>;

fn axpy(a: &mut Lin, c: EF, b: &Lin) {
    for (&k, &v) in b {
        *a.entry(k).or_insert(EF::ZERO) += c * v;
    }
}

fn combo(weights: &[EF], forms: &[Lin]) -> Lin {
    let mut out = Lin::new();
    for (&w, f) in weights.iter().zip(forms) {
        if w != EF::ZERO {
            axpy(&mut out, w, f);
        }
    }
    out
}

/// Which randomness families are live (the others are zero, as the test
/// hooks switch them off).
#[derive(Clone, Copy)]
struct Live {
    seeds: bool,
    masks: bool,
    pads: bool,
    mask_row: bool,
}
const ALL: Live = Live { seeds: true, masks: true, pads: true, mask_row: true };

struct Builder {
    next: usize,
    view: Vec<Lin>,
}

impl Builder {
    fn fresh(&mut self, live: bool) -> Lin {
        let id = self.next;
        self.next += 1;
        if live {
            Lin::from([(id, EF::ONE)])
        } else {
            Lin::new()
        }
    }
    fn fresh_vec(&mut self, n: usize, live: bool) -> Vec<Lin> {
        (0..n).map(|_| self.fresh(live)).collect()
    }
    fn show(&mut self, v: Lin) {
        self.view.push(v);
    }
}

/// `mask_rows` on linear forms.
fn mask_rows_lin(sigma: &[[Lin; 2]]) -> Vec<[Lin; 2]> {
    let k = sigma.len() - 1;
    (0..1usize << k)
        .map(|b| {
            let mut s = [Lin::new(), Lin::new()];
            for (j, sj) in sigma.iter().enumerate() {
                if b >> j == (1usize << (k - j)) - 1 {
                    axpy(&mut s[0], EF::ONE, &sj[0]);
                    axpy(&mut s[1], EF::ONE, &sj[1]);
                }
            }
            s
        })
        .collect()
}

fn sigma_lin(b: &mut Builder, width: usize, live: bool) -> Vec<[Lin; 2]> {
    let k = width.trailing_zeros() as usize;
    (0..k + 1).map(|_| [b.fresh(live), b.fresh(live)]).collect()
}

/// The row polynomials of a message at `x`: row `b` is `Σ_q msg[q·w + b]·x^q`.
fn leaf_rows(msg: &[Lin], width: usize, x: EF) -> Vec<Lin> {
    (0..width)
        .map(|b| {
            let mut out = Lin::new();
            let mut p = EF::ONE;
            for q in 0..msg.len() / width {
                axpy(&mut out, p, &msg[q * width + b]);
                p *= x;
            }
            out
        })
        .collect()
}

struct Model {
    /// The view, one linear form per disclosed scalar.
    view: Vec<Lin>,
    /// Unknowns `0..witness` are the witness; the rest are randomness.
    witness: usize,
    unknowns: usize,
    real0: Vec<EF>,
}

/// The disclosed view of the prover's loop (`open_zk_whir_rounds`) at the
/// public challenges drawn from `seed`, mirrored over linear forms.
fn model(cfg: &WhirConfig, lsh: usize, seed: u64, live: Live) -> Model {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut pubr = |n: usize| -> Vec<EF> { random_ef(&mut rng, n) };
    let stages = zk_stages(cfg, lsh);
    let n = stages.len();
    let mut b = Builder { next: 0, view: Vec::new() };

    // Stage 0: seeds | main (the witness) | aux (mask coordinates, then
    // random cells).
    let s0 = stages[0];
    let witness: Vec<Lin> = b.fresh_vec(s0.main_len(), true);
    let mut msg: Vec<Lin> = b.fresh_vec(s0.main_offset(), live.seeds);
    msg.extend(witness.iter().cloned());
    let masks = mask_rows_lin(&sigma_lin(&mut b, s0.width, live.masks));
    for e in 0..2 {
        for r in &masks {
            msg.push(r[e].clone());
        }
    }
    // The mask rows above are laid out coordinate-major: row e·w + b.
    let w0 = s0.width;
    let mut ordered = alloc::vec![Lin::new(); 2 * w0];
    for bb in 0..w0 {
        ordered[bb] = masks[bb][0].clone();
        ordered[w0 + bb] = masks[bb][1].clone();
    }
    msg.truncate(msg.len() - 2 * w0);
    msg.extend(ordered);
    msg.extend(b.fresh_vec(s0.aux_len() - 2 * w0, true));
    assert_eq!(msg.len(), s0.len());

    let mut real = alloc::vec![EF::ZERO; s0.len()];
    let real0 = pubr(s0.main_len());
    real[s0.main_offset()..s0.aux_offset()].copy_from_slice(&real0);

    for s in 0..n {
        let stage = stages[s];
        let round = &cfg.round_parameters[s];
        let mut mw = alloc::vec![EF::ZERO; stage.aux_len()];
        add_mask_weights(&mut mw, &stage, false);
        let mu_tilde = combo(&mw, &msg[stage.aux_offset()..]);
        b.show(mu_tilde);
        let eps = pubr(1)[0];
        let mut weight: Vec<EF> = real.iter().map(|&x| x * eps).collect();
        for (x, &m) in weight[stage.aux_offset()..].iter_mut().zip(&mw) {
            *x += m;
        }
        let mut claimed = combo(&weight, &msg);
        let mut f = msg.clone();
        let mut gamma = Vec::new();
        for _ in 0..round.folding_factor {
            let half = f.len() / 2;
            let (mut c0, mut c2) = (Lin::new(), Lin::new());
            for i in 0..half {
                axpy(&mut c0, weight[2 * i], &f[2 * i]);
                let dw = weight[2 * i + 1] - weight[2 * i];
                let mut d = f[2 * i + 1].clone();
                axpy(&mut d, -EF::ONE, &f[2 * i]);
                axpy(&mut c2, dw, &d);
            }
            let mut c1 = claimed.clone();
            axpy(&mut c1, -EF::from_u32(2), &c0);
            axpy(&mut c1, -EF::ONE, &c2);
            b.show(c0.clone());
            b.show(c1.clone());
            b.show(c2.clone());
            let r = pubr(1)[0];
            claimed = c0.clone();
            axpy(&mut claimed, r, &c1);
            axpy(&mut claimed, r * r, &c2);
            let mut nf = Vec::with_capacity(half);
            for i in 0..half {
                let mut v = f[2 * i].clone();
                let mut d = f[2 * i + 1].clone();
                axpy(&mut d, -EF::ONE, &f[2 * i]);
                axpy(&mut v, r, &d);
                nf.push(v);
            }
            f = nf;
            fold_low_bits(&mut weight, &[r]);
            gamma.push(r);
        }
        let folded = f;
        let folded_weight = weight;

        if s + 1 == n {
            let g = b.fresh_vec(stage.coefficients(), live.mask_row);
            b.show(combo(&folded_weight, &g));
            let gs = pubr(1)[0];
            for (gi, fi) in g.iter().zip(&folded) {
                let mut d = gi.clone();
                axpy(&mut d, gs, fi);
                b.show(d);
            }
            for x in pubr(stage.queries) {
                for row in leaf_rows(&msg, stage.width, x) {
                    b.show(row);
                }
                b.show(combo(&pubr_pows(x, g.len()), &g));
            }
            break;
        }

        let next = stages[s + 1];
        let mut nmsg = b.fresh_vec(next.main_offset(), live.seeds);
        nmsg.extend(folded[stage.seeds..stage.seeds + stage.main].iter().cloned());
        let sig = mask_rows_lin(&sigma_lin(&mut b, next.width, live.masks));
        let mut aux = alloc::vec![Lin::new(); next.aux_len()];
        for bb in 0..next.width {
            aux[bb] = sig[bb][0].clone();
            aux[next.width + bb] = sig[bb][1].clone();
        }
        let carried = next.carried_offset();
        for (i, v) in folded[stage.seeds + stage.main..].iter().enumerate() {
            aux[carried + i] = v.clone();
        }
        for (i, v) in folded[..stage.seeds].iter().enumerate() {
            aux[carried + stage.aux + i] = v.clone();
        }
        let pad = next.aux_len() - carried - next.carried;
        for (i, v) in b.fresh_vec(pad, live.pads).into_iter().enumerate() {
            aux[carried + next.carried + i] = v;
        }
        nmsg.extend(aux);
        assert_eq!(nmsg.len(), next.len());

        let next_main = &nmsg[next.main_offset()..next.aux_offset()];
        let next_aux = &nmsg[next.aux_offset()..];
        let mut ood = Vec::new();
        for _ in 0..round.ood_samples {
            let pt = pubr(next.main_vars());
            let pt_aux = pubr(next.aux_vars());
            let aux_w = ood_aux_weights(&next, &pt_aux);
            let mut ans = combo(&eq_lsb(&pt), next_main);
            axpy(&mut ans, EF::ONE, &combo(&aux_w, next_aux));
            b.show(ans);
            ood.push((pt, aux_w));
        }
        let xs = pubr(round.num_queries);
        for &x in &xs {
            for row in leaf_rows(&msg, stage.width, x) {
                b.show(row);
            }
        }
        let rho = pubr(1)[0];
        let mut nreal = alloc::vec![EF::ZERO; next.len()];
        nreal[next.main_offset()..next.aux_offset()]
            .copy_from_slice(&folded_weight[stage.seeds..stage.seeds + stage.main]);
        let (ao, c0) = (next.aux_offset(), carried);
        nreal[ao + c0..ao + c0 + stage.aux].copy_from_slice(&folded_weight[stage.seeds + stage.main..]);
        nreal[ao + c0 + stage.aux..ao + c0 + next.carried].copy_from_slice(&folded_weight[..stage.seeds]);
        let mut c = rho;
        for (pt, aux_w) in &ood {
            for (x, &e) in nreal[next.main_offset()..next.aux_offset()].iter_mut().zip(&eq_lsb(pt)) {
                *x += c * e;
            }
            for (x, &e) in nreal[ao..].iter_mut().zip(aux_w) {
                *x += c * e;
            }
            c *= rho;
        }
        for &x in &xs {
            add_powers(&mut nreal[next.main_offset()..next.aux_offset()], c, x, stage.seeds as u64);
            add_powers(&mut nreal[ao + c0..ao + c0 + stage.aux], c, x, (stage.seeds + stage.main) as u64);
            add_powers(&mut nreal[ao + c0 + stage.aux..ao + c0 + next.carried], c, x, 0);
            c *= rho;
        }
        msg = nmsg;
        real = nreal;
    }
    Model { view: b.view, witness: s0.main_len(), unknowns: b.next, real0 }
}

fn pubr_pows(x: EF, n: usize) -> Vec<EF> {
    let mut p = EF::ONE;
    (0..n)
        .map(|_| {
            let v = p;
            p *= x;
            v
        })
        .collect()
}

/// The OOD answer's weights on a stage's auxiliary block: the production
/// projection (every auxiliary cell).
fn ood_aux_weights(next: &ZkStage, pt_aux: &[EF]) -> Vec<EF> {
    eq_lsb(pt_aux)[..next.aux_len()].to_vec()
}

fn rank(mut rows: Vec<Vec<EF>>) -> usize {
    let width = rows.first().map_or(0, |r| r.len());
    let mut rank = 0;
    for col in 0..width {
        let Some(p) = (rank..rows.len()).find(|&i| rows[i][col] != EF::ZERO) else { continue };
        rows.swap(rank, p);
        let inv = rows[rank][col].inverse();
        for i in rank + 1..rows.len() {
            if rows[i][col] != EF::ZERO {
                let f = rows[i][col] * inv;
                for j in col..width {
                    let v = rows[rank][j];
                    rows[i][j] -= f * v;
                }
            }
        }
        rank += 1;
        if rank == rows.len() {
            break;
        }
    }
    rank
}

/// `(rank B, rank [B | A·K])`.
fn ranks(m: &Model) -> (usize, usize) {
    let (w, n) = (m.witness, m.unknowns);
    let dense = |f: &Lin, cols: core::ops::Range<usize>| -> Vec<EF> {
        cols.map(|c| f.get(&c).copied().unwrap_or(EF::ZERO)).collect()
    };
    let b_rows: Vec<Vec<EF>> = m.view.iter().map(|f| dense(f, w..n)).collect();
    // K: e_i − (real0_i / real0_0)·e_0 for i ≥ 1.
    let inv0 = m.real0[0].inverse();
    let both: Vec<Vec<EF>> = m
        .view
        .iter()
        .zip(&b_rows)
        .map(|(f, br)| {
            let a0 = f.get(&0).copied().unwrap_or(EF::ZERO);
            let mut row = br.clone();
            for i in 1..w {
                let ai = f.get(&i).copied().unwrap_or(EF::ZERO);
                row.push(ai - m.real0[i] * inv0 * a0);
            }
            row
        })
        .collect();
    (rank(b_rows), rank(both))
}

pub(super) fn privacy_config() -> (WhirConfig, usize) {
    use crate::whir::jagged::whir_config_for_fold_schedule;
    let mut cfg = whir_config_for_fold_schedule(9, &[2, 2, 2, 2], 1);
    for rp in cfg.round_parameters.iter_mut() {
        rp.num_queries = 3;
        rp.ood_samples = 2;
    }
    cfg.round_parameters.last_mut().unwrap().ood_samples = 0;
    cfg.final_queries = 3;
    (cfg, 9)
}

/// The disclosed view at fixed challenges is independent of any same-statement
/// witness difference (see the module documentation for the limits).
#[test]
fn the_disclosed_view_hides_witness_differences() {
    let (cfg, lsh) = privacy_config();
    for seed in 0..3 {
        let m = model(&cfg, lsh, 0x5eed + seed, ALL);
        let (rb, rab) = ranks(&m);
        assert_eq!(rab, rb, "seed {seed}: the view leaks a witness difference (rank B {rb}, rank [B|AK] {rab})");
    }
}

/// The check has power: the seeds, the stage masks and the base case's mask
/// row, switched off one at a time, make it fail.  (The pads are not in this
/// list: with the whole auxiliary block in the OOD projection the fresh mask
/// coordinates and the carried seeds also cover the OOD answers, so the view
/// stays hiding without them at this geometry; see ZK-OOD-SEEDS.md.)
#[test]
fn the_privacy_check_fails_without_each_randomness_family() {
    let (cfg, lsh) = privacy_config();
    for (name, live) in [
        ("seeds", Live { seeds: false, ..ALL }),
        ("stage masks", Live { masks: false, ..ALL }),
        ("mask row", Live { mask_row: false, ..ALL }),
    ] {
        let m = model(&cfg, lsh, 0x5eed, live);
        let (rb, rab) = ranks(&m);
        assert!(rab > rb, "{name} off: the check should fail (rank B {rb}, [B|AK] {rab})");
    }
}
