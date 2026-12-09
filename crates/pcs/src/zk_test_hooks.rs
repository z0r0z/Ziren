//! Test-only hooks into the zk shard prover and the hiding WHIR (feature
//! `zk-test-hooks`, and this crate's own tests): a reduced proof of work, the
//! masks switched off one at a time, forced random rows and mask-region cells,
//! and the tampering a dishonest prover does.  The zero-knowledge tests set
//! them to build leaky or dishonest proofs on purpose; nothing that proves
//! anything real may compile them, and the feature refuses to build without
//! the explicit opt-in `ZKM_ZK_TEST_HOOKS=1` (see the crate root).
//!
//! The hooks are one process-wide setting: a test sets them, proves, and
//! clears them, so the tests that use them run on one thread
//! (`--test-threads 1`).  With nothing set every call site behaves as the
//! production prover.

use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::any::TypeId;
use std::collections::BTreeMap;
use std::sync::Mutex;

use crate::{InnerChallenge as EF, InnerVal as F};

/// Edit the main traces after the random rows are appended, before the
/// commitment (`CpuProver::commit` on the zk ring).
pub type TraceTamper = Arc<dyn Fn(&mut crate::Traces<F>) + Send + Sync>;

/// Edit one chip's LogUp-GKR first layer: `(chip, numerators, denominators,
/// interactions per row, main cells, main width)`, row-major.
pub type LayerTamper = Arc<dyn Fn(&str, &mut [F], &[EF], usize, &[F], usize) + Send + Sync>;

/// Edit the zk LogUp-GKR's extended output `(numerators, denominators)`
/// before its layers are built, given the lookup challenges `(α, β-table)`.
pub type OutputTamper = Arc<dyn Fn(&mut [EF], &mut [EF], EF, &[EF]) + Send + Sync>;

/// What the zk ring appends past every chip's real rows.
#[derive(Clone, Default)]
pub enum RandomRows {
    /// Fresh uniform rows: the production prover.
    #[default]
    Fresh,
    /// Zero rows: the random rows switched off.
    Zero,
    /// These cells, row-major, per chip name (chips not named draw fresh).
    Forced(BTreeMap<String, Vec<F>>),
}

/// Every hook; the default is the production prover.
#[derive(Clone, Default)]
pub struct Hooks {
    /// Every proof-of-work grind of the zk ring (the LogUp-GKR grind and every
    /// WHIR grind) at this many bits; the query counts stay the ring's.
    pub grinding_bits: Option<usize>,
    /// The random rows.
    pub random_rows: RandomRows,
    /// The hiding WHIR's own randomness off: row seeds, `G`'s mask
    /// coordinates, every folded oracle's seeds, masks and pad, and the base
    /// case's mask row.
    pub whir_masks_off: bool,
    /// The hiding WHIR's randomness families off one at a time (a mask of the
    /// `WHIR_*` bits), on top of [`Self::whir_masks_off`] which is all of
    /// them.
    pub whir_off: u8,
    /// Every mask-region cell zero (before [`Self::region`] applies).
    pub region_zero: bool,
    /// Mask-region cells set to these values after they are drawn.
    pub region: Vec<(usize, F)>,
    /// See [`TraceTamper`].
    pub traces: Option<TraceTamper>,
    /// See [`LayerTamper`].
    pub first_layer: Option<LayerTamper>,
    /// See [`OutputTamper`].
    pub extended_output: Option<OutputTamper>,
}

static HOOKS: Mutex<Option<Hooks>> = Mutex::new(None);
static LAYOUT: Mutex<Option<crate::zk_mask::ZkCellLayout>> = Mutex::new(None);

/// The mask-cell layout of the last zk shard proved.
pub fn last_layout() -> Option<crate::zk_mask::ZkCellLayout> {
    LAYOUT.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

pub(crate) fn note_layout(layout: &crate::zk_mask::ZkCellLayout) {
    *LAYOUT.lock().unwrap_or_else(|e| e.into_inner()) = Some(layout.clone());
}

fn read<T>(f: impl FnOnce(&Hooks) -> T) -> Option<T> {
    HOOKS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(f)
}

/// Install `hooks` for every proof until [`clear`].
pub fn set(hooks: Hooks) {
    *HOOKS.lock().unwrap_or_else(|e| e.into_inner()) = Some(hooks);
}

/// Back to the production prover.
pub fn clear() {
    *HOOKS.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

pub(crate) fn grinding_bits() -> Option<usize> {
    read(|h| h.grinding_bits).flatten()
}

pub(crate) fn random_rows() -> RandomRows {
    read(|h| h.random_rows.clone()).unwrap_or_default()
}

/// Row seeds of every oracle (the input's and every folded stage's).
pub const WHIR_SEEDS: u8 = 1;
/// Mask coordinates: `G`'s and every folded stage's fold mask.
pub const WHIR_STAGE_MASKS: u8 = 2;
/// The uniform pad of every folded stage's auxiliary block (what the OOD
/// answers weigh).
pub const WHIR_PADS: u8 = 4;
/// The base case's mask row `g`.
pub const WHIR_MASK_ROW: u8 = 8;
/// Every family.
pub const WHIR_ALL: u8 = 15;

/// Whether the randomness `family` (a `WHIR_*` bit) is switched off.
pub(crate) fn whir_family_off(family: u8) -> bool {
    read(|h| h.whir_masks_off || h.whir_off & family != 0).unwrap_or(false)
}

/// One lock the tests that set hooks, or read what they change, hold, so the
/// process-wide setting is not seen by a test running beside them.
#[cfg(test)]
pub(crate) fn serial() -> std::sync::MutexGuard<'static, ()> {
    static SERIAL: Mutex<()> = Mutex::new(());
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// Apply the region hooks to freshly drawn mask-region cells over `T`.
pub(crate) fn override_region<T: Copy + 'static>(cells: &mut [T]) {
    let Some((zero, region)) = read(|h| (h.region_zero, h.region.clone())) else { return };
    if !zero && region.is_empty() {
        return;
    }
    assert!(same::<T, F>(), "zk test hooks: region cells over the inner field");
    // SAFETY: `T` is `F` (checked above).
    let cells = unsafe { core::slice::from_raw_parts_mut(cells.as_mut_ptr() as *mut F, cells.len()) };
    if zero {
        cells.iter_mut().for_each(|c| *c = <F as p3_field::PrimeCharacteristicRing>::ZERO);
    }
    for (i, v) in region {
        cells[i] = v;
    }
}

fn same<A: 'static, B: 'static>() -> bool {
    TypeId::of::<A>() == TypeId::of::<B>()
}

/// Apply the trace tamper to traces over `T` (the inner field on the zk ring).
pub(crate) fn tamper_traces<T: 'static>(traces: &mut crate::Traces<T>) {
    let Some(Some(tamper)) = read(|h| h.traces.clone()) else { return };
    assert!(same::<T, F>(), "zk test hooks: the traces are over the inner field");
    // SAFETY: `T` is `F` (checked above).
    let traces: &mut crate::Traces<F> =
        unsafe { &mut *(traces as *mut crate::Traces<T> as *mut crate::Traces<F>) };
    tamper(traces);
}

/// Apply the first-layer tamper to one chip's tables over `(T, U)`.
pub(crate) fn tamper_first_layer<T: 'static, U: 'static>(
    chip: &str,
    numerators: &mut [T],
    denominators: &[U],
    interactions: usize,
    main: &[T],
    main_width: usize,
) {
    let Some(Some(tamper)) = read(|h| h.first_layer.clone()) else { return };
    assert!(same::<T, F>() && same::<U, EF>(), "zk test hooks: inner field tables");
    // SAFETY: `T` is `F` and `U` is `EF` (checked above).
    let (n, d, m) = unsafe {
        (
            core::slice::from_raw_parts_mut(numerators.as_mut_ptr() as *mut F, numerators.len()),
            core::slice::from_raw_parts(denominators.as_ptr() as *const EF, denominators.len()),
            core::slice::from_raw_parts(main.as_ptr() as *const F, main.len()),
        )
    };
    tamper(chip, n, d, interactions, m, main_width);
}

/// Apply the extended-output tamper over `U`.
pub(crate) fn tamper_extended_output<U: 'static>(
    numerators: &mut [U],
    denominators: &mut [U],
    alpha: U,
    betas: &[U],
) {
    let Some(Some(tamper)) = read(|h| h.extended_output.clone()) else { return };
    assert!(same::<U, EF>(), "zk test hooks: the inner challenge field");
    // SAFETY: `U` is `EF` (checked above).
    let (n, d, a, b) = unsafe {
        (
            core::slice::from_raw_parts_mut(numerators.as_mut_ptr() as *mut EF, numerators.len()),
            core::slice::from_raw_parts_mut(denominators.as_mut_ptr() as *mut EF, denominators.len()),
            core::mem::transmute_copy::<U, EF>(&alpha),
            core::slice::from_raw_parts(betas.as_ptr() as *const EF, betas.len()),
        )
    };
    tamper(n, d, a, b);
}

/// The forced random rows of chip `name` over `T`, when the hooks force them.
pub(crate) fn forced_random_rows<T: Copy + 'static>(name: &str) -> Option<Vec<T>> {
    match random_rows() {
        RandomRows::Forced(map) => map.get(name).map(|cells| {
            assert!(same::<T, F>(), "zk test hooks: random rows over the inner field");
            // SAFETY: `T` is `F` (checked above).
            cells.iter().map(|c| unsafe { core::mem::transmute_copy::<F, T>(c) }).collect()
        }),
        _ => None,
    }
}
