//! Issue #1973: a layout set that drops rows holds the memory of the sheet it is working on, not of
//! every sheet it has finished. The peak is live heap bytes under a counting global allocator, as in
//! `pvec_1704_plot_memory.rs`, and every test takes [`MEASURING`] first. Needs `--features pvec-convert`.

#![cfg(feature = "pvec-convert")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

use libviprs::cad::CadSource;
use libviprs::pvec::SourceUnit;
use libviprs::pvec_convert::PvecLayoutSet;

#[path = "pvec_1704_support/mod.rs"]
mod support;

static LIVE: AtomicU64 = AtomicU64::new(0);
static PEAK: AtomicU64 = AtomicU64::new(0);

struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            let now =
                LIVE.fetch_add(layout.size() as u64, Ordering::Relaxed) + layout.size() as u64;
            PEAK.fetch_max(now, Ordering::Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size() as u64, Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new: usize) -> *mut u8 {
        let p = unsafe { System.realloc(ptr, layout, new) };
        if !p.is_null() {
            let (old, new) = (layout.size() as u64, new as u64);
            let now = if new >= old {
                LIVE.fetch_add(new - old, Ordering::Relaxed) + (new - old)
            } else {
                LIVE.fetch_sub(old - new, Ordering::Relaxed) - (old - new)
            };
            PEAK.fetch_max(now, Ordering::Relaxed);
        }
        p
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

static MEASURING: Mutex<()> = Mutex::new(());

fn measuring() -> MutexGuard<'static, ()> {
    MEASURING.lock().unwrap_or_else(|e| e.into_inner())
}

const LINES: u32 = 30_000;

fn measure(sheets: u32, keep_rows: bool) -> (u64, u64) {
    let dir = std::env::temp_dir().join(format!(
        "libviprs-1973m-{sheets}-{keep_rows}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let bytes = support::drawing_with_unmapped(sheets, LINES, 2);
    let before = LIVE.load(Ordering::Relaxed);
    PEAK.store(before, Ordering::Relaxed);
    let out = PvecLayoutSet::new(CadSource::Bytes(&bytes), &dir)
        .stem("plan")
        .sheets(|c| c.unit(SourceUnit::Millimeters))
        .keep_rows(keep_rows)
        .convert_with::<support::Synthetic>()
        .unwrap();
    let peak = PEAK.load(Ordering::Relaxed).saturating_sub(before);
    let held = LIVE.load(Ordering::Relaxed).saturating_sub(before);
    assert_eq!(out.written().count(), sheets as usize);
    drop(out);
    let _ = fs::remove_dir_all(dir);
    (peak, held)
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1973_the_peak_does_not_grow_with_the_sheets_finished() {
    let _turn = measuring();
    let (few, few_held) = measure(2, false);
    let (many, many_held) = measure(8, false);
    let (kept, kept_held) = measure(8, true);
    println!(
        "1973 peak 2 sheets {few}, 8 sheets {many}; held after 2 {few_held}, after 8 {many_held}; keep_rows(true) 8 sheets peak {kept} held {kept_held}"
    );
    assert!(
        many * 10 <= few * 13,
        "the peak went from {few} to {many} bytes as the sheets went from 2 to 8"
    );
    assert!(
        many_held * 4 <= kept_held,
        "a set that drops rows still holds {many_held} bytes of {kept_held} when it is done"
    );
}
