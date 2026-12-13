use std::alloc::{GlobalAlloc, Layout, System};
use std::io::{Seek, SeekFrom, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

use libviprs::pmtiles::writer::{Writer, WriterOptions, content_hash};
use libviprs::pmtiles::{Header, TileType, zxy_to_tileid};

static IN_FLIGHT: AtomicU64 = AtomicU64::new(0);
static PEAK: AtomicU64 = AtomicU64::new(0);

static MEASURING: Mutex<()> = Mutex::new(());

struct Counting;

impl Counting {
    fn charge(size: usize) {
        let now = IN_FLIGHT.fetch_add(size as u64, Ordering::Relaxed) + size as u64;
        PEAK.fetch_max(now, Ordering::Relaxed);
    }

    fn discharge(size: usize) {
        IN_FLIGHT.fetch_sub(size as u64, Ordering::Relaxed);
    }
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            Self::charge(layout.size());
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            Self::charge(layout.size());
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
        Self::discharge(layout.size());
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        if !out.is_null() {
            Self::charge(new_size);
            Self::discharge(layout.size());
        }
        out
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn start_measuring() -> (MutexGuard<'static, ()>, u64) {
    let guard = MEASURING.lock().unwrap_or_else(|e| e.into_inner());
    let baseline = IN_FLIGHT.load(Ordering::Relaxed);
    PEAK.store(baseline, Ordering::Relaxed);
    (guard, baseline)
}

fn peak_over(baseline: u64) -> u64 {
    PEAK.load(Ordering::Relaxed).saturating_sub(baseline)
}

fn live_over(baseline: u64) -> u64 {
    IN_FLIGHT.load(Ordering::Relaxed).saturating_sub(baseline)
}

const SPILL_BYTES_IN_MEMORY: u64 = 24;

const SORT_BUFFER_SLACK: u64 = 2;

const RUN_BYTES: u64 = 16;

const ENTRY_BYTES: u64 = 24;

const LEAF_ENTRIES: u64 = 4096;

const DEDUPE_BUDGET_BYTES: usize = 1024 * 1024;

const FIXED_OVERHEAD_BYTES: u64 = 4 * 1024 * 1024;

fn bound_for(tiles: u64, sort_buffer_records: usize, dedupe_memory_bytes: usize) -> u64 {
    SORT_BUFFER_SLACK * SPILL_BYTES_IN_MEMORY * sort_buffer_records as u64
        + SORT_BUFFER_SLACK * RUN_BYTES * tiles.div_ceil(sort_buffer_records.max(1) as u64)
        + ENTRY_BYTES * tiles.div_ceil(LEAF_ENTRIES)
        + dedupe_memory_bytes as u64
        + FIXED_OVERHEAD_BYTES
}

#[derive(Debug, Default)]
struct Discard {
    position: u64,
    length: u64,
}

impl Write for Discard {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.position += buf.len() as u64;
        self.length = self.length.max(self.position);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Seek for Discard {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        let next = match pos {
            SeekFrom::Start(n) => n as i128,
            SeekFrom::End(n) => self.length as i128 + i128::from(n),
            SeekFrom::Current(n) => self.position as i128 + i128::from(n),
        };
        if next < 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "seek before the start of the sink",
            ));
        }
        self.position = next as u64;
        self.length = self.length.max(self.position);
        Ok(self.position)
    }
}

#[derive(Debug)]
struct Measured {
    peak: u64,
    finalize_growth: u64,
    add_phase_live: u64,
    header: Header,
}

fn measure_write(tiles: u64, distinct: u64, sort_buffer_records: usize) -> Measured {
    measure_write_with(
        tiles,
        distinct,
        sort_buffer_records,
        Some(DEDUPE_BUDGET_BYTES),
    )
}

fn measure_write_with(
    tiles: u64,
    distinct: u64,
    sort_buffer_records: usize,
    dedupe_budget: Option<usize>,
) -> Measured {
    let scratch = tempfile::tempdir().expect("a scratch directory");

    let zoom: u8 = (9..=14)
        .find(|z| (1u64 << z) * (1u64 << z) >= tiles)
        .unwrap_or_else(|| panic!("no zoom up to 14 addresses {tiles} tiles"));
    let side: u64 = 1 << zoom;

    let mut options = WriterOptions::default()
        .with_tile_type(TileType::Png)
        .with_sort_buffer_records(sort_buffer_records);
    if let Some(budget) = dedupe_budget {
        options = options.with_dedupe_memory_bytes(budget);
    }

    let (_guard, baseline) = start_measuring();

    let mut writer =
        Writer::new(Discard::default(), scratch.path(), options).expect("the writer opens");
    let mut bytes = vec![0u8; 64];
    for index in 0..tiles {
        let x = (index % side) as u32;
        let y = (index / side) as u32;
        bytes[..8].copy_from_slice(&(index % distinct).to_le_bytes());
        let hash = content_hash(&bytes);
        writer
            .add_tile_with_hash(zoom, x, y, &bytes, hash)
            .expect("every tile is inside the grid");
    }
    let before_finalize = live_over(baseline);
    let finished = writer.finish().expect("the archive finishes");
    let peak = peak_over(baseline);

    Measured {
        peak,
        finalize_growth: peak.saturating_sub(before_finalize),
        add_phase_live: before_finalize,
        header: finished.header,
    }
}

fn assert_really_wrote(measured: &Measured, tiles: u64, distinct: u64) {
    assert_eq!(
        measured.header.addressed_tiles_count, tiles,
        "the header should address every tile that was added"
    );
    assert_eq!(
        measured.header.tile_contents_count, distinct,
        "the header should count one blob per distinct payload"
    );
    assert!(
        measured.header.tile_entries_count > 0,
        "an archive with tiles has entries"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_finalize_peak_does_not_move_when_the_tile_count_quadruples() {
    const RECORDS: usize = 4096;
    const DISTINCT: u64 = 3;

    let small = measure_write(65_536, DISTINCT, RECORDS);
    let large = measure_write(262_144, DISTINCT, RECORDS);

    assert_really_wrote(&small, 65_536, DISTINCT);
    assert_really_wrote(&large, 262_144, DISTINCT);
    println!(
        "tile-count independence: 65536 tiles peak={} finalize=+{}, 262144 tiles peak={} finalize=+{}",
        small.peak, small.finalize_growth, large.peak, large.finalize_growth
    );

    let slack = 256 * 1024;
    assert!(
        large.peak <= small.peak + slack,
        "the peak followed the tile count: {} tiles peaked at {} bytes, {} tiles at {} bytes",
        65_536,
        small.peak,
        262_144,
        large.peak
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_finalize_peak_grows_with_the_sort_buffer_it_was_given() {
    const TILES: u64 = 262_144;
    const DISTINCT: u64 = 3;
    const SMALL: usize = 4_096;
    const LARGE: usize = 262_144;

    let small = measure_write(TILES, DISTINCT, SMALL);
    let large = measure_write(TILES, DISTINCT, LARGE);

    assert_really_wrote(&small, TILES, DISTINCT);
    assert_really_wrote(&large, TILES, DISTINCT);
    println!(
        "sort-buffer scaling: {SMALL} records peak={}, {LARGE} records peak={}, delta={}",
        small.peak,
        large.peak,
        large.peak.saturating_sub(small.peak)
    );

    let buffer_delta = SPILL_BYTES_IN_MEMORY * (LARGE - SMALL) as u64;
    assert!(
        large.peak >= small.peak + buffer_delta / 2,
        "a 64x sort buffer moved the peak by only {} bytes ({} -> {}), which is less than half \
         of the {buffer_delta} bytes the buffer itself costs",
        large.peak.saturating_sub(small.peak),
        small.peak,
        large.peak
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn shrinking_the_sort_buffer_past_the_crossover_costs_more_than_it_saves() {
    const TILES: u64 = 262_144;
    const DISTINCT: u64 = 3;
    const NEAR_THE_MINIMUM: usize = 512;
    const FAR_BELOW: usize = 32;

    let sensible = measure_write(TILES, DISTINCT, NEAR_THE_MINIMUM);
    let too_small = measure_write(TILES, DISTINCT, FAR_BELOW);

    assert_really_wrote(&sensible, TILES, DISTINCT);
    assert_really_wrote(&too_small, TILES, DISTINCT);
    println!(
        "sort-buffer crossover: {NEAR_THE_MINIMUM} records peak={}, {FAR_BELOW} records peak={},          delta={}",
        sensible.peak,
        too_small.peak,
        too_small.peak.saturating_sub(sensible.peak)
    );

    assert!(
        too_small.peak > sensible.peak,
        "a buffer of {FAR_BELOW} records peaked at {} bytes and one of {NEAR_THE_MINIMUM} at {},          so shrinking the buffer did not cost anything and the run table is not where the          review said it is",
        too_small.peak,
        sensible.peak
    );

    for (records, measured) in [(NEAR_THE_MINIMUM, &sensible), (FAR_BELOW, &too_small)] {
        let bound = bound_for(TILES, records, DEDUPE_BUDGET_BYTES);
        assert!(
            measured.peak <= bound,
            "{records} sort-buffer records peaked at {} bytes over a bound of {bound}",
            measured.peak
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_finalize_peak_stays_under_the_stated_bound() {
    const TILES: u64 = 262_144;
    const DISTINCT: u64 = 257;
    const RECORDS: usize = 4_096;

    let measured = measure_write(TILES, DISTINCT, RECORDS);
    assert_really_wrote(&measured, TILES, DISTINCT);

    let bound = bound_for(TILES, RECORDS, DEDUPE_BUDGET_BYTES);
    println!(
        "absolute bound: peak={} finalize=+{} bound={bound} ({RECORDS} records, {DISTINCT} distinct)",
        measured.peak, measured.finalize_growth
    );
    assert!(
        measured.peak <= bound,
        "peak {} bytes over a bound of {bound} bytes for {RECORDS} sort-buffer records and \
         {DISTINCT} distinct payloads",
        measured.peak
    );
    assert!(
        measured.finalize_growth <= bound,
        "finalize alone added {} bytes on top of the add phase, over a bound of {bound}",
        measured.finalize_growth
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_add_phase_footprint_does_not_grow_with_the_distinct_payload_count() {
    const RECORDS: usize = 4_096;
    const FEW: u64 = 16_384;
    const MANY: u64 = 262_144;

    let few = measure_write(FEW, FEW, RECORDS);
    let many = measure_write(MANY, MANY, RECORDS);

    assert_really_wrote(&few, FEW, FEW);
    assert_really_wrote(&many, MANY, MANY);
    println!(
        "add-phase footprint: {FEW} distinct live={}, {MANY} distinct live={}, delta={}",
        few.add_phase_live,
        many.add_phase_live,
        many.add_phase_live.saturating_sub(few.add_phase_live)
    );

    let slack = 256 * 1024;
    assert!(
        many.add_phase_live <= few.add_phase_live + slack,
        "the add phase followed the payload count: {FEW} distinct payloads left {} bytes \
         resident and {MANY} left {} bytes",
        few.add_phase_live,
        many.add_phase_live
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_finalize_growth_does_not_follow_the_distinct_payload_count() {
    const RECORDS: usize = 4_096;
    const FEW: u64 = 16_384;
    const MANY: u64 = 262_144;

    let few = measure_write(FEW, FEW, RECORDS);
    let many = measure_write(MANY, MANY, RECORDS);

    assert_really_wrote(&few, FEW, FEW);
    assert_really_wrote(&many, MANY, MANY);
    println!(
        "finalize growth: {FEW} distinct +{}, {MANY} distinct +{}, delta={}",
        few.finalize_growth,
        many.finalize_growth,
        many.finalize_growth.saturating_sub(few.finalize_growth)
    );

    let slack = 256 * 1024;
    assert!(
        many.finalize_growth <= few.finalize_growth + slack,
        "finalize followed the payload count: {FEW} distinct payloads added {} bytes and \
         {MANY} added {} bytes",
        few.finalize_growth,
        many.finalize_growth
    );
}

#[test]
#[ignore = "stages roughly 240 MB of scratch; run with --ignored"]
#[cfg_attr(miri, ignore)]
fn the_finalize_peak_stays_under_the_stated_bound_at_two_million_payloads() {
    const TILES: u64 = 2_000_000;
    const RECORDS: usize = 4_096;

    let measured = measure_write(TILES, TILES, RECORDS);
    assert_really_wrote(&measured, TILES, TILES);

    let bound = bound_for(TILES, RECORDS, DEDUPE_BUDGET_BYTES);
    println!(
        "two million distinct payloads: peak={} finalize=+{} add-phase={} bound={bound}",
        measured.peak, measured.finalize_growth, measured.add_phase_live
    );
    assert!(
        measured.peak <= bound,
        "peak {} bytes over a bound of {bound} bytes at {TILES} distinct payloads",
        measured.peak
    );
}

fn peak_rss_bytes() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let kb: u64 = rest.trim().trim_end_matches(" kB").trim().parse().ok()?;
            return Some(kb * 1024);
        }
    }
    None
}

#[test]
#[ignore = "one process per row; set LIBVIPRS_RSS_PAYLOADS and run with --ignored"]
#[cfg_attr(miri, ignore)]
fn one_rss_row() {
    const PAYLOAD_BYTES: usize = 64;
    let payloads: u64 = std::env::var("LIBVIPRS_RSS_PAYLOADS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(500_000);

    let scratch = tempfile::tempdir().expect("a scratch directory");
    let zoom: u8 = (9..=14)
        .find(|z| (1u64 << z) * (1u64 << z) >= payloads)
        .unwrap_or_else(|| panic!("no zoom up to 14 addresses {payloads} tiles"));
    let side: u64 = 1 << zoom;

    let mut payload = vec![0u8; PAYLOAD_BYTES];

    let (_guard, baseline) = start_measuring();
    let mut writer = Writer::new(
        Discard::default(),
        scratch.path(),
        WriterOptions::default().with_tile_type(TileType::Png),
    )
    .expect("the writer opens");
    for index in 0..payloads {
        payload[..8].copy_from_slice(&index.to_le_bytes());
        let hash = content_hash(&payload);
        let x = (index % side) as u32;
        let y = (index / side) as u32;
        writer
            .add_tile_with_hash(zoom, x, y, &payload, hash)
            .expect("every tile is inside the grid");
    }
    let finished = writer.finish().expect("the archive finishes");
    let heap_peak = peak_over(baseline);

    assert_eq!(finished.header.addressed_tiles_count, payloads);
    assert_eq!(finished.header.tile_contents_count, payloads);

    let rss = peak_rss_bytes()
        .expect("peak RSS comes from /proc/self/status, so a row has to be measured on Linux");
    println!(
        "rss row: distinct_payloads={payloads} peak_rss_bytes={rss} peak_rss_mb={:.1} \
         heap_peak_bytes={heap_peak}",
        rss as f64 / 1_000_000.0
    );
}

#[test]
#[ignore = "stages over 4 GiB through the scratch directory; run with --ignored"]
#[cfg_attr(miri, ignore)]
fn an_archive_past_four_gibibytes_finalizes_in_bounded_memory() {
    const PAYLOAD_BYTES: usize = 16 * 1024 * 1024;
    const PAYLOADS: u64 = 272;
    const RECORDS: usize = 4_096;

    let scratch = tempfile::tempdir().expect("a scratch directory");
    let options = WriterOptions::default()
        .with_tile_type(TileType::Png)
        .with_sort_buffer_records(RECORDS)
        .with_dedupe_memory_bytes(DEDUPE_BUDGET_BYTES);

    let mut payload = vec![0u8; PAYLOAD_BYTES];

    let (_guard, baseline) = start_measuring();

    let mut writer =
        Writer::new(Discard::default(), scratch.path(), options).expect("the writer opens");

    let zoom: u8 = 9;
    let side: u64 = 1 << zoom;
    for index in 0..PAYLOADS {
        payload[..8].copy_from_slice(&index.to_le_bytes());
        let hash = content_hash(&payload);
        let x = (index % side) as u32;
        let y = (index / side) as u32;
        writer
            .add_tile_with_hash(zoom, x, y, &payload, hash)
            .expect("every tile is inside the grid");
    }
    let finished = writer.finish().expect("the archive finishes");
    let peak = peak_over(baseline);

    let expected = PAYLOADS * PAYLOAD_BYTES as u64;
    assert_eq!(
        finished.header.tile_data_length, expected,
        "the tile data section should be the sum of the distinct payloads"
    );
    assert!(
        finished.header.tile_data_length > u64::from(u32::MAX),
        "this profile exists to cross 4 GiB and only reached {}",
        finished.header.tile_data_length
    );
    assert_eq!(finished.header.addressed_tiles_count, PAYLOADS);

    let bound = bound_for(PAYLOADS, RECORDS, DEDUPE_BUDGET_BYTES);
    assert!(
        peak <= bound,
        "a 4.25 GiB archive peaked at {peak} bytes, over a bound of {bound}"
    );

    assert!(
        peak < PAYLOAD_BYTES as u64,
        "the measured peak {peak} is at least the {PAYLOAD_BYTES} byte payload buffer, so the          harness's own allocation is inside the measurement"
    );

    println!(
        "4 GiB profile: tile_data_length={} peak_heap_bytes={peak} bound={bound}",
        finished.header.tile_data_length
    );
}

#[test]
fn the_flat_index_maps_onto_distinct_tiles() {
    let _guard = MEASURING.lock().unwrap_or_else(|e| e.into_inner());
    let zoom: u8 = 9;
    let side: u64 = 1 << zoom;
    let mut seen = std::collections::BTreeSet::new();
    for index in [0u64, 1, side - 1, side, side + 1, side * side - 1] {
        let x = (index % side) as u32;
        let y = (index / side) as u32;
        assert!(
            u64::from(x) < side && u64::from(y) < side,
            "inside the grid"
        );
        let id = zxy_to_tileid(zoom, x, y).expect("inside the grid");
        assert!(seen.insert(id), "the flat index handed {id} in twice");
    }
    assert_eq!(seen.len(), 6, "six indices should map onto six tiles");
}

const DEFAULT_DEDUPE_BYTES: u64 = 8 * 1024 * 1024;

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1263_a_small_pyramid_with_the_default_budget_stays_small() {
    const TILES: u64 = 1_373;
    let measured = measure_write_with(TILES, TILES, 4096, None);
    assert_really_wrote(&measured, TILES, TILES);
    assert!(
        measured.add_phase_live < 1024 * 1024,
        "the add phase left {} bytes live for {TILES} payloads; the window should grow with the payloads, not be sized up front",
        measured.add_phase_live
    );
    assert!(
        measured.peak < 2 * 1024 * 1024,
        "peak {} bytes for {TILES} tiles with the default budget",
        measured.peak
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1263_a_mid_size_pyramid_with_the_default_budget_stays_proportionate() {
    const TILES: u64 = 21_851;
    let measured = measure_write_with(TILES, TILES, 4096, None);
    assert_really_wrote(&measured, TILES, TILES);
    let allowed = 3 * 65 * TILES + 1024 * 1024;
    assert!(
        measured.peak < allowed,
        "peak {} bytes for {TILES} payloads, allowed {allowed}",
        measured.peak
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1263_the_default_footprint_follows_the_payload_count() {
    let few = measure_write_with(1_000, 1_000, 4096, None);
    let many = measure_write_with(20_000, 20_000, 4096, None);
    assert!(
        few.add_phase_live * 4 < many.add_phase_live,
        "1000 payloads left {} live, 20000 left {}",
        few.add_phase_live,
        many.add_phase_live
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1263_a_large_pyramid_still_hits_the_same_cap() {
    const TILES: u64 = 262_144;
    let measured = measure_write_with(TILES, TILES, 4096, None);
    assert!(
        measured.add_phase_live <= DEFAULT_DEDUPE_BYTES + 1024 * 1024,
        "add phase left {} live, above the 8 MiB cap",
        measured.add_phase_live
    );
    assert!(
        measured.add_phase_live > DEFAULT_DEDUPE_BYTES / 2,
        "add phase left only {} live; the window should have grown toward its cap",
        measured.add_phase_live
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1263_growth_does_not_cost_dedupe_exactness() {
    const DISTINCT: u64 = 1_373;
    let measured = measure_write_with(DISTINCT * 3, DISTINCT, 4096, None);
    assert_really_wrote(&measured, DISTINCT * 3, DISTINCT);
}
