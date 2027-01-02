#![cfg(feature = "pvec-raster-thumbnail")]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

use libviprs::cad::CadSource;
use libviprs::pvec::SourceLimits;
use libviprs::pvec::SourceUnit;
use libviprs::pvec::thumbnail::ThumbnailError;
use libviprs::pvec::writer::SpillConfig;
use libviprs::pvec_convert::{PvecConversion, PvecConvertError};
use libviprs::{CancelToken, CollectingObserver, EngineEvent};

#[path = "common/pvec_bench.rs"]
mod pvec_bench;

const MIB: u64 = 1 << 20;

fn scratch(tag: &str) -> PathBuf {
    static NEXT: AtomicU32 = AtomicU32::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("libviprs-{tag}-{}-{n}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn sample() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/cad/sample_AC1018.dwg")
}

fn splines() -> Vec<u8> {
    pvec_bench::generate("spline_heavy", &serde_json::json!({ "splines": 2000 }))
}

fn plant() -> Vec<u8> {
    pvec_bench::generate(
        "large_industrial",
        &serde_json::json!({ "entities": 20_000, "parts": 20 }),
    )
}

fn full_and_only(
    tag: &str,
    source: CadSource<'_>,
    unit: SourceUnit,
    width: u32,
) -> (
    libviprs::pvec_convert::PvecConversionOutput,
    (Vec<u8>, libviprs::pvec::thumbnail::ThumbnailStats),
) {
    let dir = scratch(tag);
    let full = PvecConversion::new(source, &dir.join("full.pvec"))
        .unit(unit)
        .thumbnail(width)
        .convert()
        .expect("the full conversion runs");
    let only = PvecConversion::new(source, &dir.join("only.pvec"))
        .unit(unit)
        .convert_thumbnail(width)
        .expect("the thumbnail-only conversion runs");
    let _ = fs::remove_dir_all(&dir);
    (full, only)
}

fn same_picture(tag: &str, source: CadSource<'_>, unit: SourceUnit, width: u32) {
    let (full, (png, stats)) = full_and_only(tag, source, unit, width);
    assert!(
        Some(&png) == full.thumbnail.as_ref(),
        "{tag} at {width} px: the PNG differs from the full conversion's"
    );
    assert_eq!(
        Some(stats),
        full.thumbnail_stats,
        "{tag} at {width} px: the stats differ from the full conversion's"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn pvec_1997_png_equals_the_full_conversions_on_the_sample() {
    let path = sample();
    for width in [128u32, 512] {
        same_picture(
            "t1-sample",
            CadSource::Path(&path),
            SourceUnit::Meters,
            width,
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn pvec_1997_png_equals_the_full_conversions_on_splines() {
    let bytes = splines();
    for width in [128u32, 512] {
        same_picture(
            "t2-splines",
            CadSource::Bytes(&bytes),
            SourceUnit::Millimeters,
            width,
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn pvec_1997_png_equals_the_full_conversions_on_a_plant() {
    let bytes = plant();
    for width in [128u32, 512] {
        same_picture(
            "t3-plant",
            CadSource::Bytes(&bytes),
            SourceUnit::Meters,
            width,
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn pvec_1997_the_width_given_to_it_wins_over_an_earlier_thumbnail_call() {
    let path = sample();
    let dir = scratch("t4-width");
    let (png, stats) = PvecConversion::new(CadSource::Path(&path), &dir.join("a.pvec"))
        .thumbnail(64)
        .convert_thumbnail(256)
        .expect("converts");
    let (reference, _) = PvecConversion::new(CadSource::Path(&path), &dir.join("b.pvec"))
        .convert_thumbnail(256)
        .expect("converts");
    assert!(png == reference, "the later width decides");
    assert_eq!(stats.width, 256);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
#[cfg_attr(miri, ignore)]
fn pvec_1997_no_file_is_written_when_only_the_png_is_wanted() {
    let path = sample();
    let dir = scratch("t5-nofile");
    let dest = dir.join("nothing.pvec");
    PvecConversion::new(CadSource::Path(&path), &dest)
        .convert_thumbnail(128)
        .expect("converts");
    let left: Vec<_> = fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert!(left.is_empty(), "the directory holds {left:?}");
    assert!(!dest.exists(), "the artifact was published");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
#[cfg_attr(miri, ignore)]
fn pvec_1997_neither_the_writer_nor_the_publish_runs() {
    let path = sample();
    let dir = scratch("t6-events");
    let kept = |events: &[EngineEvent]| {
        events
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    EngineEvent::ConversionArtifactWritten { .. }
                        | EngineEvent::ConversionPublished
                )
            })
            .count()
    };
    let full = Arc::new(CollectingObserver::new());
    PvecConversion::new(CadSource::Path(&path), &dir.join("full.pvec"))
        .thumbnail(128)
        .observer(full.clone())
        .convert()
        .expect("converts");
    assert_eq!(
        kept(&full.events()),
        2,
        "the full path writes and publishes"
    );
    let only = Arc::new(CollectingObserver::new());
    PvecConversion::new(CadSource::Path(&path), &dir.join("only.pvec"))
        .observer(only.clone())
        .convert_thumbnail(128)
        .expect("converts");
    assert_eq!(
        kept(&only.events()),
        0,
        "the thumbnail-only path does neither"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
#[cfg_attr(miri, ignore)]
fn pvec_1997_the_full_conversion_still_writes_and_publishes() {
    let path = sample();
    let dir = scratch("t7-default");
    let dest = dir.join("sheet.pvec");
    let out = PvecConversion::new(CadSource::Path(&path), &dest)
        .convert()
        .expect("converts");
    assert!(dest.exists() && out.written > 0);
    assert!(out.thumbnail.is_none());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
#[cfg_attr(miri, ignore)]
fn pvec_1997_a_drawing_without_a_curve_gives_the_full_conversions_answer() {
    let bytes = pvec_bench::generate("simple", &serde_json::json!({ "entities": 0 }));
    let dir = scratch("t12-empty");
    let full = PvecConversion::new(CadSource::Bytes(&bytes), &dir.join("f.pvec"))
        .unit(SourceUnit::Meters)
        .thumbnail(128)
        .convert();
    let only = PvecConversion::new(CadSource::Bytes(&bytes), &dir.join("o.pvec"))
        .unit(SourceUnit::Meters)
        .convert_thumbnail(128);
    match (full, only) {
        (Ok(full), Ok((png, stats))) => {
            assert!(
                Some(&png) == full.thumbnail.as_ref(),
                "the same blank picture"
            );
            assert_eq!(Some(stats), full.thumbnail_stats);
        }
        (Err(full), Err(only)) => assert_eq!(format!("{full:?}"), format!("{only:?}")),
        (full, only) => panic!(
            "the two disagree: {:?} against {:?}",
            full.map(|_| ()),
            only.map(|_| ())
        ),
    }
    let _ = fs::remove_dir_all(&dir);
}

fn both_errors(
    tag: &str,
    tune: impl Fn(PvecConversion<'_>) -> PvecConversion<'_>,
    bytes: &[u8],
    width: u32,
) -> (PvecConvertError, PvecConvertError) {
    let dir = scratch(tag);
    let full = tune(PvecConversion::new(
        CadSource::Bytes(bytes),
        &dir.join("f.pvec"),
    ))
    .thumbnail(width)
    .convert()
    .expect_err("the full conversion fails");
    let only = tune(PvecConversion::new(
        CadSource::Bytes(bytes),
        &dir.join("o.pvec"),
    ))
    .convert_thumbnail(width)
    .expect_err("the thumbnail-only conversion fails");
    let _ = fs::remove_dir_all(&dir);
    (full, only)
}

#[test]
#[cfg_attr(miri, ignore)]
fn pvec_1997_the_allocation_budget_is_the_same_typed_error() {
    let bytes = splines();
    let (full, only) = both_errors(
        "t8-budget",
        |c| {
            let mut limits = SourceLimits::default();
            limits.max_allocation_bytes = 32 * MIB;
            c.unit(SourceUnit::Millimeters).limits(limits)
        },
        &bytes,
        4096,
    );
    for e in [&full, &only] {
        assert!(
            matches!(
                e,
                PvecConvertError::AllocationBudget {
                    stage: "thumbnail",
                    ..
                }
            ),
            "{e:?}"
        );
    }
    assert_eq!(format!("{full:?}"), format!("{only:?}"));
}

#[test]
#[cfg_attr(miri, ignore)]
fn pvec_1997_a_cancelled_token_and_a_deadline_are_the_same_typed_errors() {
    let bytes = plant();
    let cancelled = CancelToken::new();
    cancelled.cancel();
    let (full, only) = both_errors(
        "t9-cancel",
        |c| c.unit(SourceUnit::Meters).cancel(cancelled.clone()),
        &bytes,
        128,
    );
    assert!(matches!(full, PvecConvertError::Cancelled), "{full:?}");
    assert!(matches!(only, PvecConvertError::Cancelled), "{only:?}");
    let (full, only) = both_errors(
        "t9-deadline",
        |c| {
            c.unit(SourceUnit::Meters)
                .deadline(Duration::from_millis(1))
        },
        &bytes,
        128,
    );
    assert!(matches!(full, PvecConvertError::Deadline), "{full:?}");
    assert!(matches!(only, PvecConvertError::Deadline), "{only:?}");
}

#[test]
#[cfg_attr(miri, ignore)]
fn pvec_1997_a_bad_width_and_a_bad_source_are_the_same_typed_errors() {
    let bytes = splines();
    let (full, only) = both_errors("t10-zero", |c| c.unit(SourceUnit::Millimeters), &bytes, 0);
    for e in [&full, &only] {
        assert!(
            matches!(e, PvecConvertError::Thumbnail(ThumbnailError::ZeroWidth)),
            "{e:?}"
        );
    }
    let (full, only) = both_errors(
        "t10-huge",
        |c| c.unit(SourceUnit::Millimeters),
        &bytes,
        100_000,
    );
    for e in [&full, &only] {
        assert!(
            matches!(
                e,
                PvecConvertError::Thumbnail(ThumbnailError::TooLarge { .. })
            ),
            "{e:?}"
        );
    }
    let (full, only) = both_errors(
        "t10-open",
        |c| c.unit(SourceUnit::Millimeters),
        b"not a drawing",
        128,
    );
    for e in [&full, &only] {
        assert!(matches!(e, PvecConvertError::Open(_)), "{e:?}");
    }
    assert_eq!(format!("{full:?}"), format!("{only:?}"));
}

#[test]
#[cfg_attr(miri, ignore)]
fn pvec_1997_a_spilling_conversion_still_gives_the_same_png() {
    let path = sample();
    let dir = scratch("t11-spill");
    let root = |name: &str| {
        let root = dir.join(name);
        fs::create_dir_all(&root).unwrap();
        SpillConfig { root, budget: 4096 }
    };
    let full = PvecConversion::new(CadSource::Path(&path), &dir.join("f.pvec"))
        .spill(root("full-root"))
        .thumbnail(128)
        .convert()
        .expect("converts");
    let (png, stats) = PvecConversion::new(CadSource::Path(&path), &dir.join("o.pvec"))
        .spill(root("only-root"))
        .convert_thumbnail(128)
        .expect("converts");
    assert!(
        Some(&png) == full.thumbnail.as_ref(),
        "the spilled picture is the full path's spilled picture"
    );
    assert_eq!(stats.width, 128);
    let _ = fs::remove_dir_all(&dir);
}
