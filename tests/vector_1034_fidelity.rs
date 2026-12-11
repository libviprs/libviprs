//! Text, blocks, dimensions and hatches, and every gap reported (issue #1034).
//!
//! The tests here use a fake drawing and need no native library: they pin the policies (Model
//! Space only, a bound on what a decode may hold, text read the way a person reads it). The ones
//! that open real DWGs through the ACadSharp provider moved with it to
//! `crates/libviprs-dwg-acadsharp/tests/vector_1034_fidelity_native.rs` (#1826).

use std::collections::BTreeSet;
use std::path::Path;

use libviprs::cad::{
    CadDrawing, CadError, CadView, DecodeReport, Diagnostic, DiagnosticCode, Line, Primitive,
    PrimitiveSink, Text,
};
use libviprs::vector::mvt::Value;
use libviprs::vector::style::{SERVED_GLYPH_RANGES, glyph_available};
use libviprs::vector::tiler::{
    CollectTiles, TilerConfig, TilerError, build_archive_from_view, tile_primitives,
};

fn text(at: [f64; 2], h: f64, rot: f64, s: &str) -> Primitive {
    Text::new([at[0], at[1], 0.0], h, rot, s).unwrap().into()
}

fn frame() -> Primitive {
    Line::new([0.0, 0.0, 0.0], [1000.0, 600.0, 0.0])
        .unwrap()
        .into()
}

fn tile_texts(tiles: &CollectTiles) -> Vec<(u8, String, f64)> {
    let mut out = Vec::new();
    for (&(z, _, _), t) in &tiles.tiles {
        for l in t.layers.iter().filter(|l| l.name == "text") {
            for f in &l.features {
                let get = |k: &str| {
                    f.properties
                        .iter()
                        .find(|(n, _)| n == k)
                        .map(|(_, v)| v.clone())
                };
                if let (Some(Value::String(s)), Some(Value::Double(h))) =
                    (get("text"), get("height"))
                {
                    out.push((z, s, h));
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// The glyph ranges the style serves are the files that are there
// ---------------------------------------------------------------------------

#[test]
#[cfg_attr(miri, ignore)] // touches the filesystem, which Miri isolation blocks
fn the_declared_glyph_ranges_are_exactly_the_font_files_shipped() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("web/vector-viewer/public/fonts/Noto Sans Regular");
    let mut ranges: Vec<(u32, u32)> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| {
            let name = e.unwrap().file_name().into_string().unwrap();
            let stem = name.strip_suffix(".pbf")?.to_owned();
            let (a, b) = stem.split_once('-')?;
            Some((a.parse().ok()?, b.parse().ok()?))
        })
        .collect();
    ranges.sort_unstable();
    // Merge touching files into spans.
    let mut spans: Vec<(u32, u32)> = Vec::new();
    for (lo, hi) in ranges {
        match spans.last_mut() {
            Some(last) if last.1 + 1 == lo => last.1 = hi,
            _ => spans.push((lo, hi)),
        }
    }
    assert_eq!(spans, SERVED_GLYPH_RANGES.to_vec());
    assert!(glyph_available('A') && glyph_available('\u{2205}') && glyph_available('\u{b0}'));
    assert!(!glyph_available('\u{4e2d}') && !glyph_available('\u{3000}'));
}

// ---------------------------------------------------------------------------
// Text, read as a person reads it
// ---------------------------------------------------------------------------

#[test]
fn mtext_formatting_is_read_and_its_losses_are_reported() {
    let prims = vec![
        frame(),
        text([100.0, 500.0], 60.0, 0.0, r#"4'-0{\H1x;\S1#4;}""#),
        text(
            [100.0, 300.0],
            60.0,
            0.0,
            r"Line one\PLine {\fArial|b1;two}",
        ),
        text([100.0, 200.0], 60.0, 0.0, r"\A1;7.0711"),
        text([100.0, 100.0], 60.0, 0.0, r"\A1;"),
        text([500.0, 500.0], 60.0, 0.0, "\u{4e2d}\u{6587} ok"),
    ];
    let mut out = CollectTiles::default();
    let (report, _) =
        tile_primitives(&prims, &TilerConfig::default().with_max_zoom(5), &mut out).unwrap();

    let texts: BTreeSet<String> = tile_texts(&out).into_iter().map(|t| t.1).collect();
    assert!(texts.contains("4'-01/4\""), "{texts:?}");
    assert!(texts.contains("Line one\nLine two"), "{texts:?}");
    assert!(texts.contains("7.0711"));
    assert!(
        texts.iter().all(|t| !t.contains('\\') && !t.contains('{')),
        "{texts:?}"
    );

    // What was let go is counted and said.
    assert_eq!(
        report.culled_empty_text, 1,
        "the string that was only formatting"
    );
    assert_eq!(report.fonts_substituted.get("Arial"), Some(&1));
    assert_eq!(report.text_codes_ignored.get(&'H'), Some(&1));
    assert_eq!(report.text_codes_ignored.get(&'A'), Some(&2));
    assert_eq!(report.glyphs_unavailable.get(&'\u{4e2d}'), Some(&1));
    assert_eq!(report.glyphs_unavailable.get(&'\u{6587}'), Some(&1));
    let codes: BTreeSet<DiagnosticCode> = report.diagnostics.iter().map(Diagnostic::code).collect();
    assert!(codes.contains(&DiagnosticCode::FONT_SUBSTITUTED));
    assert!(codes.contains(&DiagnosticCode::GLYPH_UNAVAILABLE));
    assert!(codes.contains(&DiagnosticCode::TEXT_FORMAT_IGNORED));
    // The font diagnostic names the font.
    assert!(
        report
            .diagnostics
            .iter()
            .any(|d| d.message().contains("Arial"))
    );
}

#[test]
fn multi_line_text_is_one_label_with_line_breaks() {
    let prims = vec![
        frame(),
        text(
            [100.0, 300.0],
            80.0,
            0.0,
            "this is a Mtext\nwith multiple lines in it",
        ),
    ];
    let mut out = CollectTiles::default();
    tile_primitives(&prims, &TilerConfig::default().with_max_zoom(4), &mut out).unwrap();
    let t = tile_texts(&out);
    assert!(
        t.iter()
            .all(|(_, s, _)| s == "this is a Mtext\nwith multiple lines in it")
    );
    assert!(!t.is_empty());
}

#[test]
fn diagnostics_are_bounded_however_many_distinct_gaps_there_are() {
    let mut prims = vec![frame()];
    for i in 0..600u32 {
        let c = char::from_u32(0x4e00 + i).unwrap();
        prims.push(text(
            [
                10.0 + f64::from(i % 50) * 18.0,
                50.0 + f64::from(i / 50) * 40.0,
            ],
            12.0,
            0.0,
            &c.to_string(),
        ));
    }
    let mut out = CollectTiles::default();
    let (report, _) =
        tile_primitives(&prims, &TilerConfig::default().with_max_zoom(2), &mut out).unwrap();
    assert_eq!(
        report.glyphs_unavailable.len(),
        600,
        "every character is counted"
    );
    assert_eq!(
        report.diagnostics.len(),
        libviprs::vector::tiler::TilerReport::DIAGNOSTIC_LIMIT
    );
    assert_eq!(
        report.dropped_diagnostics,
        600 - libviprs::vector::tiler::TilerReport::DIAGNOSTIC_LIMIT as u64
    );
}

// ---------------------------------------------------------------------------
// Policies, against a fake drawing
// ---------------------------------------------------------------------------

struct Fake {
    views: Vec<CadView>,
    primitives: usize,
    emitted: std::cell::Cell<usize>,
    fail_after: Option<usize>,
}

impl CadDrawing for Fake {
    fn views(&self) -> Result<Vec<CadView>, CadError> {
        Ok(self.views.clone())
    }

    fn decode(
        &self,
        _view: u32,
        sink: &mut dyn PrimitiveSink,
        report: &mut DecodeReport,
    ) -> Result<(), CadError> {
        for i in 0..self.primitives {
            if self.fail_after == Some(i) {
                report.push(Diagnostic::from_code(
                    DiagnosticCode::UNSUPPORTED_ENTITY,
                    "a thing before the failure",
                ));
                return Err(CadError::provider("fake", "gave up"));
            }
            let x = i as f64;
            sink.primitive(Line::new([x, 0.0, 0.0], [x, 10.0, 0.0])?.into())?;
            self.emitted.set(self.emitted.get() + 1);
            report.record(libviprs::cad::PrimitiveKind::Line);
        }
        report.mark_complete();
        sink.finish()
    }
}

fn model_and_layout() -> Vec<CadView> {
    vec![
        CadView::new(0, 0, [0.0, 0.0, 100.0, 100.0], 0, "Model"),
        CadView::new(1, 1, [0.0, 0.0, 420.0, 297.0], 0, "Layout1"),
    ]
}

fn scratch(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("fid1034-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
#[cfg_attr(miri, ignore)] // touches the filesystem, which Miri isolation blocks
fn paper_space_is_refused_until_it_is_enabled() {
    let d = Fake {
        views: model_and_layout(),
        primitives: 5,
        emitted: 0.into(),
        fail_after: None,
    };
    let dir = scratch("layout");
    let path = dir.join("l.pmtiles");
    let r = build_archive_from_view(&d, 1, &TilerConfig::default().with_max_zoom(2), &path, "x");
    assert!(
        matches!(r, Err(TilerError::ViewNotEnabled { index: 1, ref name }) if name == "Layout1"),
        "{r:?}"
    );
    assert_eq!(
        d.emitted.get(),
        0,
        "nothing was decoded for a view that is not enabled"
    );
    assert!(!path.exists());
    // Model Space is.
    assert!(
        build_archive_from_view(&d, 0, &TilerConfig::default().with_max_zoom(2), &path, "x")
            .is_ok()
    );
    assert!(matches!(
        build_archive_from_view(&d, 7, &TilerConfig::default(), &path, "x"),
        Err(TilerError::Decode(CadError::NoSuchView { index: 7, .. }))
    ));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
#[cfg_attr(miri, ignore)] // touches the filesystem, which Miri isolation blocks
fn a_repeated_block_is_stopped_at_the_primitive_budget_not_at_out_of_memory() {
    let d = Fake {
        views: model_and_layout(),
        primitives: 1_000_000,
        emitted: 0.into(),
        fail_after: None,
    };
    let dir = scratch("budget");
    let cfg = TilerConfig {
        max_primitives: 1_000,
        ..TilerConfig::default().with_max_zoom(2)
    };
    let r = build_archive_from_view(&d, 0, &cfg, dir.join("b.pmtiles"), "x");
    assert!(
        matches!(r, Err(TilerError::TooManyPrimitives { limit: 1_000 })),
        "{r:?}"
    );
    // The decode was stopped as soon as the budget was passed, not run to the
    // end and checked afterwards.
    assert_eq!(d.emitted.get(), 1_000);
    assert!(!dir.join("b.pmtiles").exists());
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
#[cfg_attr(miri, ignore)] // touches the filesystem, which Miri isolation blocks
fn a_decode_that_fails_keeps_what_it_reported() {
    let d = Fake {
        views: model_and_layout(),
        primitives: 100,
        emitted: 0.into(),
        fail_after: Some(10),
    };
    let dir = scratch("fail");
    let r = build_archive_from_view(
        &d,
        0,
        &TilerConfig::default().with_max_zoom(2),
        dir.join("f.pmtiles"),
        "x",
    );
    match r {
        Err(TilerError::DecodeFailed { report, .. }) => {
            assert_eq!(report.counts().total(), 10);
            assert!(
                report
                    .diagnostics()
                    .iter()
                    .any(|x| x.message().contains("before the failure"))
            );
        }
        other => panic!("{other:?}"),
    }
    let _ = std::fs::remove_dir_all(dir);
}
