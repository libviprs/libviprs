//! Text, blocks, dimensions and hatches of real DWGs through the ACadSharp provider (issue #1034).
//!
//! These were the native half of `tests/vector_1034_fidelity.rs` in libviprs and moved here with the
//! provider (#1826). They open DWGs from `tests/fixtures/cad/g13/` of the repository, need the
//! NativeAOT archive and skip without it, unless `LIBVIPRS_REQUIRE_ACADSHARP_NATIVE=1`.

use std::collections::BTreeSet;
use std::path::Path;

use libviprs::cad::{DecodeReport, DiagnosticCode, Primitive};
use libviprs::vector::mvt::Value;
use libviprs::vector::tiler::{
    CollectTiles, TilerConfig, TilerError, build_archive_from_view, tile_primitives,
};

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

fn scratch(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("fid1034-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

use libviprs_dwg_acadsharp::AcadSharpDecoder;
use libviprs::cad::{CadDecoder, CadSource, CollectSink};

fn decoder() -> Option<AcadSharpDecoder> {
    match AcadSharpDecoder::new() {
        Ok(d) => Some(d),
        Err(e) => {
            assert!(
                std::env::var("LIBVIPRS_REQUIRE_ACADSHARP_NATIVE").as_deref() != Ok("1"),
                "native lane required: {e:?}"
            );
            eprintln!("skipped: {e}");
            None
        }
    }
}

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(
        Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))
            .join("tests/fixtures/cad/g13")
            .join(format!("{name}.dwg")),
    )
    .unwrap()
}

fn decode(d: &AcadSharpDecoder, name: &str) -> (Vec<Primitive>, DecodeReport) {
    let bytes = fixture(name);
    let drawing = d.open(CadSource::Bytes(&bytes)).unwrap();
    let mut sink = CollectSink::new();
    let mut report = DecodeReport::new();
    let _ = drawing.decode(0, &mut sink, &mut report);
    (sink.into_collected(), report)
}

fn codes(r: &DecodeReport) -> BTreeSet<u32> {
    r.diagnostics().iter().map(|d| d.code().get()).collect()
}

fn convert(
    d: &AcadSharpDecoder,
    name: &str,
    view: u32,
    cfg: &TilerConfig,
) -> Result<(libviprs::vector::tiler::TilerReport, DecodeReport), TilerError> {
    let bytes = fixture(name);
    let drawing = d.open(CadSource::Bytes(&bytes)).unwrap();
    let dir = scratch(name);
    let r = build_archive_from_view(drawing.as_ref(), view, cfg, dir.join("o.pmtiles"), name);
    let _ = std::fs::remove_dir_all(dir);
    r
}

fn tiles_of(d: &AcadSharpDecoder, name: &str, max_zoom: u8) -> CollectTiles {
    let (prims, _) = decode(d, name);
    let mut out = CollectTiles::default();
    tile_primitives(
        &prims,
        &TilerConfig::default().with_max_zoom(max_zoom),
        &mut out,
    )
    .unwrap();
    out
}

#[test]
#[cfg_attr(miri, ignore)] // touches the filesystem, which Miri isolation blocks
fn text_and_mtext_are_visible_in_the_tiles() {
    let Some(d) = decoder() else { return };
    let out = tiles_of(&d, "g13_text", 12);
    let found: BTreeSet<String> = tile_texts(&out).into_iter().map(|t| t.1).collect();
    assert!(found.contains("VIPRS-G13-TEXT"), "{found:?}");
    assert!(found.contains("VIPRS-G13-MTEXT"), "{found:?}");
}

#[test]
#[cfg_attr(miri, ignore)] // touches the filesystem, which Miri isolation blocks
fn a_very_long_string_is_one_label_not_a_crash() {
    let Some(d) = decoder() else { return };
    let (prims, _) = decode(&d, "g13_long_text");
    assert_eq!(prims.len(), 1);
    let Primitive::Text(t) = &prims[0] else {
        panic!()
    };
    let len = t.content().chars().count();
    let mut out = CollectTiles::default();
    let (rep, _) =
        tile_primitives(&prims, &TilerConfig::default().with_max_zoom(10), &mut out).unwrap();
    eprintln!(
        "MEASURED g13_long_text: {len} chars, culled_text {}, text written {}",
        rep.culled_text, rep.text
    );
    // The label is a few hundred times wider than it is tall, so it is
    // small in a world sized to its width. It is drawn from the zoom its
    // height reaches the minimum, and counted as culled below that.
    assert!(rep.text >= 1, "never drawn: {rep:?}");
    assert!(rep.culled_text >= 1, "and the lower zooms are counted");
    assert!(tile_texts(&out).iter().all(|t| t.1.chars().count() == len));
}

#[test]
#[cfg_attr(miri, ignore)] // touches the filesystem, which Miri isolation blocks
fn nested_blocks_are_visible() {
    let Some(d) = decoder() else { return };
    for name in [
        "g13_insert",
        "g13_deep_blocks",
        "g13_ocs_rotated",
        "g13_slot_block",
    ] {
        let (prims, report) = decode(&d, name);
        let expanded = prims
            .iter()
            .filter(|p| match p {
                Primitive::Line(x) => x.origin().is_expanded_insert(),
                Primitive::Polyline(x) => x.origin().is_expanded_insert(),
                Primitive::Arc(x) => x.origin().is_expanded_insert(),
                Primitive::Circle(x) => x.origin().is_expanded_insert(),
                _ => false,
            })
            .count();
        assert!(expanded > 0, "{name}: nothing came from an expanded insert");
        assert!(report.is_complete(), "{name}");
        // And it reaches the tiles.
        let mut out = CollectTiles::default();
        let (rep, _) =
            tile_primitives(&prims, &TilerConfig::default().with_max_zoom(4), &mut out)
                .unwrap();
        assert!(rep.points > 0 && rep.tiles > 0, "{name}");
    }
}

#[test]
#[cfg_attr(miri, ignore)] // touches the filesystem, which Miri isolation blocks
fn a_block_inserted_thirty_thousand_times_stays_inside_its_budgets() {
    let Some(d) = decoder() else { return };
    let (prims, report) = decode(&d, "g13_many_inserts");
    assert_eq!(prims.len(), 30_000);
    assert!(report.is_complete());
    let mut out = CollectTiles::default();
    let cfg = TilerConfig::default().with_max_zoom(8);
    let t = std::time::Instant::now();
    let (rep, _) = tile_primitives(&prims, &cfg, &mut out).unwrap();
    eprintln!(
        "MEASURED g13_many_inserts: 30000 primitives -> {} tiles, {} points, largest tile {} bytes, {:.2?}",
        rep.tiles,
        rep.points,
        rep.largest_tile_bytes,
        t.elapsed()
    );
    assert_eq!(rep.oversized_count, 0);
    assert!(rep.largest_tile_bytes < cfg.max_tile_bytes);
    assert!(t.elapsed().as_secs() < 120);

    // The memory bound for repeats is the primitive budget.
    let tight = TilerConfig {
        max_primitives: 5_000,
        ..cfg
    };
    assert!(matches!(
        convert(&d, "g13_many_inserts", 0, &tight),
        Err(TilerError::TooManyPrimitives { limit: 5_000 })
    ));
}

#[test]
#[cfg_attr(miri, ignore)] // touches the filesystem, which Miri isolation blocks
fn dimensions_are_readable() {
    let Some(d) = decoder() else { return };
    let (prims, _) = decode(&d, "g13_dimension");
    assert_eq!(
        prims
            .iter()
            .filter(|p| matches!(p, Primitive::Text(_)))
            .count(),
        1
    );
    assert_eq!(
        prims
            .iter()
            .filter(|p| matches!(p, Primitive::Line(_)))
            .count(),
        3
    );
    let out = tiles_of(&d, "g13_dimension", 14);
    let t = tile_texts(&out);
    assert!(
        t.iter()
            .any(|(_, s, h)| s == "10" && (*h - 0.18).abs() < 1e-9),
        "{t:?}"
    );
    // The extension and dimension lines are in the tiles with it.
    let lines: usize = out
        .tiles
        .values()
        .flat_map(|t| t.layers.iter())
        .filter(|l| l.name == "lines")
        .count();
    assert!(lines > 0);
}

#[test]
#[cfg_attr(miri, ignore)] // touches the filesystem, which Miri isolation blocks
fn pathological_dimension_nesting_fails_bounded_and_says_so() {
    let Some(d) = decoder() else { return };
    let t = std::time::Instant::now();
    let r = convert(
        &d,
        "g13_dimension_deep",
        0,
        &TilerConfig::default().with_max_zoom(2),
    );
    assert!(t.elapsed().as_secs() < 60, "took {:?}", t.elapsed());
    match r {
        Err(TilerError::DecodeFailed { report, .. }) => {
            assert!(
                report
                    .errors()
                    .any(|e| e.code() == DiagnosticCode::DECODE_FAILED)
            );
        }
        other => panic!("{other:?}"),
    }
}

#[test]
#[cfg_attr(miri, ignore)] // touches the filesystem, which Miri isolation blocks
fn hatches_are_drawn_as_outlines_and_every_gap_is_reported() {
    let Some(d) = decoder() else { return };
    let (prims, report) = decode(&d, "g13_hatch");
    assert_eq!(
        prims
            .iter()
            .filter(|p| matches!(p, Primitive::Polygon(_)))
            .count(),
        3
    );
    let c = codes(&report);
    // Pattern-only hatch, a loop that is not a polygon, and a spline
    // refused for a zero weight: all three said.
    for expected in [103, 104, 502] {
        assert!(c.contains(&expected), "{c:?}");
    }
    let mut out = CollectTiles::default();
    let (rep, _) =
        tile_primitives(&prims, &TilerConfig::default().with_max_zoom(5), &mut out).unwrap();
    assert!(rep.points > 0);
    assert!(
        out.tiles
            .values()
            .flat_map(|t| &t.layers)
            .all(|l| l.name != "fills" || l.features.is_empty())
    );
}

#[test]
#[cfg_attr(miri, ignore)] // touches the filesystem, which Miri isolation blocks
fn entities_that_are_not_drawn_are_always_in_the_report() {
    let Some(d) = decoder() else { return };
    for name in [
        "g13_solid",
        "g13_point",
        "g13_mline",
        "g13_leader",
        "g13_wipeout",
        "g13_mesh",
        "g13_face3d",
        "g13_tolerance",
        "g13_unsupported",
    ] {
        let (prims, report) = decode(&d, name);
        assert!(prims.is_empty(), "{name} draws {} primitives", prims.len());
        let c = codes(&report);
        assert!(
            c.contains(&100),
            "{name}: nothing was drawn and UNSUPPORTED_ENTITY is not in {c:?}"
        );
        assert!(
            c.contains(&108),
            "{name}: and the view is not marked empty: {c:?}"
        );
    }
    for name in ["g13_xref", "g13_xref_long"] {
        let (_, report) = decode(&d, name);
        assert!(codes(&report).contains(&105), "{name}: UNRESOLVED_BLOCK");
    }
    let (_, report) = decode(&d, "g13_nonuniform");
    assert!(codes(&report).contains(&106));
    let (_, report) = decode(&d, "g13_nan_bulge");
    assert!(codes(&report).contains(&107));
}

#[test]
#[cfg_attr(miri, ignore)] // touches the filesystem, which Miri isolation blocks
fn a_view_with_nothing_drawable_is_an_error_not_an_empty_archive() {
    let Some(d) = decoder() else { return };
    let r = convert(
        &d,
        "g13_unsupported",
        0,
        &TilerConfig::default().with_max_zoom(2),
    );
    assert!(matches!(r, Err(TilerError::NoGeometry)), "{r:?}");
}

#[test]
#[cfg_attr(miri, ignore)] // touches the filesystem, which Miri isolation blocks
fn layouts_are_not_converted_even_when_the_drawing_has_them() {
    let Some(d) = decoder() else { return };
    let r = convert(&d, "g13_text", 1, &TilerConfig::default().with_max_zoom(2));
    assert!(
        matches!(r, Err(TilerError::ViewNotEnabled { index: 1, .. })),
        "{r:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)] // touches the filesystem, which Miri isolation blocks
fn the_real_drawings_formatting_codes_are_read_and_counted() {
    let Some(d) = decoder() else { return };
    let bytes = include_bytes!("../../../tests/fixtures/cad/sample_AC1018.dwg");
    let drawing = d.open(CadSource::Bytes(bytes)).unwrap();
    let dir = scratch("sample");
    let (rep, _) = build_archive_from_view(
        drawing.as_ref(),
        0,
        &TilerConfig::default().with_max_zoom(9),
        dir.join("s.pmtiles"),
        "s",
    )
    .unwrap();
    let _ = std::fs::remove_dir_all(dir);
    // `4'-0{\H1x;\S1#4;}"` and `\A1;7.0711` are in this drawing.
    assert!(
        rep.text_codes_ignored.get(&'H').copied().unwrap_or(0) >= 1,
        "{:?}",
        rep.text_codes_ignored
    );
    assert!(rep.text_codes_ignored.get(&'A').copied().unwrap_or(0) >= 1);
    assert!(
        rep.diagnostics
            .iter()
            .any(|d| d.code() == DiagnosticCode::TEXT_FORMAT_IGNORED)
    );
    eprintln!(
        "MEASURED sample_AC1018 text: ignored codes {:?}, fonts {:?}, glyphs {:?}",
        rep.text_codes_ignored, rep.fonts_substituted, rep.glyphs_unavailable
    );
}
