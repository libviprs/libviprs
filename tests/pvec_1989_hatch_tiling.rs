#![cfg(feature = "pvec-convert")]

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use acadrust::entities::{
    BoundaryEdge, BoundaryPath, Hatch, HatchPattern, HatchPatternLine, PolylineEdge,
};
use acadrust::objects::ObjectType;
use acadrust::types::Vector2;
use acadrust::{CadDocument, DwgWriter, EntityType};
use libviprs::cad::CadSource;
use libviprs::pvec::components::StreamSelection;
use libviprs::pvec::dwg_acadrust::AcadrustProvider;
use libviprs::pvec::publish::open_published;
use libviprs::pvec::{SourceUnit, ViewProfile};
use libviprs::pvec_convert::{PvecConversion, PvecConversionOutput};
use pvec_facade::components::{
    Fill, FillPaintStream, FillRule, FillSource, HatchStream, Tiling, TilingPrimitive,
};

const SHEET: &str = "A3";

type Family = ([f64; 2], [f64; 2], [f64; 2], Vec<f64>);

struct Run {
    out: PvecConversionOutput,
    hatch: HatchStream,
    paint: Option<FillPaintStream>,
}

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("libviprs-1989-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn line(angle_deg: f64, offset: [f64; 2], dashes: &[f64]) -> HatchPatternLine {
    HatchPatternLine {
        angle: angle_deg.to_radians(),
        base_point: Vector2::new(0.0, 0.0),
        offset: Vector2::new(offset[0], offset[1]),
        dash_lengths: dashes.to_vec(),
    }
}

fn pattern_hatch(x0: f64, pattern: Vec<HatchPatternLine>) -> EntityType {
    let mut p = HatchPattern::new("CUSTOM");
    for l in pattern {
        p.add_line(l);
    }
    let mut hatch = Hatch::with_pattern(p);
    let mut path = BoundaryPath::external();
    path.add_edge(BoundaryEdge::Polyline(PolylineEdge::new(
        vec![
            Vector2::new(x0, 0.0),
            Vector2::new(x0 + 60.0, 0.0),
            Vector2::new(x0 + 60.0, 60.0),
            Vector2::new(x0, 60.0),
        ],
        true,
    )));
    hatch.add_path(path);
    EntityType::Hatch(Box::new(hatch))
}

fn solid_hatch() -> EntityType {
    let mut hatch = Hatch::solid();
    let mut path = BoundaryPath::external();
    path.add_edge(BoundaryEdge::Polyline(PolylineEdge::new(
        vec![
            Vector2::new(0.0, 0.0),
            Vector2::new(60.0, 0.0),
            Vector2::new(60.0, 60.0),
            Vector2::new(0.0, 60.0),
        ],
        true,
    )));
    hatch.add_path(path);
    EntityType::Hatch(Box::new(hatch))
}

fn convert(tag: &str, entities: Vec<EntityType>) -> Run {
    let mut doc = CadDocument::new();
    doc.add_layout(SHEET).unwrap();
    let Some(ObjectType::Layout(l)) = doc
        .objects
        .values_mut()
        .find(|o| matches!(o, ObjectType::Layout(l) if l.name == SHEET))
    else {
        panic!("the layout object");
    };
    l.paper_size = "ISO_A3_(420.00_x_297.00_MM)".into();
    l.paper_width = 420.0;
    l.paper_height = 297.0;
    l.plot_paper_units = 1;
    l.plot_type = 5;
    l.plot_scale_numerator = 1.0;
    l.plot_scale_denominator = 1.0;
    for e in entities {
        doc.add_entity_to_layout(e, SHEET).unwrap();
    }
    let bytes = DwgWriter::write_to_vec(&doc).unwrap();
    let dir = scratch(tag);
    let dest = dir.join("sheet.pvec");
    let out = PvecConversion::new(CadSource::Bytes(&bytes), &dest)
        .unit(SourceUnit::Millimeters)
        .view_profile(ViewProfile::print_profile(SHEET))
        .components(StreamSelection::ALL)
        .fills(true)
        .convert_with::<AcadrustProvider>()
        .unwrap();
    let (streams, skipped) = open_published(&dest).unwrap().streams().unwrap();
    assert!(skipped.is_empty(), "{skipped:?}");
    let hatch = HatchStream::decode(
        &streams
            .iter()
            .find(|s| s.capability == HatchStream::CAPABILITY)
            .expect("a hatch stream")
            .payload,
    )
    .unwrap();
    let paint = streams
        .iter()
        .find(|s| s.capability == FillPaintStream::CAPABILITY)
        .map(|s| FillPaintStream::decode(&s.payload).expect("a stream 25 that decodes"));
    let _ = fs::remove_dir_all(dir);
    Run { out, hatch, paint }
}

fn tiling_of(run: &Run, record: u32) -> Tiling {
    let paint = run.paint.as_ref().expect("stream 25");
    let assignment = paint
        .assignments
        .iter()
        .find(|a| a.hatch == record)
        .expect("an assignment for the hatch record");
    let FillSource::Tiling(n) = assignment.paint else {
        panic!("a tiling, got {:?}", assignment.paint);
    };
    paint.tilings[n as usize].clone()
}

fn families(run: &Run) -> Vec<Family> {
    let (_, lines) = run.out.hatch_patterns.iter().next().expect("one pattern");
    lines
        .iter()
        .map(|l| (l.origin, l.direction, l.step, l.dashes.clone()))
        .collect()
}

fn to_source(t: &[f64; 6], p: [f64; 2]) -> [f64; 2] {
    [
        t[0] * p[0] + t[1] * p[1] + t[4],
        t[2] * p[0] + t[3] * p[1] + t[5],
    ]
}

fn segments(t: &Tiling) -> Vec<[[f64; 2]; 2]> {
    t.primitives
        .iter()
        .filter_map(|p| match p {
            TilingPrimitive::Polyline { points, .. } => Some([
                to_source(&t.transform, points[0]),
                to_source(&t.transform, *points.last().unwrap()),
            ]),
            TilingPrimitive::Polygon { .. } => None,
        })
        .collect()
}

fn near(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-6 * (1.0 + a.abs().max(b.abs()))
}

fn on_family(seg: &[[f64; 2]; 2], family: &Family) -> bool {
    let (origin, d, step, _) = (&family.0, family.1, family.2, &family.3);
    let n = [-d[1], d[0]];
    let across = step[0] * n[0] + step[1] * n[1];
    let parallel = near(
        (seg[1][0] - seg[0][0]) * n[0] + (seg[1][1] - seg[0][1]) * n[1],
        0.0,
    );
    let offset = ((seg[0][0] - origin[0]) * n[0] + (seg[0][1] - origin[1]) * n[1]) / across;
    parallel && near(offset, offset.round())
}

fn length(seg: &[[f64; 2]; 2]) -> f64 {
    ((seg[1][0] - seg[0][0]).powi(2) + (seg[1][1] - seg[0][1]).powi(2)).sqrt()
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1989_a_pattern_hatch_is_assigned_a_tiling_in_the_fill_paint_stream() {
    let run = convert(
        "assigned",
        vec![pattern_hatch(
            0.0,
            vec![
                line(0.0, [0.0, 10.0], &[]),
                line(90.0, [0.0, 20.0], &[4.0, -2.0]),
            ],
        )],
    );
    let paint = run.paint.as_ref().expect("a fill paint stream (25)");
    assert_eq!(paint.tilings.len(), 1);
    assert_eq!(paint.assignments.len(), 1);
    assert_eq!(paint.assignments[0].hatch, 0);
    assert_eq!(paint.assignments[0].rule, FillRule::EvenOdd);
    assert_eq!(paint.assignments[0].paint, FillSource::Tiling(0));
    assert!(!paint.tilings[0].coloured);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1989_the_hatch_record_keeps_its_name_angle_and_scale_for_a_reader_without_stream_25() {
    let run = convert(
        "record",
        vec![pattern_hatch(0.0, vec![line(45.0, [0.0, 10.0], &[])])],
    );
    assert!(run.paint.is_some(), "the tiling is written");
    assert_eq!(run.hatch.records.len(), 1);
    assert!(matches!(
        &run.hatch.records[0].fill,
        Fill::Pattern { name, .. } if name == "CUSTOM"
    ));
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1989_every_tile_line_lies_on_a_family_the_plot_draws_and_each_family_is_in_the_tile() {
    let run = convert(
        "families",
        vec![pattern_hatch(
            0.0,
            vec![
                line(0.0, [0.0, 10.0], &[]),
                line(90.0, [0.0, 20.0], &[4.0, -2.0]),
            ],
        )],
    );
    let placed = families(&run);
    assert_eq!(placed.len(), 2);
    let tile = tiling_of(&run, 0);
    let segs = segments(&tile);
    assert!(!segs.is_empty());
    for s in &segs {
        assert!(
            placed.iter().any(|f| on_family(s, f)),
            "{s:?} is on no family line"
        );
    }
    for f in &placed {
        assert!(
            segs.iter().any(|s| on_family(s, f)),
            "the tile holds no line of the family {f:?}"
        );
    }
    let dash = placed[1].3[0];
    assert!(
        segs.iter()
            .any(|s| on_family(s, &placed[1]) && near(length(s), dash)),
        "a dash of the second family is {dash} long"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1989_the_tile_steps_are_a_period_of_every_family() {
    let run = convert(
        "period",
        vec![pattern_hatch(
            0.0,
            vec![
                line(0.0, [0.0, 10.0], &[]),
                line(90.0, [0.0, 20.0], &[4.0, -2.0]),
            ],
        )],
    );
    let tile = tiling_of(&run, 0);
    let t = tile.transform;
    for step in [[tile.x_step, 0.0], [0.0, tile.y_step]] {
        let v = [
            t[0] * step[0] + t[1] * step[1],
            t[2] * step[0] + t[3] * step[1],
        ];
        for (_, d, s, dashes) in families(&run) {
            let n = [-d[1], d[0]];
            let across = s[0] * n[0] + s[1] * n[1];
            let k = (v[0] * n[0] + v[1] * n[1]) / across;
            assert!(near(k, k.round()), "{v:?} is not a whole step across {d:?}");
            let period: f64 = dashes.iter().map(|x| x.abs()).sum();
            if period > 0.0 {
                let along = (v[0] * d[0] + v[1] * d[1]) - k.round() * (s[0] * d[0] + s[1] * d[1]);
                let m = along / period;
                assert!(
                    near(m, m.round()),
                    "{v:?} does not repeat the dashes of {d:?}"
                );
            }
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1989_a_dot_pattern_has_a_dot_in_the_tile_for_each_zero_length_dash() {
    let run = convert(
        "dots",
        vec![pattern_hatch(
            0.0,
            vec![line(0.0, [0.0, 10.0], &[0.0, -10.0])],
        )],
    );
    let placed = families(&run);
    let tile = tiling_of(&run, 0);
    let segs = segments(&tile);
    assert!(!segs.is_empty(), "the dots are in the tile");
    for s in &segs {
        assert!(on_family(s, &placed[0]));
        assert!(length(s) < placed[0].2[1].abs() / 10.0, "{s:?} is a dot");
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1989_hatches_of_one_pattern_share_a_tiling_and_another_pattern_gets_its_own() {
    let a = vec![line(0.0, [0.0, 10.0], &[])];
    let b = vec![line(90.0, [0.0, 5.0], &[])];
    let run = convert(
        "shared",
        vec![
            pattern_hatch(0.0, a.clone()),
            pattern_hatch(100.0, a),
            pattern_hatch(200.0, b),
        ],
    );
    let paint = run.paint.as_ref().expect("stream 25");
    assert_eq!(paint.assignments.len(), 3);
    assert_eq!(paint.tilings.len(), 2);
    let used: BTreeMap<u32, FillSource> = paint
        .assignments
        .iter()
        .map(|x| (x.hatch, x.paint))
        .collect();
    assert_eq!(used[&0], used[&1]);
    assert_ne!(used[&0], used[&2]);
    let hatches: Vec<u32> = paint.assignments.iter().map(|x| x.hatch).collect();
    assert!(hatches.windows(2).all(|w| w[0] < w[1]));
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1989_a_solid_hatch_gets_no_tiling() {
    let run = convert("solid", vec![solid_hatch()]);
    assert_eq!(run.hatch.records.len(), 1);
    assert!(run.paint.is_none(), "a solid hatch has nothing to tile");
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1989_a_family_of_only_gaps_does_not_hang_the_conversion() {
    let (done, finished) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let run = convert(
            "gaps",
            vec![pattern_hatch(
                0.0,
                vec![line(0.0, [0.0, 10.0], &[-2.0, -3.0])],
            )],
        );
        let _ = done.send(run.paint.is_none());
    });
    let tiled_nothing = finished
        .recv_timeout(std::time::Duration::from_secs(60))
        .expect("the conversion finished within 60 s");
    assert!(
        tiled_nothing,
        "a family with no dash to draw has no lines to tile"
    );
}

fn dropped(run: &Run, key: &str) -> u64 {
    run.out
        .report
        .components
        .as_ref()
        .and_then(|c| c.dropped.get(key).copied())
        .unwrap_or(0)
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1989_tilings_over_the_stream_limit_are_counted_under_their_own_reason() {
    let hatches = (0..1026)
        .map(|i| {
            pattern_hatch(
                f64::from(i % 6) * 70.0,
                vec![line(0.0, [0.0, 5.0 + f64::from(i) * 0.01], &[])],
            )
        })
        .collect();
    let run = convert("limit", hatches);
    let paint = run.paint.as_ref().expect("stream 25");
    assert_eq!(paint.tilings.len(), 1024);
    assert_eq!(paint.assignments.len(), 1024);
    assert_eq!(dropped(&run, "fill_paint.too-many-tilings"), 2);
    assert_eq!(dropped(&run, "fill_paint.pattern-not-periodic"), 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1989_origins_a_whole_number_of_cells_apart_share_a_tiling_despite_rounding_noise() {
    let mut a = HatchPattern::new("CUSTOM");
    a.add_line(line(0.0, [0.0, 10.0], &[]));
    let mut b = HatchPattern::new("CUSTOM");
    let mut shifted = line(0.0, [0.0, 10.0], &[]);
    shifted.base_point = Vector2::new(0.0, 30.000001);
    b.add_line(shifted);
    let with = |pattern: HatchPattern, x0: f64| {
        let mut hatch = Hatch::with_pattern(pattern);
        let mut path = BoundaryPath::external();
        path.add_edge(BoundaryEdge::Polyline(PolylineEdge::new(
            vec![
                Vector2::new(x0, 0.0),
                Vector2::new(x0 + 60.0, 0.0),
                Vector2::new(x0 + 60.0, 60.0),
                Vector2::new(x0, 60.0),
            ],
            true,
        )));
        hatch.add_path(path);
        EntityType::Hatch(Box::new(hatch))
    };
    let run = convert("origins", vec![with(a, 0.0), with(b, 100.0)]);
    let paint = run.paint.as_ref().expect("stream 25");
    assert_eq!(paint.assignments.len(), 2);
    assert_eq!(paint.tilings.len(), 1);
}
