//! Issue #1749: a custom object plots from the graphics the drawing saved with it, as AutoCAD does
//! without the object enabler. An ACAD_PROXY_ENTITY and any other class libviprs has no native
//! mapping for (an AEC wall, say) carry a metafile of primitives: circles, arcs, polylines, polygons
//! and text, a transform stack and the traits that colour them. The plot decodes it checked, applies
//! the stack and the traits, and draws the primitives; what it cannot draw it says in a note
//! (`proxy-graphics-box-only`, `proxy-graphics-missing`, `proxy-graphics-record-skipped`).
//!
//! Every drawing is written in memory with acadrust, and every metafile is made from its typed
//! records. Needs `--features pvec-convert`.

#![cfg(feature = "pvec-convert")]

use std::fs;
use std::path::PathBuf;

use acadrust::entities::{
    CheckedProxyGraphicRecord as R, CheckedProxyGraphics, EntityCommon, ExtendedEntity,
    ExtendedEntityData, Line, ProxyEntityData, ProxyGraphicCommand as C, RegisteredClassEntityData,
};
use acadrust::objects::{ObjectType, ProxyPayload};
use acadrust::plot_style::PlotStyleTable;
use acadrust::tables::Layer;
use acadrust::types::{Color, LineWeight, Vector3};
use acadrust::{CadDocument, DwgWriter, EntityType};
use libviprs::cad::CadSource;
use libviprs::pvec::SourceUnit;
use libviprs::pvec::ViewProfile;
use libviprs::pvec::components::StreamSelection;
use libviprs::pvec::dwg_acadrust::AcadrustProvider;
use libviprs::pvec::publish::open_published;
use libviprs::pvec_convert::{PdfPlot, PvecConversion, PvecConversionOutput};
use lopdf::Document;
use lopdf::content::Operation;
use pvec_facade::Curve;
use pvec_facade::components::TextStream;

const SHEET: &str = "Sheet A";

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("libviprs-1749-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

/// A drawing with one A3 paper layout (millimetres, 1 : 1) and a rule on it.
fn drawing() -> CadDocument {
    let mut doc = CadDocument::new();
    let layout = doc.add_layout(SHEET).expect("layout");
    let Some(ObjectType::Layout(l)) = doc.objects.get_mut(&layout) else {
        panic!("the layout object");
    };
    l.paper_size = "ISO_A3_(420.00_x_297.00_MM)".into();
    l.paper_width = 420.0;
    l.paper_height = 297.0;
    l.plot_paper_units = 1;
    l.plot_type = 5;
    l.plot_scale_numerator = 1.0;
    l.plot_scale_denominator = 1.0;
    l.plot_rotation = 0;
    l.plot_margin_left = 0.0;
    l.plot_margin_bottom = 0.0;
    l.plot_origin_x = 0.0;
    l.plot_origin_y = 0.0;
    l.plot_flags.print_lineweights = true;
    let mut rule = Line::from_coords(10.0, 10.0, 0.0, 60.0, 10.0, 0.0);
    rule.common.color = Color::Index(7);
    rule.common.line_weight = LineWeight::Value(25);
    doc.add_entity_to_layout(EntityType::Line(rule), SHEET)
        .expect("a line");
    doc
}

fn convert(bytes: &[u8], tag: &str) -> (PvecConversionOutput, Vec<Vec<[f64; 2]>>, Vec<String>) {
    let dir = scratch(tag);
    let dest = dir.join("sheet.pvec");
    let out = PvecConversion::new(CadSource::Bytes(bytes), &dest)
        .view_profile(ViewProfile::print_profile(SHEET))
        .components(StreamSelection {
            line_style: true,
            ..StreamSelection::NONE
        })
        .texts(true)
        .fills(true)
        .convert()
        .unwrap_or_else(|e| panic!("the sheet converts: {e:?}"));
    let reader = open_published(&dest).unwrap();
    let (streams, _) = reader.streams().unwrap();
    let curves = reader
        .entities()
        .unwrap()
        .into_iter()
        .map(|(_, c)| ends(&c))
        .collect();
    let texts = streams
        .iter()
        .find(|s| s.capability == TextStream::CAPABILITY)
        .map(|s| TextStream::decode(&s.payload).unwrap().records)
        .unwrap_or_default()
        .into_iter()
        .map(|r| r.text)
        .collect();
    let _ = fs::remove_dir_all(dir);
    (out, curves, texts)
}

/// The vertices of a polyline and the two ends of a straight line.
fn ends(c: &Curve) -> Vec<[f64; 2]> {
    use pvec_geometry::Curve2d;
    match c {
        Curve::Polyline(p) => p.vertices().iter().map(|v| [v.x, v.y]).collect(),
        Curve::Trimmed(t) => {
            let d = t.domain();
            [d.lo(), d.hi()]
                .iter()
                .filter_map(|u| t.eval(*u).ok())
                .map(|p| [p.x, p.y])
                .collect()
        }
        other => panic!("a straight line, not {other:?}"),
    }
}

fn plot(bytes: &[u8], tag: &str) -> Vec<String> {
    let dir = scratch(tag);
    let out = PdfPlot::new(CadSource::Bytes(bytes), &dir.join("out.pdf"))
        .unit(SourceUnit::Millimeters)
        .view_profile(ViewProfile::print_profile(SHEET))
        .layouts([SHEET])
        .texts(true)
        .fills(true)
        .convert_with::<AcadrustProvider>()
        .unwrap_or_else(|e| panic!("the sheet plots: {e:?}"));
    let _ = fs::remove_dir_all(dir);
    out.notes
}

fn sheet_notes(out: &PvecConversionOutput) -> Vec<String> {
    out.report
        .sheet
        .as_ref()
        .expect("a sheet section")
        .notes
        .clone()
}

fn near(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-6
}

/// Whether some curve passes through `p`.
fn through(curves: &[Vec<[f64; 2]>], p: [f64; 2]) -> bool {
    curves
        .iter()
        .flatten()
        .any(|v| near(v[0], p[0]) && near(v[1], p[1]))
}

const PT_PER_MM: f64 = 72.0 / 25.4;

fn v(x: f64, y: f64) -> Vector3 {
    Vector3::new(x, y, 0.0)
}

fn z() -> Vector3 {
    Vector3::new(0.0, 0.0, 1.0)
}

/// The metafile of `commands`, as the drawing stores it.
fn metafile(commands: Vec<C>) -> Vec<u8> {
    CheckedProxyGraphics {
        records: commands.into_iter().map(R::Command).collect(),
    }
    .encode_checked()
    .expect("a metafile")
}

/// A metafile with records the decoder keeps as they are: (type, payload).
fn raw(records: &[(u32, Vec<u8>)]) -> Vec<u8> {
    CheckedProxyGraphics {
        records: records
            .iter()
            .map(|(t, d)| R::Unknown {
                record_type: *t,
                data: d.clone(),
            })
            .collect(),
    }
    .encode_checked()
    .expect("a metafile")
}

/// An ACAD_PROXY_ENTITY with this metafile in its graphics payload, where the DWG keeps it.
fn proxy(graphics: Option<Vec<u8>>) -> EntityType {
    let common = EntityCommon::new();
    let payload = graphics.map_or_else(ProxyPayload::default, |g| ProxyPayload::from_bytes(&g));
    EntityType::Extended(Box::new(ExtendedEntity {
        common,
        data: ExtendedEntityData::Proxy(ProxyEntityData {
            proxy_id: 498,
            class_id: 500,
            dxf_subclass: "AcDbProxyEntity".into(),
            version: 1,
            dwg_version: 0,
            maintenance_version: 0,
            from_dxf: false,
            graphics: payload,
            payload: ProxyPayload::default(),
            text_payload: ProxyPayload::default(),
            object_ids: Vec::new(),
            dxf_data: Vec::new(),
        }),
    }))
}

/// A custom class libviprs has no mapping for (the wrapper an AEC object is), with this metafile.
fn wrapper(graphics: Option<Vec<u8>>) -> EntityType {
    let mut common = EntityCommon::new();
    common.graphic_data = graphics;
    EntityType::Extended(Box::new(ExtendedEntity {
        common,
        data: ExtendedEntityData::RegisteredClass(RegisteredClassEntityData {
            dxf_name: "AEC_WALL".into(),
            cpp_class_name: "AecWall".into(),
            properties: Vec::new(),
            payload: ProxyPayload::default(),
            object_ids: Vec::new(),
        }),
    }))
}

fn sheet_with(doc: Option<CadDocument>, entities: Vec<EntityType>) -> Vec<u8> {
    let mut doc = doc.unwrap_or_else(drawing);
    for e in entities {
        doc.add_entity_to_layout(e, SHEET).expect("an entity");
    }
    DwgWriter::write_to_vec(&doc).expect("write")
}

fn proxy_notes(notes: &[String]) -> Vec<&str> {
    notes
        .iter()
        .filter(|n| n.starts_with("proxy-graphics"))
        .map(String::as_str)
        .collect()
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1749_proxy_circle_arc_polyline_drawn() {
    let bytes = sheet_with(
        None,
        vec![proxy(Some(metafile(vec![
            C::Circle {
                center: v(100.0, 100.0),
                radius: 10.0,
                normal: z(),
            },
            C::CircularArc {
                center: v(200.0, 100.0),
                radius: 20.0,
                normal: z(),
                start_direction: Vector3::new(1.0, 0.0, 0.0),
                sweep_angle: std::f64::consts::FRAC_PI_2,
                arc_type: 0,
            },
            C::Polyline(vec![v(10.0, 10.0), v(30.0, 10.0), v(30.0, 30.0)]),
        ])))],
    );
    let (out, _, _) = convert(&bytes, "shapes");
    let points = pdf_points(&plot_pdf(&bytes, "shapes-pdf"));
    // The circle through its east and west points, the arc from east to north, the polyline's corners.
    for p in [
        [110.0, 100.0],
        [90.0, 100.0],
        [220.0, 100.0],
        [200.0, 120.0],
        [10.0, 10.0],
        [30.0, 10.0],
        [30.0, 30.0],
    ] {
        assert!(has(&points, p), "no path through {p:?}: {points:?}");
    }
    let counted = out.report.components.as_ref().and_then(|c| {
        c.annotations
            .get("ACAD_PROXY_ENTITY.proxy-graphics")
            .copied()
    });
    assert_eq!(counted, Some(1), "one entity drawn from its graphics");
    assert!(
        proxy_notes(&sheet_notes(&out)).is_empty(),
        "{:?}",
        sheet_notes(&out)
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1749_the_wrapper_of_an_aec_object_draws_the_same_way() {
    let bytes = sheet_with(
        None,
        vec![wrapper(Some(metafile(vec![C::Polyline(vec![
            v(5.0, 5.0),
            v(25.0, 5.0),
        ])])))],
    );
    let (_, curves, _) = convert(&bytes, "wrapper");
    assert!(through(&curves, [25.0, 5.0]), "{curves:?}");
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1749_proxy_transform_stack_applied() {
    // Row-major, the translation in the last column.
    let translate = |x: f64, y: f64| {
        let mut m = [0.0; 16];
        m[0] = 1.0;
        m[5] = 1.0;
        m[10] = 1.0;
        m[15] = 1.0;
        m[3] = x;
        m[7] = y;
        C::PushTransform(m)
    };
    let scale = |s: f64| {
        let mut m = [0.0; 16];
        m[0] = s;
        m[5] = s;
        m[10] = s;
        m[15] = 1.0;
        C::PushTransform(m)
    };
    let bytes = sheet_with(
        None,
        vec![proxy(Some(metafile(vec![
            translate(100.0, 50.0),
            C::Polyline(vec![v(0.0, 0.0), v(10.0, 0.0)]),
            scale(2.0),
            C::Polyline(vec![v(0.0, 5.0), v(10.0, 5.0)]),
            C::Circle {
                center: v(0.0, 0.0),
                radius: 3.0,
                normal: z(),
            },
            C::PopTransform,
            C::Polyline(vec![v(0.0, 20.0), v(10.0, 20.0)]),
            C::PopTransform,
            C::Polyline(vec![v(0.0, 40.0), v(10.0, 40.0)]),
        ])))],
    );
    let points = pdf_points(&plot_pdf(&bytes, "stack"));
    // Inside the translation; inside the scale too (the matrix nearest the primitive applies first);
    // the circle's radius scaled with it; back to the translation alone; back to nothing.
    for p in [
        [100.0, 50.0],
        [110.0, 50.0],
        [100.0, 60.0],
        [120.0, 60.0],
        [106.0, 50.0],
        [100.0, 70.0],
        [10.0, 40.0],
    ] {
        assert!(has(&points, p), "no path through {p:?}: {points:?}");
    }
    // A pop with nothing pushed is ignored, not a panic.
    let bytes = sheet_with(
        None,
        vec![proxy(Some(metafile(vec![
            C::PopTransform,
            C::Polyline(vec![v(1.0, 1.0), v(2.0, 2.0)]),
        ])))],
    );
    let (_, curves, _) = convert(&bytes, "stack-underflow");
    assert!(through(&curves, [2.0, 2.0]), "{curves:?}");
}

/// Every point the page's paths pass through, in millimetres: the ends of each line and curve.
fn pdf_points(pdf: &PathBuf) -> Vec<[f64; 2]> {
    let doc = Document::load(pdf).unwrap();
    let id = doc.get_pages()[&1];
    let ops: Vec<Operation> = doc.get_and_decode_page_content(id).unwrap().operations;
    let real = |o: &lopdf::Object| {
        o.as_float()
            .map(f64::from)
            .unwrap_or_else(|_| o.as_i64().unwrap() as f64)
    };
    ops.iter()
        .filter_map(|o| {
            let n = match o.operator.as_str() {
                "m" | "l" => 0,
                "c" => 4,
                _ => return None,
            };
            Some([
                real(&o.operands[n]) / PT_PER_MM,
                real(&o.operands[n + 1]) / PT_PER_MM,
            ])
        })
        .collect()
}

fn has(points: &[[f64; 2]], p: [f64; 2]) -> bool {
    points
        .iter()
        .any(|q| (q[0] - p[0]).abs() < 0.01 && (q[1] - p[1]).abs() < 0.01)
}

/// Each stroked path's colour and width in points, in drawing order.
fn strokes(pdf: &PathBuf) -> Vec<([u8; 3], f64)> {
    let doc = Document::load(pdf).unwrap();
    let id = doc.get_pages()[&1];
    let ops: Vec<Operation> = doc.get_and_decode_page_content(id).unwrap().operations;
    let real = |o: &lopdf::Object| {
        o.as_float()
            .map(f64::from)
            .unwrap_or_else(|_| o.as_i64().unwrap() as f64)
    };
    let (mut rgb, mut w) = ([0u8; 3], 0.0);
    let mut out = Vec::new();
    for o in &ops {
        match o.operator.as_str() {
            "RG" => {
                let c: Vec<f64> = o.operands.iter().map(real).collect();
                rgb = [c[0], c[1], c[2]].map(|c| (c * 255.0).round() as u8);
            }
            "w" => w = real(&o.operands[0]),
            "S" => out.push((rgb, w)),
            _ => {}
        }
    }
    out
}

fn plot_pdf(bytes: &[u8], tag: &str) -> PathBuf {
    let dir = scratch(tag);
    let dest = dir.join("out.pdf");
    PdfPlot::new(CadSource::Bytes(bytes), &dest)
        .unit(SourceUnit::Millimeters)
        .view_profile(ViewProfile::print_profile(SHEET))
        .layouts([SHEET])
        .texts(true)
        .fills(true)
        .plot_style_table(PlotStyleTable::identity("own.ctb"))
        .convert_with::<AcadrustProvider>()
        .unwrap_or_else(|e| panic!("the sheet plots: {e:?}"));
    dest
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1749_proxy_traits_colour_layer_lineweight() {
    // Layer 0 is index 0; the layer "HIDE" is frozen and is index 1.
    let mut doc = drawing();
    let mut frozen = Layer::new("HIDE");
    frozen.freeze();
    frozen.handle = doc.allocate_handle();
    doc.layers.add(frozen).unwrap();
    let bytes = sheet_with(
        Some(doc),
        vec![proxy(Some(metafile(vec![
            C::ColorIndex(1),
            C::LineWeight(50),
            C::Polyline(vec![v(10.0, 20.0), v(60.0, 20.0)]),
            C::ColorIndex(3),
            C::LineWeight(25),
            C::Polyline(vec![v(10.0, 30.0), v(60.0, 30.0)]),
            // 0xC2 is a true colour, the low three bytes red, green and blue.
            C::EncodedColor(0xC212_3456),
            C::Polyline(vec![v(10.0, 40.0), v(60.0, 40.0)]),
            // On the frozen layer: not drawn.
            C::LayerIndex(1),
            C::Polyline(vec![v(10.0, 50.0), v(60.0, 50.0)]),
            C::LayerIndex(0),
            C::Polyline(vec![v(10.0, 60.0), v(60.0, 60.0)]),
        ])))],
    );
    let pdf = plot_pdf(&bytes, "traits");
    let s = strokes(&pdf);
    // The rule, then the proxy's strokes: red at 0.5 mm, green at 0.25 mm, the true colour, and the
    // last one on layer 0 (the frozen layer's stroke is not there).
    assert_eq!(s.len(), 5, "{s:?}");
    assert_eq!(s[1].0, [255, 0, 0]);
    assert!((s[1].1 - 0.5 * PT_PER_MM).abs() < 0.01, "{:?}", s[1]);
    assert_eq!(s[2].0, [0, 255, 0]);
    assert!((s[2].1 - 0.25 * PT_PER_MM).abs() < 0.01, "{:?}", s[2]);
    assert_eq!(s[3].0, [0x12, 0x34, 0x56]);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1749_proxy_fill_polygon() {
    let square = |x: f64| {
        vec![
            v(x, 100.0),
            v(x + 20.0, 100.0),
            v(x + 20.0, 120.0),
            v(x, 120.0),
        ]
    };
    let bytes = sheet_with(
        None,
        vec![proxy(Some(metafile(vec![
            // Fill on: a solid region in the colour; fill off: the outline alone.
            C::ColorIndex(1),
            C::Fill(true),
            C::Polygon(square(10.0)),
            C::Fill(false),
            C::Polygon(square(50.0)),
        ])))],
    );
    let (out, curves, _) = convert(&bytes, "fill");
    assert!(through(&curves, [70.0, 120.0]), "{curves:?}");
    let hatches = out
        .report
        .components
        .as_ref()
        .map(|c| c.annotations.clone())
        .unwrap_or_default();
    assert!(
        hatches.contains_key("ACAD_PROXY_ENTITY.proxy-graphics"),
        "{hatches:?}"
    );
    // The filled square paints once in red in the plot, the other square only strokes.
    let pdf = plot_pdf(&bytes, "fill-pdf");
    let doc = Document::load(&pdf).unwrap();
    let id = doc.get_pages()[&1];
    let ops = doc.get_and_decode_page_content(id).unwrap().operations;
    let fills = ops
        .iter()
        .filter(|o| o.operator == "f" || o.operator == "f*")
        .count();
    assert_eq!(fills, 1, "one solid fill");
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1749_proxy_text() {
    use acadrust::entities::ProxyStyledUnicodeText;
    let styled = ProxyStyledUnicodeText {
        position: v(40.0, 80.0),
        normal: z(),
        direction: Vector3::new(1.0, 0.0, 0.0),
        text: "AHU-1".into(),
        declared_length: -1,
        processing_mode: 0,
        height: 4.0,
        width_factor: 1.0,
        oblique_angle: 0.0,
        tracking: 1.0,
        text_flags: [false; 5],
        bold: false,
        italic: false,
        charset: 0,
        pitch_family: 0,
        family: "Arial".into(),
        font_file: String::new(),
        big_font_file: String::new(),
    };
    let bytes = sheet_with(
        None,
        vec![proxy(Some(metafile(vec![
            C::StyledUnicodeText(Box::new(styled)),
            C::Polyline(vec![v(10.0, 10.0), v(20.0, 10.0)]),
        ])))],
    );
    let (_, curves, texts) = convert(&bytes, "text");
    assert_eq!(texts, ["AHU-1"]);
    assert!(through(&curves, [20.0, 10.0]), "{curves:?}");
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1749_box_only_noted() {
    // Only the extents were saved: nothing to draw, and the plot says which class it is.
    let bytes = sheet_with(
        None,
        vec![proxy(Some(metafile(vec![C::Extents([
            v(0.0, 0.0),
            v(50.0, 50.0),
        ])])))],
    );
    let (out, curves, _) = convert(&bytes, "box");
    assert_eq!(curves.len(), 1, "only the rule: {curves:?}");
    let notes = sheet_notes(&out);
    assert_eq!(
        proxy_notes(&notes),
        ["proxy-graphics-box-only ACAD_PROXY_ENTITY"],
        "{notes:?}"
    );
    assert_eq!(proxy_notes(&plot(&bytes, "box-pdf")), proxy_notes(&notes));
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1749_missing_graphics_noted() {
    // No graphic data at all, and graphic data that is not a metafile.
    for (graphics, tag) in [
        (None, "none"),
        (Some(vec![1, 2, 3, 4, 5, 6, 7, 8, 9]), "garbage"),
    ] {
        let bytes = sheet_with(None, vec![wrapper(graphics)]);
        let (out, curves, _) = convert(&bytes, tag);
        assert_eq!(curves.len(), 1, "{tag}: only the rule");
        assert_eq!(
            proxy_notes(&sheet_notes(&out)),
            ["proxy-graphics-missing AEC_WALL"],
            "{tag}"
        );
    }
    // Graphics over 1 MiB are refused the same way, before they are decoded.
    let big = raw(&[(77, vec![0u8; (1 << 20) + 16])]);
    let (out, _, _) = convert(&sheet_with(None, vec![proxy(Some(big))]), "big");
    assert_eq!(
        proxy_notes(&sheet_notes(&out)),
        ["proxy-graphics-missing ACAD_PROXY_ENTITY"]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1749_unknown_record_noted() {
    // Record 99 is not one libviprs knows: the rest of the graphics still draw, and the type is named once.
    let mut records = CheckedProxyGraphics {
        records: vec![
            R::Command(C::Polyline(vec![v(10.0, 10.0), v(20.0, 10.0)])),
            R::Unknown {
                record_type: 99,
                data: vec![0; 8],
            },
            R::Unknown {
                record_type: 99,
                data: vec![0; 4],
            },
            R::Command(C::Polyline(vec![v(30.0, 10.0), v(40.0, 10.0)])),
        ],
    };
    let bytes = sheet_with(None, vec![proxy(Some(records.encode_checked().unwrap()))]);
    records.records.clear();
    let (out, curves, _) = convert(&bytes, "unknown");
    assert!(
        through(&curves, [20.0, 10.0]) && through(&curves, [40.0, 10.0]),
        "{curves:?}"
    );
    assert_eq!(
        proxy_notes(&sheet_notes(&out)),
        ["proxy-graphics-record-skipped 99"]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1749_proxy_counts_against_entity_limit() {
    // The limit is on records an entity (65,536): one more is refused, and the plot says so.
    // (Records of eight bytes, so the byte cap does not meet the record cap first.)
    let at_limit = metafile(vec![C::PopTransform; 65_536]);
    let (out, _, _) = convert(&sheet_with(None, vec![proxy(Some(at_limit))]), "limit");
    assert!(proxy_notes(&sheet_notes(&out)).is_empty());
    // acadrust's encoder refuses more than the cap now, so the header's record count is raised by one.
    let mut over = metafile(vec![C::PopTransform; 65_536]);
    over[4..8].copy_from_slice(&65_537u32.to_le_bytes());
    let (out, curves, _) = convert(&sheet_with(None, vec![proxy(Some(over))]), "over");
    assert_eq!(curves.len(), 1, "an entity over the cap draws nothing");
    assert_eq!(
        proxy_notes(&sheet_notes(&out)),
        ["proxy-graphics-missing ACAD_PROXY_ENTITY"]
    );
    // The primitives count against the whole conversion's entity limit too.
    let many: Vec<EntityType> = (0..4)
        .map(|_| {
            proxy(Some(metafile(vec![
                C::Polyline(vec![
                    v(1.0, 1.0),
                    v(2.0, 2.0)
                ]);
                64
            ])))
        })
        .collect();
    let mut limits = libviprs::pvec::SourceLimits::default();
    limits.max_entities = 100;
    let bytes = sheet_with(None, many);
    let dir = scratch("entity-limit");
    let res = PvecConversion::new(CadSource::Bytes(&bytes), &dir.join("x.pvec"))
        .view_profile(ViewProfile::print_profile(SHEET))
        .limits(limits)
        .convert();
    assert!(
        res.is_err(),
        "4 x 64 primitives and a rule are over 100 entities"
    );
}

// The records acadrust#81 decodes as typed commands (issue #1749, pin move): before it, each of them
// came back as an unknown record and was counted as skipped.

fn v3(x: f64, y: f64) -> Vector3 {
    Vector3::new(x, y, 0.0)
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1749_pin_mesh_draws_its_rows_and_columns() {
    let bytes = sheet_with(
        None,
        vec![proxy(Some(metafile(vec![C::Mesh {
            rows: 2,
            columns: 3,
            vertices: vec![
                v3(10.0, 10.0),
                v3(20.0, 10.0),
                v3(30.0, 10.0),
                v3(10.0, 20.0),
                v3(20.0, 20.0),
                v3(30.0, 20.0),
            ],
            traits: Vec::new(),
        }])))],
    );
    let (out, curves, _) = convert(&bytes, "pin-mesh");
    // The sheet's rule, two row lines and three column lines.
    assert_eq!(curves.len(), 6, "{curves:?}");
    assert!(
        through(&curves, [30.0, 20.0]) && through(&curves, [10.0, 20.0]),
        "{curves:?}"
    );
    assert_eq!(proxy_notes(&sheet_notes(&out)), Vec::<&str>::new());
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1749_pin_shell_draws_the_outline_of_each_face() {
    let bytes = sheet_with(
        None,
        vec![proxy(Some(metafile(vec![C::Shell {
            vertices: vec![
                v3(10.0, 10.0),
                v3(30.0, 10.0),
                v3(30.0, 30.0),
                v3(10.0, 30.0),
            ],
            face_list: vec![4, 0, 1, 2, 3],
            traits: Vec::new(),
        }])))],
    );
    let (out, curves, _) = convert(&bytes, "pin-shell");
    assert_eq!(curves.len(), 2, "the rule and one face: {curves:?}");
    assert!(through(&curves, [30.0, 30.0]), "{curves:?}");
    assert_eq!(proxy_notes(&sheet_notes(&out)), Vec::<&str>::new());
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1749_pin_lwpolyline_draws_with_its_bulges() {
    use acadrust::entities::ProxyLwPolyline;
    let bytes = sheet_with(
        None,
        vec![proxy(Some(metafile(vec![C::LwPolyline(Box::new(
            ProxyLwPolyline {
                flags: 0,
                const_width: None,
                elevation: None,
                thickness: None,
                extrusion: None,
                points: vec![[100.0, 100.0], [140.0, 100.0]],
                bulges: vec![1.0, 0.0],
                vertex_ids: Vec::new(),
                widths: Vec::new(),
            },
        ))])))],
    );
    let (out, _, _) = convert(&bytes, "pin-lw-notes");
    assert_eq!(proxy_notes(&sheet_notes(&out)), Vec::<&str>::new());
    // A bulge of one is a half turn: the plot passes through the far side of the arc.
    let pdf = plot_pdf(&bytes, "pin-lw");
    let points = pdf_points(&pdf);
    assert!(has(&points, [140.0, 100.0]), "{points:?}");
    assert!(
        has(&points, [120.0, 80.0]),
        "the apex of the half turn: {points:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1749_pin_xline_ray_and_clips_are_named_not_drawn() {
    let bytes = sheet_with(
        None,
        vec![proxy(Some(metafile(vec![
            C::Polyline(vec![v3(10.0, 10.0), v3(20.0, 10.0)]),
            C::XLine([v3(0.0, 0.0), v3(1.0, 1.0)]),
            C::Ray([v3(0.0, 0.0), v3(1.0, 0.0)]),
            C::PushClip(vec![0; 4]),
            C::Polyline(vec![v3(30.0, 10.0), v3(40.0, 10.0)]),
            C::PopClip,
            C::PlotStyleName(vec![0; 4]),
        ])))],
    );
    let (out, curves, _) = convert(&bytes, "pin-skipped");
    assert!(
        through(&curves, [20.0, 10.0]) && through(&curves, [40.0, 10.0]),
        "{curves:?}"
    );
    assert_eq!(
        proxy_notes(&sheet_notes(&out)),
        [
            "proxy-graphics-record-skipped 12",
            "proxy-graphics-record-skipped 13",
            "proxy-graphics-record-skipped 27",
            "proxy-graphics-record-skipped 28",
        ]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1749_pin_second_form_transform_push_pairs_with_its_pop() {
    let bytes = sheet_with(
        None,
        vec![proxy(Some(metafile(vec![
            C::PushTransform2(vec![0; 4]),
            C::Polyline(vec![v3(10.0, 10.0), v3(20.0, 10.0)]),
            C::PopTransform,
            C::Polyline(vec![v3(30.0, 10.0), v3(40.0, 10.0)]),
        ])))],
    );
    let (out, curves, _) = convert(&bytes, "pin-push2");
    assert!(
        through(&curves, [20.0, 10.0]) && through(&curves, [40.0, 10.0]),
        "{curves:?}"
    );
    assert_eq!(
        proxy_notes(&sheet_notes(&out)),
        ["proxy-graphics-record-skipped 30"]
    );
}
