//! Issue #1748: what a plot cannot draw is said in one wording on both paths. A 3DSOLID, BODY,
//! REGION or SURFACE is `solid-not-drawn <class>` (it used to be a generic "no mapping" on the
//! PVEC path and a different reason in the CAD decoder), and a viewport that asks for a shaded or
//! rendered view, which is plotted as wireframe, is `viewport-shadeplot-not-applied <layout>`.
//!
//! Every drawing is written in memory with acadrust. Needs `--features pvec-convert`.

#![cfg(feature = "pvec-convert")]

use std::fs;
use std::path::PathBuf;

use acadrust::entities::{Body, Line, Region, Solid3D, Viewport, ViewportRenderMode};
use acadrust::objects::ObjectType;
use acadrust::types::{Color, LineWeight, Vector3};
use acadrust::{CadDocument, DwgWriter, EntityType};
use libviprs::cad::CadSource;
use libviprs::pvec::SourceUnit;
use libviprs::pvec::ViewProfile;
use libviprs::pvec::components::StreamSelection;
use libviprs::pvec::dwg_acadrust::AcadrustProvider;
use libviprs::pvec::publish::open_published;
use libviprs::pvec_convert::{PdfPlot, PvecConversion, PvecConversionOutput};
use pvec_facade::Curve;
use pvec_facade::components::TextStream;

const SHEET: &str = "Sheet A";

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("libviprs-1748-{tag}-{}", std::process::id()));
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

fn sheet_with(entities: Vec<EntityType>) -> Vec<u8> {
    let mut doc = drawing();
    for e in entities {
        doc.add_entity_to_layout(e, SHEET).expect("an entity");
    }
    DwgWriter::write_to_vec(&doc).expect("write")
}

fn solid_notes(notes: &[String]) -> Vec<&String> {
    notes
        .iter()
        .filter(|n| n.starts_with("solid-not-drawn"))
        .collect()
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1748_solid_not_drawn_same_on_both_paths() {
    let bytes = sheet_with(vec![
        EntityType::Solid3D(Solid3D::new()),
        EntityType::Solid3D(Solid3D::new()),
        EntityType::Region(Region::new()),
        EntityType::Body(Body::new()),
    ]);
    let (out, curves, _) = convert(&bytes, "solid");
    assert_eq!(curves.len(), 1, "only the rule is drawn");
    let want = [
        "solid-not-drawn 3DSOLID",
        "solid-not-drawn BODY",
        "solid-not-drawn REGION",
    ];
    // Once per class, in the order the sheet meets them, and the same on the PDF plot.
    let on_pvec = sheet_notes(&out);
    assert_eq!(
        solid_notes(&on_pvec),
        [
            "solid-not-drawn 3DSOLID",
            "solid-not-drawn REGION",
            "solid-not-drawn BODY"
        ],
        "{on_pvec:?}"
    );
    let on_pdf = plot(&bytes, "solid-pdf");
    assert_eq!(solid_notes(&on_pdf), solid_notes(&on_pvec), "{on_pdf:?}");
    for w in want {
        assert!(on_pvec.iter().any(|n| n == w), "{w} in {on_pvec:?}");
    }
    // The rows keep saying why they are unmapped; the note is the stable part.
    assert!(
        out.report
            .entities
            .iter()
            .any(|r| r.source_class == "3DSOLID")
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1748_a_drawing_without_solids_has_no_solid_note() {
    let (out, _, _) = convert(&sheet_with(Vec::new()), "no-solid");
    assert!(solid_notes(&sheet_notes(&out)).is_empty());
}

/// A drawing whose paper layout holds one window onto model space with the given modes.
fn viewport_sheet(shade_plot_mode: i16, render_mode: ViewportRenderMode) -> Vec<u8> {
    let mut v = Viewport::new();
    v.id = 2;
    v.center = Vector3::new(210.0, 148.0, 0.0);
    v.width = 200.0;
    v.height = 150.0;
    v.view_center = Vector3::new(0.0, 0.0, 0.0);
    v.view_height = 150.0;
    v.shade_plot_mode = shade_plot_mode;
    v.render_mode = render_mode;
    let mut doc = drawing();
    doc.add_entity(EntityType::Line(Line::from_coords(
        0.0, 0.0, 0.0, 50.0, 50.0, 0.0,
    )))
    .unwrap();
    doc.add_entity_to_layout(EntityType::Viewport(Box::new(v)), SHEET)
        .unwrap();
    DwgWriter::write_to_vec(&doc).expect("write")
}

fn shade_notes(notes: &[String]) -> Vec<&String> {
    notes
        .iter()
        .filter(|n| n.starts_with("viewport-shadeplot-not-applied"))
        .collect()
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1748_shadeplot_noted() {
    // Rendered (4) and a visual style (3): wireframe is plotted and the layout is named.
    for (mode, render, tag) in [
        (4, ViewportRenderMode::Wireframe2D, "rendered"),
        (3, ViewportRenderMode::Wireframe2D, "style"),
        (0, ViewportRenderMode::FlatShaded, "as-displayed-shaded"),
    ] {
        let bytes = viewport_sheet(mode, render);
        let (out, curves, _) = convert(&bytes, tag);
        assert!(
            curves.len() >= 2,
            "{tag}: the model's line is plotted as wireframe: {curves:?}"
        );
        let notes = sheet_notes(&out);
        assert_eq!(
            shade_notes(&notes),
            ["viewport-shadeplot-not-applied Sheet A"],
            "{tag}: {notes:?}"
        );
        let on_pdf = plot(&bytes, &format!("{tag}-pdf"));
        assert_eq!(
            shade_notes(&on_pdf),
            shade_notes(&notes),
            "{tag}: {on_pdf:?}"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1748_a_wireframe_viewport_has_no_shadeplot_note() {
    for (mode, render) in [
        (0, ViewportRenderMode::Wireframe2D),
        (1, ViewportRenderMode::Wireframe2D),
        (0, ViewportRenderMode::Wireframe3D),
    ] {
        let (out, _, _) = convert(&viewport_sheet(mode, render), "wireframe");
        assert!(
            shade_notes(&sheet_notes(&out)).is_empty(),
            "{mode} {render:?}"
        );
    }
}
