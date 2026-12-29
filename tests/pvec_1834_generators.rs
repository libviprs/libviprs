#![cfg(all(feature = "pvec-convert", feature = "dwg-acadrust"))]

use std::sync::atomic::{AtomicUsize, Ordering};

use acadrust::entities::{
    BoundaryEdge, BoundaryPath, Hatch, HatchPattern, HatchPatternLine, Line, LwPolyline, LwVertex,
    PolylineEdge, Text, Viewport,
};
use acadrust::objects::ObjectType;
use acadrust::tables::{LineType, LineTypeElement};
use acadrust::types::Vector2;
use acadrust::types::Vector3;
use acadrust::{CadDocument, DwgWriter, EntityType};
use libviprs::cad::CadSource;
use libviprs::pvec::components::StreamSelection;
use libviprs::pvec::identity::{GEN_SEGMENT_SPLIT, GEN_TEXT_CARRIER, GEN_VIEWPORT_PIECE};
use libviprs::pvec::{SourceUnit, ViewProfile};
use libviprs::pvec_convert::PvecConversion;
use pvec_container::identity::IdMap;

const SHEET: &str = "Sheet";

fn sheet() -> CadDocument {
    let mut doc = CadDocument::new();
    let layout = doc.add_layout(SHEET).unwrap();
    let Some(ObjectType::Layout(l)) = doc.objects.get_mut(&layout) else {
        panic!("the layout object");
    };
    l.paper_size = "ANSI_B_(11.00_x_17.00_Inches)".into();
    l.paper_width = 279.4;
    l.paper_height = 431.8;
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
    doc.add_entity_to_layout(
        EntityType::Line(Line::from_coords(100.0, 100.0, 0.0, 110.0, 100.0, 0.0)),
        SHEET,
    )
    .unwrap();
    doc
}

fn wide_polyline() -> EntityType {
    let mut p = LwPolyline::new();
    for (x, y, start, end) in [
        (0.5, 8.0, 0.2, 0.6),
        (10.5, 8.0, 0.6, 0.2),
        (10.5, 18.0, 0.0, 0.0),
    ] {
        let mut v = LwVertex::new(Vector2::new(x, y));
        v.start_width = start;
        v.end_width = end;
        p.add_vertex(v);
    }
    EntityType::LwPolyline(p)
}

fn hatch() -> EntityType {
    let mut pattern = HatchPattern::new("CUSTOM");
    pattern.add_line(HatchPatternLine {
        angle: 0.0,
        base_point: Vector2::new(0.0, 0.0),
        offset: Vector2::new(0.0, 25.0),
        dash_lengths: vec![],
    });
    let mut h = Hatch::with_pattern(pattern);
    let mut path = BoundaryPath::external();
    path.add_edge(BoundaryEdge::Polyline(PolylineEdge::new(
        vec![
            Vector2::new(0.0, 50.0),
            Vector2::new(40.0, 50.0),
            Vector2::new(40.0, 90.0),
            Vector2::new(0.0, 90.0),
        ],
        true,
    )));
    h.add_path(path);
    EntityType::Hatch(Box::new(h))
}

static SCRATCH: AtomicUsize = AtomicUsize::new(0);

fn generators(entity: Option<EntityType>) -> Vec<u16> {
    let mut doc = sheet();
    if let Some(e) = entity {
        doc.add_entity_to_layout(e, SHEET).unwrap();
    }
    generators_of(&doc)
}

fn generators_of(doc: &CadDocument) -> Vec<u16> {
    let bytes = DwgWriter::write_to_vec(doc).unwrap();
    let dir = std::env::temp_dir().join(format!(
        "libviprs-1834-gen-{}-{}",
        std::process::id(),
        SCRATCH.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let out = dir.join("o.pvec");
    let done = PvecConversion::new(CadSource::Bytes(&bytes), &out)
        .unit(SourceUnit::Millimeters)
        .view_profile(ViewProfile::print_profile(SHEET))
        .components(StreamSelection::ALL)
        .texts(true)
        .fills(true)
        .identity(None)
        .convert()
        .unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    let mut found: Vec<u16> = IdMap::decode(&done.id_map.unwrap())
        .unwrap()
        .iter()
        .map(|(key, _)| u16::from_le_bytes([key[key.len() - 6], key[key.len() - 5]]))
        .collect();
    found.sort_unstable();
    found
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1834_a_curve_drawn_as_it_is_has_generator_zero() {
    assert_eq!(generators(None), vec![0]);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1834_a_width_outline_has_its_own_generator() {
    let found = generators(Some(wide_polyline()));
    assert_eq!(found.len(), 2);
    assert_eq!(found[0], 0);
    assert_ne!(found[1], 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1834_a_hatch_carrier_has_a_generator_other_than_a_width_outline() {
    let width = generators(Some(wide_polyline()));
    let hatch = generators(Some(hatch()));
    let hatch_only: Vec<u16> = hatch.into_iter().filter(|g| *g != 0).collect();
    assert!(!hatch_only.is_empty());
    assert!(hatch_only.iter().all(|g| *g != width[1]));
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1834_a_text_carrier_has_the_text_generator() {
    let text = Text::with_value("DOOR", Vector3::new(20.0, 20.0, 0.0)).with_height(5.0);
    let found = generators(Some(EntityType::Text(text)));
    assert!(found.contains(&GEN_TEXT_CARRIER), "{found:?}");
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1834_a_dashed_polyline_has_the_segment_split_generator() {
    let mut doc = sheet();
    let mut dashed = LineType::new("HIDDEN");
    dashed.elements = vec![LineTypeElement::dash(5.0), LineTypeElement::space(2.5)];
    doc.line_types.add(dashed).unwrap();
    let mut p = LwPolyline::new();
    for (x, y) in [(10.0, 10.0), (60.0, 10.0), (60.0, 40.0)] {
        p.add_vertex(LwVertex::new(Vector2::new(x, y)));
    }
    p.common.linetype = "HIDDEN".to_string();
    doc.add_entity_to_layout(EntityType::LwPolyline(p), SHEET)
        .unwrap();
    let found = generators_of(&doc);
    assert!(
        found.iter().any(|g| g & GEN_SEGMENT_SPLIT != 0),
        "{found:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1834_a_curve_cut_by_a_viewport_has_the_viewport_piece_generator() {
    let mut doc = sheet();
    doc.add_entity(EntityType::Line(Line::from_coords(
        -500.0, 0.0, 0.0, 500.0, 0.0, 0.0,
    )))
    .unwrap();
    let vp = Viewport::with_size(Vector3::new(200.0, 200.0, 0.0), 120.0, 80.0);
    doc.add_entity_to_layout(EntityType::Viewport(Box::new(vp)), SHEET)
        .unwrap();
    let found = generators_of(&doc);
    assert!(
        found.iter().any(|g| g & GEN_VIEWPORT_PIECE != 0),
        "{found:?}"
    );
}
