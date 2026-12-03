//! Issue #1738: `PdfPlot::all_layers` plots with every layer on, thawed and printing. A sheet holds one
//! line on each kind of layer that hides it (off, frozen, no-plot, and an `XR|WALL` layer of an
//! external reference), and a viewport shows model space where one layer is frozen in the viewport and
//! another in the layer table. Everything is built in memory. Needs `--features pvec-convert`.

#![cfg(feature = "pvec-convert")]

use std::fs;
use std::path::PathBuf;

use acadrust::entities::{Line, Viewport};
use acadrust::objects::ObjectType;
use acadrust::tables::Layer;
use acadrust::types::Vector3;
use acadrust::{CadDocument, DwgWriter, EntityType};
use libviprs::cad::CadSource;
use libviprs::pvec::dwg_acadrust::AcadrustProvider;
use libviprs::pvec::{SourceUnit, ViewProfile};
use libviprs::pvec_convert::PdfPlot;
use lopdf::Document;

const SHEET: &str = "Sheet A";

fn line_on(layer: &str, y: f64) -> EntityType {
    let mut l = Line::from_coords(10.0, y, 0.0, 60.0, y, 0.0);
    l.common.layer = layer.to_string();
    EntityType::Line(l)
}

fn layer(doc: &mut CadDocument, name: &str, set: impl FnOnce(&mut Layer)) -> Layer {
    let mut l = Layer::new(name);
    set(&mut l);
    l.handle = doc.allocate_handle();
    doc.layers.add(l.clone()).expect("layer");
    l
}

/// Five paper-space lines (one plain) and, through a viewport, two model-space lines.
fn drawing() -> Vec<u8> {
    let mut doc = CadDocument::new();
    layer(&mut doc, "Off", |l| l.turn_off());
    layer(&mut doc, "Frozen", |l| l.freeze());
    layer(&mut doc, "NoPlot", |l| l.is_plottable = false);
    layer(&mut doc, "XR|WALL", |l| {
        l.turn_off();
        l.flags.xref_dependent = true;
    });
    let cold = layer(&mut doc, "ColdInViewport", |_| {});
    layer(&mut doc, "ModelFrozen", |l| l.freeze());
    doc.add_entity(line_on("0", 0.0)).unwrap();
    doc.add_entity(line_on("ColdInViewport", 5.0)).unwrap();
    doc.add_entity(line_on("ModelFrozen", 10.0)).unwrap();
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
    for (i, name) in ["0", "Off", "Frozen", "NoPlot", "XR|WALL"]
        .iter()
        .enumerate()
    {
        doc.add_entity_to_layout(line_on(name, 100.0 + 10.0 * i as f64), SHEET)
            .unwrap();
    }
    let mut vp = Viewport::with_size(Vector3::new(200.0, 200.0, 0.0), 120.0, 80.0);
    vp.id = 2;
    vp.freeze_layer(cold.handle);
    doc.add_entity_to_layout(EntityType::Viewport(Box::new(vp)), SHEET)
        .unwrap();
    DwgWriter::write_to_vec(&doc).expect("write")
}

fn lines_drawn(all: bool, tag: &str) -> usize {
    let dir: PathBuf =
        std::env::temp_dir().join(format!("libviprs-1738-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let dest = dir.join("out.pdf");
    let bytes = drawing();
    PdfPlot::new(CadSource::Bytes(&bytes), &dest)
        .unit(SourceUnit::Millimeters)
        .view_profile(ViewProfile::print_profile(SHEET))
        .layouts([SHEET])
        .all_layers(all)
        .convert_with::<AcadrustProvider>()
        .unwrap_or_else(|e| panic!("the sheet plots: {e:?}"));
    let doc = Document::load(&dest).unwrap();
    let ops = doc
        .get_and_decode_page_content(doc.get_pages()[&1])
        .unwrap()
        .operations;
    ops.iter().filter(|o| o.operator == "l").count()
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1738_without_the_option_the_hidden_layers_stay_hidden() {
    // The plain paper line, and the one model line the viewport shows.
    assert_eq!(lines_drawn(false, "default"), 2);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1738_all_layers_draws_a_line_on_every_off_frozen_no_plot_and_xref_layer() {
    // Five on the sheet, and the three model lines through the viewport.
    assert_eq!(lines_drawn(true, "all"), 8);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1738_all_layers_thaws_a_layer_frozen_in_the_viewport_only() {
    assert!(lines_drawn(true, "vp") > lines_drawn(false, "vp-base") + 3);
}
