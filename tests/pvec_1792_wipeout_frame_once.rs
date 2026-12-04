//! Issue #1792: the WIPEOUTFRAME mode is read once, from one WIPEOUTVARIABLES object picked the same
//! way on every run (the lowest handle), however many wipeouts the drawing has. Built in memory.
//! Needs `--features pvec-convert`.

#![cfg(feature = "pvec-convert")]

use std::fs;
use std::path::PathBuf;

use acadrust::entities::Wipeout;
use acadrust::objects::{ObjectType, WipeoutVariables};
use acadrust::types::Vector3;
use acadrust::{CadDocument, DwgWriter, EntityType};
use libviprs::cad::CadSource;
use libviprs::pvec::SourceUnit;
use libviprs::pvec::ViewProfile;
use libviprs::pvec::dwg_acadrust::AcadrustProvider;
use libviprs::pvec_convert::PdfPlot;
use lopdf::Document;

const SHEET: &str = "A3";

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("libviprs-1792-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn new_sheet() -> CadDocument {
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
    l.plot_flags.print_lineweights = true;
    doc
}

/// A wipeout over a box that moves up with `n`, so no two coincide.
fn wipeout(n: usize) -> Wipeout {
    Wipeout::rectangular(Vector3::new(0.0, 5.0 * n as f64, 0.0), 20.0, 4.0)
}

/// How many frames the plot strokes as rings of more than two points.
fn frames(doc: &CadDocument, tag: &str) -> usize {
    let bytes = DwgWriter::write_to_vec(doc).expect("write");
    let dest = scratch(tag).join("out.pdf");
    PdfPlot::new(CadSource::Bytes(&bytes), &dest)
        .unit(SourceUnit::Millimeters)
        .view_profile(ViewProfile::print_profile(SHEET))
        .layouts([SHEET])
        .texts(true)
        .fills(true)
        .convert_with::<AcadrustProvider>()
        .unwrap_or_else(|e| panic!("the sheet plots: {e:?}"));
    let pdf = Document::load(&dest).unwrap();
    let ops = pdf
        .get_and_decode_page_content(pdf.get_pages()[&1])
        .unwrap()
        .operations;
    let (mut points, mut rings) = (0, 0);
    for o in &ops {
        match o.operator.as_str() {
            "m" => points = 1,
            "l" => points += 1,
            "S" => {
                if points > 2 {
                    rings += 1;
                }
                points = 0;
            }
            _ => {}
        }
    }
    rings
}

fn with_modes(wipeouts: usize, modes: &[i16]) -> CadDocument {
    let mut doc = new_sheet();
    for n in 0..wipeouts {
        doc.add_entity_to_layout(EntityType::Wipeout(wipeout(n)), SHEET)
            .unwrap();
    }
    // The handles go up in the order given, so the first mode has the lowest.
    for m in modes {
        let h = doc.allocate_handle();
        let mut v = WipeoutVariables::new();
        v.handle = h;
        v.display_frame = *m;
        doc.objects.insert(h, ObjectType::WipeoutVariables(v));
    }
    doc
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1792_two_variable_objects_resolve_to_the_lowest_handle_every_run() {
    // objects is a HashMap, so a scan that takes the first one it meets picks by hash order, which
    // changes from one document to the next.
    for run in 0..12 {
        let doc = with_modes(1, &[0, 1]);
        assert_eq!(frames(&doc, &format!("low-hidden-{run}")), 0, "run {run}");
        let doc = with_modes(1, &[1, 0]);
        assert_eq!(frames(&doc, &format!("low-shown-{run}")), 1, "run {run}");
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1792_every_wipeout_reads_the_same_mode() {
    for (modes, want) in [(vec![], 40), (vec![1], 40), (vec![0], 0), (vec![2], 0)] {
        let doc = with_modes(40, &modes);
        assert_eq!(frames(&doc, "many"), want, "modes {modes:?}");
    }
}
