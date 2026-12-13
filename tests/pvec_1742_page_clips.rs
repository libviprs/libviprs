//! Issue #1742: an underlay plots its page the way the page clips it. The page's own clip paths cut
//! strokes, fills, text and pictures, as a form's /BBox cuts what the form paints, and a run of text
//! a clip goes through keeps the whole characters inside it and says so. Page 004 comes from
//! tests/fixtures/attachments/generate.py; the other pages are built here. The underlay sits at
//! (50, 50) mm on an A3 sheet at scale 1, so a page point (x, y) is the sheet point (50 + x, 50 + y)
//! mm. Needs --features pvec-convert.

#![cfg(feature = "pvec-convert")]

use std::fs;
use std::path::{Path, PathBuf};

use acadrust::entities::{RasterImage, Underlay, UnderlayDefinition, UnderlayType};
use acadrust::objects::{ImageDefinition, ObjectType};
use acadrust::plot_style::PlotStyleTable;
use acadrust::types::{Vector2, Vector3};
use acadrust::{CadDocument, DwgWriter, EntityType};
use libviprs::cad::CadSource;
use libviprs::pvec::dwg_acadrust::AcadrustProvider;
use libviprs::pvec::{SourceUnit, ViewProfile};
use libviprs::pvec_convert::PdfPlot;
use lopdf::content::Operation;
use lopdf::{Document, Object, Stream, dictionary};

const SHEET: &str = "Sheet A";
const PT_PER_MM: f64 = 72.0 / 25.4;

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("libviprs-1742b-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn drawing(set: impl FnOnce(&mut Underlay), file: &str) -> Vec<u8> {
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
    l.plot_flags.print_lineweights = true;
    let mut def = UnderlayDefinition::pdf(file, "1");
    def.handle = doc.allocate_handle();
    let handle = def.handle;
    doc.objects
        .insert(handle, ObjectType::UnderlayDefinition(def));
    let mut e = Underlay::new(UnderlayType::Pdf);
    e.definition_handle = handle;
    e.insertion_point = Vector3::new(50.0, 50.0, 0.0);
    e.set_scale(1.0);
    set(&mut e);
    doc.add_entity_to_layout(EntityType::Underlay(e), SHEET)
        .expect("underlay");
    DwgWriter::write_to_vec(&doc).expect("write")
}

struct Plotted {
    notes: Vec<String>,
    ops: Vec<Operation>,
}

/// Plots page file `page`, already in `dir`, after `set` changed the entity.
fn plot_dir(dir: &Path, page: &str, set: impl FnOnce(&mut Underlay)) -> Plotted {
    let bytes = drawing(set, page);
    let dest = dir.join("out.pdf");
    let out = PdfPlot::new(CadSource::Bytes(&bytes), &dest)
        .unit(SourceUnit::Millimeters)
        .view_profile(ViewProfile::print_profile(SHEET))
        .layouts([SHEET])
        .underlays(dir)
        .texts(true)
        .fills(true)
        .plot_style_table(PlotStyleTable::identity("own.ctb"))
        .convert_with::<AcadrustProvider>()
        .unwrap_or_else(|e| panic!("the sheet plots: {e:?}"));
    let pdf = Document::load(&dest).unwrap();
    let ops = pdf
        .get_and_decode_page_content(pdf.get_pages()[&1])
        .unwrap()
        .operations;
    Plotted {
        notes: out.notes,
        ops,
    }
}

const P4: &str = "underlay-page-004.pdf";

/// Plots the fixture page 004.
fn plot4(tag: &str) -> Plotted {
    let dir = scratch(tag);
    let fixtures =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/attachments/underlays");
    fs::copy(fixtures.join(P4), dir.join(P4)).unwrap();
    plot_dir(&dir, P4, |_| {})
}

/// Plots a 100 x 100 pt page holding `content`. The page has the font F1, a 2 x 2 image Im1, a
/// shading pattern P1 and a form Fm1 (box 10 10 to 40 40, a red line across at y = 20).
fn plot_page(tag: &str, content: &str, set: impl FnOnce(&mut Underlay)) -> Plotted {
    let mut doc = Document::with_version("1.5");
    let pages = doc.new_object_id();
    let font = doc.add_object(
        dictionary! {"Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica"},
    );
    let image = doc.add_object(Stream::new(
        dictionary! {"Type" => "XObject", "Subtype" => "Image", "Width" => 2, "Height" => 2,
        "ColorSpace" => "DeviceRGB", "BitsPerComponent" => 8},
        vec![255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0],
    ));
    let pattern = doc.add_object(dictionary! {
        "PatternType" => 2,
        "Shading" => dictionary! {
            "ShadingType" => 2,
            "ColorSpace" => "DeviceRGB",
            "Coords" => vec![0.into(), 0.into(), 100.into(), 0.into()],
            "Function" => dictionary! {
                "FunctionType" => 2,
                "Domain" => vec![0.into(), 1.into()],
                "C0" => vec![1.into(), 0.into(), 0.into()],
                "C1" => vec![0.into(), 0.into(), 1.into()],
                "N" => 1,
            },
        },
    });
    let form = doc.add_object(Stream::new(
        dictionary! {"Type" => "XObject", "Subtype" => "Form",
        "BBox" => vec![10.into(), 10.into(), 40.into(), 40.into()]},
        b"1 0 0 RG 0 20 m 100 20 l S".to_vec(),
    ));
    let contents = doc.add_object(Stream::new(dictionary! {}, content.as_bytes().to_vec()));
    let page = doc.add_object(dictionary! {
        "Type" => "Page",
        "Parent" => pages,
        "MediaBox" => vec![0.into(), 0.into(), 100.into(), 100.into()],
        "Contents" => contents,
        "Resources" => dictionary! {
            "Font" => dictionary! {"F1" => font},
            "XObject" => dictionary! {"Im1" => image, "Fm1" => form},
            "Pattern" => dictionary! {"P1" => pattern},
        },
    });
    doc.objects.insert(
        pages,
        Object::Dictionary(
            dictionary! {"Type" => "Pages", "Kids" => vec![page.into()], "Count" => 1},
        ),
    );
    let catalog = doc.add_object(dictionary! {"Type" => "Catalog", "Pages" => pages});
    doc.trailer.set("Root", catalog);
    let dir = scratch(tag);
    doc.save(dir.join("page.pdf")).unwrap();
    plot_dir(&dir, "page.pdf", set)
}

fn real(o: &Object) -> f64 {
    o.as_float()
        .map(f64::from)
        .unwrap_or_else(|_| o.as_i64().unwrap() as f64)
}

fn near(a: f64, b: f64) -> bool {
    (a - b).abs() < 0.1
}

fn nearc(a: [f64; 3], b: [f64; 3]) -> bool {
    a.iter().zip(b).all(|(x, y)| (x - y).abs() < 0.02)
}

/// One painted fill: its colour, its subpaths (points in mm).
struct Fill {
    colour: [f64; 3],
    subpaths: Vec<Vec<[f64; 2]>>,
}

fn fills(ops: &[Operation]) -> Vec<Fill> {
    let (mut colour, mut subs, mut out) = ([0.0; 3], Vec::<Vec<[f64; 2]>>::new(), Vec::new());
    for o in ops {
        let pt = |i: usize| {
            [
                real(&o.operands[i]) / PT_PER_MM,
                real(&o.operands[i + 1]) / PT_PER_MM,
            ]
        };
        match o.operator.as_str() {
            "rg" => {
                colour = [
                    real(&o.operands[0]),
                    real(&o.operands[1]),
                    real(&o.operands[2]),
                ]
            }
            "g" => colour = [real(&o.operands[0]); 3],
            "m" => subs.push(vec![pt(0)]),
            "l" => subs.last_mut().unwrap().push(pt(0)),
            "c" => subs.last_mut().unwrap().push(pt(4)),
            "re" => {
                let (p, w, h) = (
                    pt(0),
                    real(&o.operands[2]) / PT_PER_MM,
                    real(&o.operands[3]) / PT_PER_MM,
                );
                subs.push(vec![
                    p,
                    [p[0] + w, p[1]],
                    [p[0] + w, p[1] + h],
                    [p[0], p[1] + h],
                ]);
            }
            "f" | "F" | "f*" | "B" | "B*" | "b" | "b*" => {
                out.push(Fill {
                    colour,
                    subpaths: std::mem::take(&mut subs),
                });
            }
            "S" | "s" | "n" => subs.clear(),
            _ => {}
        }
    }
    out
}

fn bbox(f: &Fill) -> [f64; 4] {
    let p: Vec<[f64; 2]> = f.subpaths.iter().flatten().copied().collect();
    let x = p.iter().map(|q| q[0]);
    let y = p.iter().map(|q| q[1]);
    [
        x.clone().fold(f64::MAX, f64::min),
        y.clone().fold(f64::MAX, f64::min),
        x.fold(f64::MIN, f64::max),
        y.fold(f64::MIN, f64::max),
    ]
}

fn has_note(p: &Plotted, n: &str) -> bool {
    p.notes.iter().any(|x| x == n)
}

const CONTENT: &str = "underlay-content-not-drawn page.pdf";

/// The subpaths stroked in `colour`, as points in mm, and whether each was closed.
fn strokes(ops: &[Operation], colour: [f64; 3]) -> Vec<(Vec<[f64; 2]>, bool)> {
    let (mut now, mut subs, mut out) = ([0.0; 3], Vec::<(Vec<[f64; 2]>, bool)>::new(), Vec::new());
    for o in ops {
        let pt = || {
            [
                real(&o.operands[0]) / PT_PER_MM,
                real(&o.operands[1]) / PT_PER_MM,
            ]
        };
        match o.operator.as_str() {
            "RG" => {
                now = [
                    real(&o.operands[0]),
                    real(&o.operands[1]),
                    real(&o.operands[2]),
                ]
            }
            "G" => now = [real(&o.operands[0]); 3],
            "m" => subs.push((vec![pt()], false)),
            "l" => subs.last_mut().unwrap().0.push(pt()),
            "h" => subs.last_mut().unwrap().1 = true,
            "S" | "s" | "B" | "B*" | "b" | "b*" => {
                if nearc(now, colour) {
                    out.append(&mut subs);
                }
                subs.clear();
            }
            "f" | "F" | "f*" | "n" => subs.clear(),
            _ => {}
        }
    }
    out
}

/// The x extents of the strokes of `colour` whose first point is at height `y` mm, left to right.
fn spans(ops: &[Operation], colour: [f64; 3], y: f64) -> Vec<[f64; 2]> {
    let mut out: Vec<[f64; 2]> = strokes(ops, colour)
        .iter()
        .filter(|(p, _)| near(p[0][1], y))
        .map(|(p, _)| {
            let x = p.iter().map(|q| q[0]);
            [
                x.clone().fold(f64::MAX, f64::min),
                x.fold(f64::MIN, f64::max),
            ]
        })
        .collect();
    out.sort_by(|a, b| a[0].total_cmp(&b[0]));
    out
}

fn same_spans(got: &[[f64; 2]], want: &[[f64; 2]]) -> bool {
    got.len() == want.len()
        && got
            .iter()
            .zip(want)
            .all(|(g, w)| near(g[0], w[0]) && near(g[1], w[1]))
}

/// The boxes of the fills of `colour`.
fn boxes(ops: &[Operation], colour: [f64; 3]) -> Vec<[f64; 4]> {
    fills(ops)
        .iter()
        .filter(|f| nearc(f.colour, colour))
        .map(bbox)
        .collect()
}

fn same_box(got: &[[f64; 4]], want: [f64; 4]) -> bool {
    got.len() == 1 && got[0].iter().zip(want).all(|(g, w)| near(*g, w))
}

/// Each text shown, with the x of its matrix in mm, left to right.
fn texts(ops: &[Operation]) -> Vec<(String, f64)> {
    let mut x = 0.0;
    let mut out = Vec::new();
    for o in ops {
        match o.operator.as_str() {
            "Tm" => x = real(&o.operands[4]) / PT_PER_MM,
            "Tj" => out.push((
                String::from_utf8_lossy(o.operands[0].as_str().unwrap()).into_owned(),
                x,
            )),
            _ => {}
        }
    }
    out.sort_by(|a, b| a.1.total_cmp(&b.1));
    out
}

fn pictures(ops: &[Operation]) -> usize {
    ops.iter().filter(|o| o.operator == "Do").count()
}

const RED: [f64; 3] = [1.0, 0.0, 0.0];
const BLUE: [f64; 3] = [0.0, 0.0, 1.0];
const GREEN: [f64; 3] = [0.0, 0.6, 0.0];

/// A U shaped clip over the whole width, with a notch from x = 30 to 60 above y = 5.
const U_CLIP: &str = "0 0 m 100 0 l 100 50 l 60 50 l 60 5 l 30 5 l 30 50 l 0 50 l h W n";
/// An L shaped clip: 10..40 below y = 65, 10..25 above it.
const L_CLIP: &str = "10 50 m 40 50 l 40 65 l 25 65 l 25 90 l 10 90 l h W n";

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn n1742b_a_rectangular_page_clip_cuts_a_stroke() {
    let p = plot4("rect-stroke");
    let got = spans(&p.ops, RED, 70.0);
    assert!(same_spans(&got, &[[60.0, 90.0]]), "{got:?}");
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn n1742b_a_rectangular_page_clip_cuts_a_fill_and_drops_one_outside_it() {
    let p = plot4("rect-fill");
    let got = boxes(&p.ops, BLUE);
    assert!(same_box(&got, [75.0, 75.0, 90.0, 90.0]), "{got:?}");
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn n1742b_a_convex_page_clip_cuts_a_fill() {
    let p = plot4("triangle");
    let got = boxes(&p.ops, [0.8, 0.4, 0.0]);
    assert!(same_box(&got, [110.0, 60.0, 140.0, 75.0]), "{got:?}");
    let f = fills(&p.ops)
        .into_iter()
        .find(|f| nearc(f.colour, [0.8, 0.4, 0.0]))
        .unwrap();
    // The slanted sides of the triangle at y = 25: x = 67.5 and 82.5.
    for corner in [[117.5, 75.0], [132.5, 75.0]] {
        assert!(
            f.subpaths[0]
                .iter()
                .any(|q| near(q[0], corner[0]) && near(q[1], corner[1])),
            "{:?}",
            f.subpaths
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn n1742b_a_non_convex_page_clip_cuts_strokes_exactly() {
    let p = plot4("l-stroke");
    let low = spans(&p.ops, GREEN, 110.0);
    assert!(same_spans(&low, &[[60.0, 90.0]]), "{low:?}");
    let high = spans(&p.ops, GREEN, 130.0);
    assert!(same_spans(&high, &[[60.0, 75.0]]), "{high:?}");
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn n1742b_a_non_convex_page_clip_keeps_a_fill_inside_and_drops_one_in_its_notch() {
    let p = plot4("l-fill");
    let inside = boxes(&p.ops, [1.0, 0.0, 1.0]);
    assert!(same_box(&inside, [62.0, 102.0, 70.0, 110.0]), "{inside:?}");
    assert!(boxes(&p.ops, [0.0, 1.0, 1.0]).is_empty());
    let q = plot_page(
        "l-fill-quiet",
        &format!("{L_CLIP} 0 0 1 rg 12 52 8 8 re f 30 70 8 8 re f"),
        |_| {},
    );
    assert_eq!(boxes(&q.ops, BLUE).len(), 1);
    assert!(!has_note(&q, CONTENT), "{:?}", q.notes);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn n1742b_a_fill_a_non_convex_page_clip_cuts_is_left_out_and_says_so() {
    let p = plot_page(
        "l-cut",
        &format!("{L_CLIP} 0 0 1 rg 20 55 30 20 re f"),
        |_| {},
    );
    assert!(boxes(&p.ops, BLUE).is_empty(), "{:?}", boxes(&p.ops, BLUE));
    assert!(has_note(&p, CONTENT), "{:?}", p.notes);
    // The same for one that holds the whole notch, with its corners on the notch's own lines.
    let q = plot_page(
        "notch-held",
        &format!("{U_CLIP} 0 0 1 rg 30 0 30 50 re f"),
        |_| {},
    );
    assert!(boxes(&q.ops, BLUE).is_empty(), "{:?}", boxes(&q.ops, BLUE));
    assert!(has_note(&q, CONTENT), "{:?}", q.notes);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn n1742b_nested_page_clips_intersect_and_end_with_their_q() {
    let p = plot_page(
        "nested",
        "q 10 0 50 100 re W n q 40 0 50 100 re W n 1 0 0 RG 0 30 m 100 30 l S Q \
         1 0 0 RG 0 50 m 100 50 l S Q 1 0 0 RG 0 70 m 100 70 l S",
        |_| {},
    );
    for (y, want) in [
        (80.0, [90.0, 110.0]),
        (100.0, [60.0, 110.0]),
        (120.0, [50.0, 150.0]),
    ] {
        let got = spans(&p.ops, RED, y);
        assert!(same_spans(&got, &[want]), "{y}: {got:?}");
    }
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn n1742b_the_clip_rule_decides_whether_a_ring_inside_is_a_hole() {
    // Two squares wound the same way: a hole under W*, none under W.
    let squares = "10 10 80 80 re 30 30 40 40 re";
    let line = "1 0 0 RG 0 50 m 100 50 l S";
    let odd = plot_page("odd", &format!("{squares} W* n {line}"), |_| {});
    let got = spans(&odd.ops, RED, 100.0);
    assert!(same_spans(&got, &[[60.0, 80.0], [120.0, 140.0]]), "{got:?}");
    let non_zero = plot_page("nonzero", &format!("{squares} W n {line}"), |_| {});
    let got = spans(&non_zero.ops, RED, 100.0);
    let (first, last) = (got.first().unwrap(), got.last().unwrap());
    assert!(near(first[0], 60.0) && near(last[1], 140.0), "{got:?}");
    let drawn: f64 = got.iter().map(|s| s[1] - s[0]).sum();
    assert!(near(drawn, 80.0), "{got:?}");
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn n1742b_an_empty_page_clip_leaves_nothing_and_needs_no_note() {
    let p = plot_page(
        "empty",
        "q 10 10 m 20 20 l W n 1 0 0 RG 0 50 m 100 50 l S 0 0 1 rg 5 5 50 50 re f \
         BT /F1 6 Tf 20 20 Td (in) Tj ET 40 0 0 40 20 20 cm /Im1 Do Q",
        |_| {},
    );
    assert!(strokes(&p.ops, RED).is_empty());
    assert!(boxes(&p.ops, BLUE).is_empty());
    assert!(texts(&p.ops).is_empty(), "{:?}", texts(&p.ops));
    assert_eq!(pictures(&p.ops), 0);
    assert!(!has_note(&p, CONTENT), "{:?}", p.notes);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn n1742b_a_path_inside_its_clip_stays_closed_and_one_on_the_edge_is_kept() {
    let p = plot_page(
        "edge",
        "10 10 80 80 re W n 1 0 0 RG 20 20 30 30 re S 0 0 1 RG 10 10 80 80 re S",
        |_| {},
    );
    // A square stroked whole comes out as one run that ends where it starts.
    for colour in [RED, BLUE] {
        let got = strokes(&p.ops, colour);
        assert!(got.len() == 1 && got[0].0.len() == 5, "{got:?}");
        assert_eq!(got[0].0[0], got[0].0[4], "{got:?}");
    }
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn n1742b_a_form_box_cuts_the_strokes_and_fills_of_the_form() {
    let p = plot4("form");
    let line = spans(&p.ops, [0.5, 0.0, 0.5], 105.0);
    assert!(same_spans(&line, &[[110.0, 140.0]]), "{line:?}");
    let fill = boxes(&p.ops, [0.4, 0.4, 0.4]);
    assert!(same_box(&fill, [110.0, 120.0, 120.0, 130.0]), "{fill:?}");
    // The box ends with the form.
    let q = plot_page("form-end", "/Fm1 Do 0 0 1 RG 0 60 m 100 60 l S", |_| {});
    let inside = spans(&q.ops, RED, 70.0);
    assert!(same_spans(&inside, &[[60.0, 90.0]]), "{inside:?}");
    let after = spans(&q.ops, BLUE, 110.0);
    assert!(same_spans(&after, &[[50.0, 150.0]]), "{after:?}");
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn n1742b_a_run_a_page_clip_goes_through_keeps_the_whole_characters_inside() {
    // WWWWiiii at 6 pt from x = 20 is 24 pt long; in the plot font the fourth W ends at 39.4 and
    // the first i at 40.6, past the clip at 40.
    let p = plot4("run");
    let got = texts(&p.ops);
    assert!(
        got.len() == 1 && got[0].0 == "WWWW" && near(got[0].1, 70.0),
        "{got:?}"
    );
    assert!(
        has_note(&p, "underlay-content-not-drawn underlay-page-004.pdf"),
        "{:?}",
        p.notes
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn n1742b_a_run_that_starts_outside_the_clip_keeps_its_characters_inside() {
    let p = plot_page(
        "run-tail",
        "40 0 60 100 re W n BT /F1 6 Tf 20 30 Td (WWWWiiii) Tj ET",
        |_| {},
    );
    let got = texts(&p.ops);
    assert!(
        got.len() == 1 && got[0].0 == "iii" && near(got[0].1, 90.57),
        "{got:?}"
    );
    assert!(has_note(&p, CONTENT), "{:?}", p.notes);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn n1742b_a_run_wholly_inside_or_outside_its_clip_needs_no_note() {
    let p = plot_page(
        "run-quiet",
        "10 10 60 60 re W n BT /F1 6 Tf 20 20 Td (in) Tj ET BT /F1 6 Tf 20 80 Td (out) Tj ET",
        |_| {},
    );
    let got = texts(&p.ops);
    assert!(got.len() == 1 && got[0].0 == "in", "{got:?}");
    assert!(!has_note(&p, CONTENT), "{:?}", p.notes);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn n1742b_a_run_over_the_notch_of_a_clip_is_drawn_in_two_pieces() {
    // Twenty W at 6 pt with the reader's default width: 3 pt a character from x = 20.
    let p = plot_page(
        "run-notch",
        &format!("{U_CLIP} BT /F1 6 Tf 20 20 Td (WWWWWWWWWWWWWWWWWWWW) Tj ET"),
        |_| {},
    );
    let got = texts(&p.ops);
    assert!(
        got.len() == 2
            && got[0].0 == "WWW"
            && near(got[0].1, 70.0)
            && got[1].0 == "WWWWWW"
            && near(got[1].1, 112.0),
        "{got:?}"
    );
    assert!(has_note(&p, CONTENT), "{:?}", p.notes);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn n1742b_the_entity_clip_cuts_a_run_the_same_way() {
    let p = plot_page("run-entity", "BT /F1 6 Tf 20 30 Td (WWWWiiii) Tj ET", |e| {
        e.set_rectangular_clip(Vector2::new(0.0, 0.0), Vector2::new(40.0, 100.0))
    });
    let got = texts(&p.ops);
    assert!(
        got.len() == 1 && got[0].0 == "WWWW" && near(got[0].1, 70.0),
        "{got:?}"
    );
    assert!(has_note(&p, CONTENT), "{:?}", p.notes);
    // Inverted, it keeps what is on the other side.
    let q = plot_page(
        "run-inverted",
        "BT /F1 6 Tf 20 30 Td (WWWWiiii) Tj ET",
        |e| {
            e.set_rectangular_clip(Vector2::new(0.0, 0.0), Vector2::new(40.0, 100.0));
            e.clip_inverted = true;
        },
    );
    let got = texts(&q.ops);
    assert!(got.len() == 1 && got[0].0 == "iii", "{got:?}");
    assert!(has_note(&q, CONTENT), "{:?}", q.notes);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn n1742b_a_picture_the_page_clips_away_needs_no_note() {
    let p = plot_page(
        "picture-gone",
        "0 0 m 100 100 l S q 0 0 5 5 re W n 20 0 0 20 60 60 cm /Im1 Do Q",
        |_| {},
    );
    assert_eq!(pictures(&p.ops), 0);
    assert!(!has_note(&p, CONTENT), "{:?}", p.notes);
    // One the clip cuts is placed.
    let q = plot_page(
        "picture-cut",
        "0 0 m 100 100 l S q 60 60 10 20 re W n 20 0 0 20 60 60 cm /Im1 Do Q",
        |_| {},
    );
    assert_eq!(pictures(&q.ops), 1, "{:?}", q.notes);
    assert!(!has_note(&q, CONTENT), "{:?}", q.notes);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn n1742b_a_pattern_fill_the_page_clips_away_needs_no_note() {
    let p = plot_page(
        "pattern-gone",
        "0 0 20 20 re W n /Pattern cs /P1 scn 50 50 20 20 re f",
        |_| {},
    );
    assert!(!has_note(&p, CONTENT), "{:?}", p.notes);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn n1742b_clipping_against_a_huge_path_stops_at_its_budget_and_says_so() {
    // A clip of 20,000 corners and 3,000 strokes across it: more work than one underlay gets.
    let mut content = String::new();
    for i in 0..20_000 {
        let a = f64::from(i) / 20_000.0 * std::f64::consts::TAU;
        let op = if i == 0 { "m" } else { "l" };
        content.push_str(&format!(
            "{:.6} {:.6} {op} ",
            50.0 + 45.0 * a.cos(),
            50.0 + 45.0 * a.sin()
        ));
    }
    content.push_str("h W n 1 0 0 RG ");
    for i in 0..3_000 {
        let y = 20.0 + f64::from(i) * 0.02;
        content.push_str(&format!("0 {y:.3} m 100 {y:.3} l S "));
    }
    let p = plot_page("budget", &content, |_| {});
    let drawn = strokes(&p.ops, RED).len();
    assert!(drawn > 0 && drawn < 3_000, "{drawn}");
    assert!(has_note(&p, CONTENT), "{:?}", p.notes);
    // Nothing is drawn past the clip to make up for it.
    assert!(
        strokes(&p.ops, RED)
            .iter()
            .flat_map(|(s, _)| s)
            .all(|q| q[0] > 54.9 && q[0] < 145.1)
    );
}

/// The matrix of each picture placed, as its width, height and lower left corner in mm.
fn placed(ops: &[Operation]) -> Vec<[f64; 4]> {
    let mut cm = [0.0; 4];
    let mut out = Vec::new();
    for o in ops {
        match o.operator.as_str() {
            "cm" => cm = [0, 3, 4, 5].map(|i| real(&o.operands[i]) / PT_PER_MM),
            "Do" => out.push(cm),
            _ => {}
        }
    }
    out
}

/// Nothing is stroked or filled.
fn no_linework(ops: &[Operation]) -> bool {
    !ops.iter().any(|o| {
        matches!(
            o.operator.as_str(),
            "S" | "s" | "f" | "F" | "f*" | "B" | "B*" | "b" | "b*" | "Tj"
        )
    })
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn n1742b_a_sheet_that_holds_only_an_underlay_picture_plots_it() {
    let p = plot_page("only-picture", "20 0 0 20 60 60 cm /Im1 Do", |_| {});
    let got = placed(&p.ops);
    assert!(
        got.len() == 1
            && got[0]
                .iter()
                .zip([20.0, 20.0, 110.0, 110.0])
                .all(|(g, w)| near(*g, w)),
        "{got:?} {:?}",
        p.notes
    );
    assert!(no_linework(&p.ops), "{:?}", p.ops);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn n1742b_a_sheet_that_holds_only_an_image_plots_it() {
    let dir = scratch("only-image");
    image::RgbImage::from_pixel(4, 4, image::Rgb([200, 0, 0]))
        .save(dir.join("logo.png"))
        .unwrap();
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
    let mut def = ImageDefinition::new("logo.png");
    def.handle = doc.allocate_handle();
    def.size_in_pixels = (4, 4);
    def.is_loaded = true;
    let handle = def.handle;
    doc.objects.insert(handle, ObjectType::ImageDefinition(def));
    let mut picture = RasterImage::new("logo.png", Vector3::new(100.0, 120.0, 0.0), 4.0, 4.0);
    picture.u_vector = Vector3::new(10.0, 0.0, 0.0);
    picture.v_vector = Vector3::new(0.0, 5.0, 0.0);
    picture.definition_handle = Some(handle);
    doc.add_entity_to_layout(EntityType::RasterImage(picture), SHEET)
        .expect("image");
    let bytes = DwgWriter::write_to_vec(&doc).expect("write");
    let dest = dir.join("out.pdf");
    let out = PdfPlot::new(CadSource::Bytes(&bytes), &dest)
        .unit(SourceUnit::Millimeters)
        .view_profile(ViewProfile::print_profile(SHEET))
        .layouts([SHEET])
        .images(&dir)
        .convert_with::<AcadrustProvider>()
        .unwrap_or_else(|e| panic!("the sheet plots: {e:?}"));
    let pdf = Document::load(&dest).unwrap();
    let ops = pdf
        .get_and_decode_page_content(pdf.get_pages()[&1])
        .unwrap()
        .operations;
    let got = placed(&ops);
    assert!(
        got.len() == 1
            && got[0]
                .iter()
                .zip([40.0, 20.0, 100.0, 120.0])
                .all(|(g, w)| near(*g, w)),
        "{got:?} {:?}",
        out.notes
    );
    assert!(no_linework(&ops), "{ops:?}");
}

/// Plots a 100 x 100 pt page that invokes a form with the box `bbox` holding `form`, after `page`
/// has run. Form and page share the font F1 and the 2 x 2 image Im1.
fn plot_form(tag: &str, bbox: [i64; 4], form: &str, page: &str) -> Plotted {
    let mut doc = Document::with_version("1.5");
    let pages = doc.new_object_id();
    let font = doc.add_object(
        dictionary! {"Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica"},
    );
    let image = doc.add_object(Stream::new(
        dictionary! {"Type" => "XObject", "Subtype" => "Image", "Width" => 2, "Height" => 2,
        "ColorSpace" => "DeviceRGB", "BitsPerComponent" => 8},
        vec![255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0],
    ));
    let boxed = doc.add_object(Stream::new(
        dictionary! {
            "Type" => "XObject",
            "Subtype" => "Form",
            "BBox" => bbox.iter().map(|v| Object::Integer(*v)).collect::<Vec<_>>(),
            "Resources" => dictionary! {
                "Font" => dictionary! {"F1" => font},
                "XObject" => dictionary! {"Im1" => image},
            },
        },
        form.as_bytes().to_vec(),
    ));
    let contents = doc.add_object(Stream::new(
        dictionary! {},
        format!("/Fm Do {page}").into_bytes(),
    ));
    let leaf = doc.add_object(dictionary! {
        "Type" => "Page",
        "Parent" => pages,
        "MediaBox" => vec![0.into(), 0.into(), 100.into(), 100.into()],
        "Contents" => contents,
        "Resources" => dictionary! {
            "Font" => dictionary! {"F1" => font},
            "XObject" => dictionary! {"Im1" => image, "Fm" => boxed},
        },
    });
    doc.objects.insert(
        pages,
        Object::Dictionary(
            dictionary! {"Type" => "Pages", "Kids" => vec![leaf.into()], "Count" => 1},
        ),
    );
    let catalog = doc.add_object(dictionary! {"Type" => "Catalog", "Pages" => pages});
    doc.trailer.set("Root", catalog);
    let dir = scratch(tag);
    doc.save(dir.join("page.pdf")).unwrap();
    plot_dir(&dir, "page.pdf", |_| {})
}

/// The share of the pixels of the plot's pictures that show, from their soft masks.
fn shown(tag: &str) -> f64 {
    let path = std::env::temp_dir()
        .join(format!("libviprs-1742b-{tag}-{}", std::process::id()))
        .join("out.pdf");
    let pdf = Document::load(path).unwrap();
    let (mut shown, mut all) = (0usize, 0usize);
    for object in pdf.objects.values() {
        let Ok(image) = object.as_stream() else {
            continue;
        };
        if !image
            .dict
            .get(b"Subtype")
            .is_ok_and(|s| s.as_name().is_ok_and(|n| n == b"Image"))
        {
            continue;
        }
        // A soft mask is an image too, and is counted through the picture that names it.
        if image
            .dict
            .get(b"ColorSpace")
            .is_ok_and(|c| c.as_name().is_ok_and(|n| n == b"DeviceGray"))
        {
            continue;
        }
        let number = |k: &[u8]| image.dict.get(k).and_then(Object::as_i64).unwrap() as usize;
        let size = number(b"Width") * number(b"Height");
        all += size;
        shown += match image.dict.get(b"SMask").and_then(Object::as_reference) {
            Ok(mask) => {
                let mask = pdf.get_object(mask).and_then(Object::as_stream).unwrap();
                let alpha = mask
                    .decompressed_content()
                    .unwrap_or_else(|_| mask.content.clone());
                alpha.iter().filter(|a| **a > 127).count()
            }
            Err(_) => size,
        };
    }
    assert!(all > 0, "a picture");
    shown as f64 / all as f64
}

const CUT_BOX: [i64; 4] = [10, 10, 40, 40];

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn n1742b_a_form_box_cuts_the_text_of_the_form() {
    // Wholly inside, and wholly outside.
    let p = plot_form(
        "form-text",
        CUT_BOX,
        "BT /F1 6 Tf 12 20 Td (in) Tj ET BT /F1 6 Tf 60 20 Td (out) Tj ET",
        "BT /F1 6 Tf 60 60 Td (after) Tj ET",
    );
    let got: Vec<String> = texts(&p.ops).into_iter().map(|t| t.0).collect();
    assert_eq!(got, ["in", "after"]);
    assert!(!has_note(&p, CONTENT), "{:?}", p.notes);
    // Across its right edge: the whole characters inside, and the note.
    let q = plot_form(
        "form-text-cut",
        CUT_BOX,
        "BT /F1 6 Tf 20 20 Td (WWWWiiii) Tj ET",
        "",
    );
    let got: Vec<String> = texts(&q.ops).into_iter().map(|t| t.0).collect();
    assert!(
        got.len() == 1 && got[0].starts_with('W') && !got[0].contains('i'),
        "{got:?}"
    );
    assert!(has_note(&q, CONTENT), "{:?}", q.notes);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn n1742b_a_form_box_cuts_the_pictures_of_the_form() {
    const LINE: &str = "0 0 m 100 100 l S";
    // Wholly outside.
    let p = plot_form(
        "form-picture-gone",
        CUT_BOX,
        "q 20 0 0 20 60 60 cm /Im1 Do Q",
        LINE,
    );
    assert_eq!(pictures(&p.ops), 0);
    assert!(!has_note(&p, CONTENT), "{:?}", p.notes);
    // Wholly inside.
    let q = plot_form(
        "form-picture-whole",
        CUT_BOX,
        "q 20 0 0 20 15 15 cm /Im1 Do Q",
        LINE,
    );
    assert_eq!(pictures(&q.ops), 1, "{:?}", q.notes);
    assert!((shown("form-picture-whole") - 1.0).abs() < 0.01);
    // A quarter of it inside the box.
    let r = plot_form(
        "form-picture-cut",
        CUT_BOX,
        "q 20 0 0 20 30 30 cm /Im1 Do Q",
        LINE,
    );
    assert_eq!(pictures(&r.ops), 1, "{:?}", r.notes);
    let share = shown("form-picture-cut");
    assert!((share - 0.25).abs() < 0.05, "{share}");
    assert!(!has_note(&r, CONTENT), "{:?}", r.notes);
    // The box ends with the form.
    let s = plot_form(
        "form-picture-after",
        CUT_BOX,
        "",
        "q 20 0 0 20 60 60 cm /Im1 Do Q 0 0 m 100 100 l S",
    );
    assert_eq!(pictures(&s.ops), 1, "{:?}", s.notes);
    assert!((shown("form-picture-after") - 1.0).abs() < 0.01);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn n1742b_a_page_that_clips_to_the_shapes_of_its_text_says_so() {
    for mode in [4, 5, 6, 7] {
        let p = plot_page(
            &format!("glyph-clip-{mode}"),
            &format!("q BT {mode} Tr /F1 20 Tf 10 10 Td (A) Tj ET 0 0 1 rg 20 20 30 30 re f Q"),
            |_| {},
        );
        assert!(has_note(&p, CONTENT), "{mode}: {:?}", p.notes);
    }
    // The clip ends with its Q.
    let q = plot_page(
        "glyph-clip-over",
        "q BT 7 Tr /F1 20 Tf 10 10 Td (A) Tj ET Q 0 0 1 rg 20 20 30 30 re f",
        |_| {},
    );
    assert!(!has_note(&q, CONTENT), "{:?}", q.notes);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn i1844_a_text_clip_over_only_text_says_so() {
    let p = plot_page(
        "i1844-clip-text",
        "q BT 7 Tr /F1 20 Tf 10 10 Td (A) Tj ET BT 0 Tr /F1 6 Tf 20 60 Td (hello) Tj ET Q",
        |_| {},
    );
    assert!(has_note(&p, CONTENT), "{:?}", p.notes);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn i1844_a_text_clip_over_only_a_picture_says_so() {
    let p = plot_page(
        "i1844-clip-picture",
        "q BT 7 Tr /F1 20 Tf 10 10 Td (A) Tj ET 20 0 0 20 60 60 cm /Im1 Do Q",
        |_| {},
    );
    assert!(has_note(&p, CONTENT), "{:?}", p.notes);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn i1844_text_and_pictures_outside_a_text_clip_need_no_note() {
    let p = plot_page(
        "i1844-clip-outside",
        "BT /F1 6 Tf 20 60 Td (before) Tj ET q 20 0 0 20 60 60 cm /Im1 Do Q \
         q BT 7 Tr /F1 20 Tf 10 10 Td (A) Tj ET Q \
         BT /F1 6 Tf 20 30 Td (after) Tj ET q 20 0 0 20 60 30 cm /Im1 Do Q",
        |_| {},
    );
    assert!(!has_note(&p, CONTENT), "{:?}", p.notes);
}
