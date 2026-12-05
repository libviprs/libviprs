//! Issue #1806: a PDF underlay plots what its page fills, shows and writes, not only its strokes.
//! The fixture pages are written by tests/fixtures/attachments/generate.py (page 002: a red box, a
//! blue square, the text "Plan", a 2 x 2 image, a green line in an optional content layer; page 003:
//! an even-odd square with a hole, a Bezier circle, a filled and stroked rectangle, a shading
//! pattern fill, a turned image, turned text). The underlay sits at (50, 50) mm on an A3 sheet at
//! scale 1, so a page point (x, y) is the sheet point (50 + x, 50 + y) mm. Needs
//! --features pvec-convert.

#![cfg(feature = "pvec-convert")]

use std::fs;
use std::path::{Path, PathBuf};

use acadrust::entities::{Underlay, UnderlayDefinition, UnderlayType};
use acadrust::objects::ObjectType;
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
    let d = std::env::temp_dir().join(format!("libviprs-1806-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn drawing(set: impl FnOnce(&mut Underlay), file: &str, model: bool) -> Vec<u8> {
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
    if model {
        // The underlay is in model space, seen through a window 200 by 150 mm centred at (210, 148)
        // onto the model around the origin at 1 : 1.
        doc.add_entity(EntityType::Underlay(e)).expect("underlay");
        let mut v = acadrust::entities::Viewport::new();
        v.id = 2;
        v.center = Vector3::new(210.0, 148.0, 0.0);
        v.width = 200.0;
        v.height = 150.0;
        v.view_center = Vector3::new(0.0, 0.0, 0.0);
        v.view_height = 150.0;
        doc.add_entity_to_layout(EntityType::Viewport(Box::new(v)), SHEET)
            .expect("viewport");
    } else {
        doc.add_entity_to_layout(EntityType::Underlay(e), SHEET)
            .expect("underlay");
    }
    DwgWriter::write_to_vec(&doc).expect("write")
}

struct Plotted {
    notes: Vec<String>,
    ops: Vec<Operation>,
    pdf: Document,
}

/// Plots page file `page` with texts and fills on (or off), after `set` changed the entity.
fn plot_with(
    tag: &str,
    page: &str,
    texts: bool,
    fills: bool,
    set: impl FnOnce(&mut Underlay),
) -> Plotted {
    plot_in(tag, page, texts, fills, false, set)
}

fn plot_in(
    tag: &str,
    page: &str,
    texts: bool,
    fills: bool,
    model: bool,
    set: impl FnOnce(&mut Underlay),
) -> Plotted {
    let dir = scratch(tag);
    let fixtures =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/attachments/underlays");
    fs::copy(fixtures.join(page), dir.join(page)).unwrap();
    plot_dir(&dir, page, texts, fills, model, set)
}

/// Plots page file `page`, already in `dir`.
fn plot_dir(
    dir: &Path,
    page: &str,
    texts: bool,
    fills: bool,
    model: bool,
    set: impl FnOnce(&mut Underlay),
) -> Plotted {
    let bytes = drawing(set, page, model);
    let dest = dir.join("out.pdf");
    let out = PdfPlot::new(CadSource::Bytes(&bytes), &dest)
        .unit(SourceUnit::Millimeters)
        .view_profile(ViewProfile::print_profile(SHEET))
        .layouts([SHEET])
        .underlays(dir)
        .texts(texts)
        .fills(fills)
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
        pdf,
    }
}

fn plot(tag: &str, page: &str, set: impl FnOnce(&mut Underlay)) -> Plotted {
    plot_with(tag, page, true, true, set)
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

/// One painted fill: its colour, its subpaths (points in mm), and whether the operator was even-odd.
struct Fill {
    colour: [f64; 3],
    subpaths: Vec<Vec<[f64; 2]>>,
    even_odd: bool,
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
                    even_odd: o.operator.ends_with('*'),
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

fn find_fill(ops: &[Operation], colour: [f64; 3]) -> Option<Fill> {
    fills(ops).into_iter().find(|f| nearc(f.colour, colour))
}

fn shown(ops: &[Operation]) -> Vec<u8> {
    ops.iter()
        .filter(|o| o.operator == "Tj")
        .flat_map(|o| o.operands[0].as_str().unwrap().to_vec())
        .collect()
}

fn text_colour(ops: &[Operation]) -> [f64; 3] {
    let mut c = [0.0; 3];
    for o in ops {
        match o.operator.as_str() {
            "rg" => {
                c = [
                    real(&o.operands[0]),
                    real(&o.operands[1]),
                    real(&o.operands[2]),
                ]
            }
            "g" => c = [real(&o.operands[0]); 3],
            "Tj" => return c,
            _ => {}
        }
    }
    panic!("no text");
}

fn has_note(p: &Plotted, n: &str) -> bool {
    p.notes.iter().any(|x| x == n)
}

const P2: &str = "underlay-page-002.pdf";
const P3: &str = "underlay-page-003.pdf";
const CONTENT2: &str = "underlay-content-not-drawn underlay-page-002.pdf";
const CONTENT3: &str = "underlay-content-not-drawn underlay-page-003.pdf";

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1806_a_filled_path_is_filled_in_its_own_colour_at_its_place() {
    let p = plot("fill", P2, |_| {});
    let f = find_fill(&p.ops, [0.0, 0.0, 1.0])
        .unwrap_or_else(|| panic!("a blue fill: {:?}", fills(&p.ops).len()));
    let [x0, y0, x1, y1] = bbox(&f);
    assert!(
        near(x0, 70.0) && near(y0, 70.0) && near(x1, 90.0) && near(y1, 90.0),
        "{:?}",
        bbox(&f)
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1806_page_text_is_shown_as_text_at_its_place() {
    let p = plot("text", P2, |_| {});
    assert_eq!(shown(&p.ops), b"Plan");
    let tm = p
        .ops
        .iter()
        .find(|o| o.operator == "Tm")
        .expect("text is placed");
    let (x, y) = (
        real(&tm.operands[4]) / PT_PER_MM,
        real(&tm.operands[5]) / PT_PER_MM,
    );
    assert!(near(x, 100.0) && near(y, 110.0), "{x} {y}");
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1806_the_page_image_is_placed_as_a_picture() {
    let p = plot("image", P2, |_| {});
    assert_eq!(
        p.ops.iter().filter(|o| o.operator == "Do").count(),
        1,
        "one picture"
    );
    let cm = p
        .ops
        .iter()
        .rev()
        .skip_while(|o| o.operator != "Do")
        .find(|o| o.operator == "cm")
        .expect("the picture has a matrix");
    let v: Vec<f64> = cm.operands.iter().map(real).collect();
    // 20 pt square at page (60, 20): 20 mm at (110, 70).
    assert!(
        near(v[0] / PT_PER_MM, 20.0) && near(v[3] / PT_PER_MM, 20.0),
        "{v:?}"
    );
    assert!(
        near(v[4] / PT_PER_MM, 110.0) && near(v[5] / PT_PER_MM, 70.0),
        "{v:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1806_fills_follow_contrast_fade_and_monochrome() {
    // blue at contrast 50 is half way to white: (0.5, 0.5, 1).
    let c = plot("c50", P2, |e| e.contrast = 50);
    assert!(find_fill(&c.ops, [0.5, 0.5, 1.0]).is_some());
    // fade 50 after contrast 100: (0.5, 0.5, 1).
    let f = plot("f50", P2, |e| e.set_fade(50));
    assert!(find_fill(&f.ops, [0.5, 0.5, 1.0]).is_some());
    // monochrome: luminance 0.114.
    let m = plot("mono", P2, |e| e.set_monochrome(true));
    assert!(find_fill(&m.ops, [0.114, 0.114, 0.114]).is_some());
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1806_text_follows_fade_like_a_stroke() {
    // The page paints its text in the fill colour in force, which is still the blue of the square.
    let plain = plot("tplain", P2, |_| {});
    assert!(
        nearc(text_colour(&plain.ops), [0.0, 0.0, 1.0]),
        "{:?}",
        text_colour(&plain.ops)
    );
    let faded = plot("tfade", P2, |e| e.set_fade(50));
    assert!(
        nearc(text_colour(&faded.ops), [0.5, 0.5, 1.0]),
        "{:?}",
        text_colour(&faded.ops)
    );
}

/// The Flate or DCT pixels of the first image XObject, as RGB.
fn first_image_rgb(pdf: &Document) -> Vec<[u8; 3]> {
    for o in pdf.objects.values() {
        if let Object::Stream(s) = o
            && s.dict.get(b"Subtype").ok().and_then(|n| n.as_name().ok()) == Some(b"Image")
        {
            if let Ok(img) = ::image::load_from_memory(&s.content) {
                return img.to_rgb8().pixels().map(|p| p.0).collect();
            }
            let raw = s
                .decompressed_content()
                .unwrap_or_else(|_| s.content.clone());
            return raw.chunks(3).map(|c| [c[0], c[1], c[2]]).collect();
        }
    }
    panic!("no image in the plot");
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1806_the_image_is_baked_with_the_same_shade() {
    // The 2 x 2 image holds red, green, blue and yellow; fade 50 leaves red as (255, 128, 128).
    let p = plot("imfade", P2, |e| e.set_fade(50));
    let px = first_image_rgb(&p.pdf);
    assert!(
        px.iter()
            .any(|q| q[0] == 255 && (127..=128).contains(&q[1]) && (127..=128).contains(&q[2])),
        "{px:?}"
    );
    assert!(!px.contains(&[255, 0, 0]), "{px:?}");
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1806_what_is_drawn_leaves_the_content_note_and_keeps_the_layer_note() {
    let p = plot("notes", P2, |_| {});
    assert!(!has_note(&p, CONTENT2), "{:?}", p.notes);
    assert!(
        has_note(&p, "underlay-layers-not-applied underlay-page-002.pdf"),
        "{:?}",
        p.notes
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1806_with_texts_or_fills_off_the_note_stays_for_that_part() {
    let no_text = plot_with("notext", P2, false, true, |_| {});
    assert!(has_note(&no_text, CONTENT2), "{:?}", no_text.notes);
    assert!(shown(&no_text.ops).is_empty());
    assert!(find_fill(&no_text.ops, [0.0, 0.0, 1.0]).is_some());
    let no_fill = plot_with("nofill", P2, true, false, |_| {});
    assert!(has_note(&no_fill, CONTENT2), "{:?}", no_fill.notes);
    assert!(find_fill(&no_fill.ops, [0.0, 0.0, 1.0]).is_none());
    assert_eq!(shown(&no_fill.ops), b"Plan");
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1806_an_even_odd_fill_keeps_its_hole() {
    let p = plot("hole", P3, |_| {});
    let f = find_fill(&p.ops, [0.8, 0.4, 0.0]).expect("the brown square");
    assert!(f.even_odd, "f*");
    assert_eq!(f.subpaths.len(), 2, "outer ring and the hole");
    let [x0, y0, x1, y1] = bbox(&f);
    assert!(
        near(x0, 55.0) && near(y0, 55.0) && near(x1, 95.0) && near(y1, 95.0),
        "{:?}",
        bbox(&f)
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1806_a_bezier_fill_is_cut_into_chords_and_a_fill_and_stroke_does_both() {
    let p = plot("curve", P3, |_| {});
    let c = find_fill(&p.ops, [0.2, 0.6, 0.2]).expect("the circle");
    assert!(c.subpaths[0].len() >= 40, "{}", c.subpaths[0].len());
    let [x0, _, x1, _] = bbox(&c);
    assert!(near(x0, 110.0) && near(x1, 140.0), "{:?}", bbox(&c));
    let y = find_fill(&p.ops, [1.0, 0.8, 0.0]).expect("the yellow rectangle");
    assert!(y.subpaths.len() == 1);
    let blue_stroke = p.ops.iter().any(|o| {
        o.operator == "RG"
            && nearc(
                [
                    real(&o.operands[0]),
                    real(&o.operands[1]),
                    real(&o.operands[2]),
                ],
                [0.0, 0.0, 1.0],
            )
    });
    assert!(blue_stroke, "its outline is stroked blue");
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1806_turned_text_and_a_turned_image_follow_the_page_transform() {
    let p = plot("turned", P3, |e| {
        e.insertion_point = Vector3::new(200.0, 50.0, 0.0);
        e.set_rotation_degrees(90.0);
    });
    assert_eq!(shown(&p.ops), b"Up");
    let tm = p.ops.iter().find(|o| o.operator == "Tm").expect("Tm");
    // The page text runs up (0, 1); the underlay turns it a quarter, so it runs left (-1, 0).
    let (a, b) = (real(&tm.operands[0]), real(&tm.operands[1]));
    assert!(a < -0.5 && b.abs() < 0.1, "{a} {b}");
    assert_eq!(
        p.ops.iter().filter(|o| o.operator == "Do").count(),
        1,
        "{:?}",
        p.notes
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1806_a_turned_image_is_placed_without_the_entity_turning_too() {
    let p = plot("turned-flat", P3, |_| {});
    assert_eq!(
        p.ops.iter().filter(|o| o.operator == "Do").count(),
        1,
        "{:?}",
        p.notes
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1806_a_shading_pattern_fill_is_drawn_beside_the_flat_ones() {
    // Pattern fills are drawn since #1742, so nothing of page 003 is left out.
    let p = plot("shading", P3, |_| {});
    assert!(!has_note(&p, CONTENT3), "{:?}", p.notes);
    // The flat fills still draw.
    assert!(find_fill(&p.ops, [0.8, 0.4, 0.0]).is_some());
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1806_a_rectangular_clip_cuts_a_fill_and_drops_text_outside_it() {
    // Page clip (30, 30) to (80, 80): the blue square (20..40) is cut to 30..40, the text at (50, 60)
    // stays, and nothing else of the page changes the fill.
    let p = plot("clip", P2, |e| {
        e.set_rectangular_clip(Vector2::new(30.0, 30.0), Vector2::new(80.0, 80.0))
    });
    let f = find_fill(&p.ops, [0.0, 0.0, 1.0]).expect("the cut square");
    let [x0, y0, x1, y1] = bbox(&f);
    assert!(
        near(x0, 80.0) && near(y0, 80.0) && near(x1, 90.0) && near(y1, 90.0),
        "{:?}",
        bbox(&f)
    );
    assert_eq!(shown(&p.ops), b"Plan");
    let q = plot("clip-text", P2, |e| {
        e.set_rectangular_clip(Vector2::new(0.0, 0.0), Vector2::new(45.0, 45.0))
    });
    assert!(shown(&q.ops).is_empty(), "the text starts outside the clip");
    assert!(find_fill(&q.ops, [0.0, 0.0, 1.0]).is_some());
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1806_an_inverted_clip_that_cuts_a_fill_leaves_it_out_and_says_so() {
    let mut e = None;
    let p = plot("inv", P2, |u| {
        u.set_rectangular_clip(Vector2::new(30.0, 30.0), Vector2::new(80.0, 80.0));
        u.clip_inverted = true;
        e = Some(());
    });
    let _ = e;
    assert!(find_fill(&p.ops, [0.0, 0.0, 1.0]).is_none());
    assert!(has_note(&p, CONTENT2), "{:?}", p.notes);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1806_the_fixture_dxf_for_page_003_names_it() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/attachments/underlays");
    let doc = acadrust::DxfReader::from_file(dir.join("underlay-pdf-fills-001.dxf"))
        .and_then(acadrust::DxfReader::read)
        .expect("the fixture reads");
    assert!(doc.entities().any(|e| matches!(e, EntityType::Underlay(_))));
    assert!(dir.join(P3).exists());
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1806_an_underlay_in_model_space_shows_its_fills_text_and_picture_through_a_viewport() {
    // The underlay sits at (-50, -50) in the model, so the page point (x, y) is the model point
    // (x - 50, y - 50) and the paper point (x + 160, y + 98).
    let p = plot_in("model", P2, true, true, true, |e| {
        e.insertion_point = Vector3::new(-50.0, -50.0, 0.0);
    });
    let f = find_fill(&p.ops, [0.0, 0.0, 1.0]).expect("the blue square through the window");
    let [x0, y0, x1, y1] = bbox(&f);
    assert!(
        near(x0, 180.0) && near(y0, 118.0) && near(x1, 200.0) && near(y1, 138.0),
        "{:?}",
        bbox(&f)
    );
    assert_eq!(shown(&p.ops), b"Plan");
    assert_eq!(p.ops.iter().filter(|o| o.operator == "Do").count(), 1);
    assert!(!has_note(&p, CONTENT2), "{:?}", p.notes);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1806_text_that_is_off_takes_no_room_from_the_fills() {
    // A blue square and 20,000 runs of text, the cap fills and text share. With texts off no run is
    // drawn, so the square still is.
    let mut content = String::from("0 0 1 rg 20 20 20 20 re f\n");
    for i in 0..20_000 {
        content.push_str(&format!(
            "BT /F1 3 Tf 1 0 0 1 {} {} Tm (a) Tj ET\n",
            i % 100,
            i / 100 % 100
        ));
    }
    let mut doc = Document::with_version("1.5");
    let pages = doc.new_object_id();
    let font = doc.add_object(
        dictionary! {"Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica"},
    );
    let contents = doc.add_object(Stream::new(dictionary! {}, content.into_bytes()));
    let page = doc.add_object(dictionary! {
        "Type" => "Page",
        "Parent" => pages,
        "MediaBox" => vec![0.into(), 0.into(), 100.into(), 100.into()],
        "Contents" => contents,
        "Resources" => dictionary! {"Font" => dictionary! {"F1" => font}},
    });
    doc.objects.insert(
        pages,
        Object::Dictionary(
            dictionary! {"Type" => "Pages", "Kids" => vec![page.into()], "Count" => 1},
        ),
    );
    let catalog = doc.add_object(dictionary! {"Type" => "Catalog", "Pages" => pages});
    doc.trailer.set("Root", catalog);
    let dir = scratch("text-off-cap");
    doc.save(dir.join("crowd.pdf")).unwrap();
    let p = plot_dir(&dir, "crowd.pdf", false, true, false, |_| {});
    assert!(
        find_fill(&p.ops, [0.0, 0.0, 1.0]).is_some(),
        "the square is drawn: {:?}",
        p.notes
    );
    assert!(shown(&p.ops).is_empty());
    assert!(
        has_note(&p, "underlay-content-not-drawn crowd.pdf"),
        "{:?}",
        p.notes
    );
}
