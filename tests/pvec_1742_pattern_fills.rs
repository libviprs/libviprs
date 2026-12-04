//! Issue #1742: the shading and tiling pattern fills of a PDF underlay's page plot as flat fills,
//! bands of a gradient and repeats of a cell, through the same shade and clip as any other fill. The
//! fixture page 005 is written by tests/fixtures/attachments/generate.py: an axial shading (5..45 x
//! 55..95 pt, red to blue), a radial one (55..95 x 55..95, yellow at the centre to green 20 pt out
//! and beyond), a coloured tiling of 4 pt red squares at a 10 pt step (5..45 x 5..45) and an
//! uncoloured tiling of diagonals painted teal (55..95 x 5..45). The underlay sits at (50, 50) mm on
//! an A3 sheet at scale 1, so a page point (x, y) is the sheet point (50 + x, 50 + y) mm. The caps
//! are checked on pages written here. Needs --features pvec-convert.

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
use lopdf::{Document, Object};

const SHEET: &str = "Sheet A";
const PT_PER_MM: f64 = 72.0 / 25.4;

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("libviprs-1742-fills-{tag}-{}", std::process::id()));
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
    }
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

fn has_note(p: &Plotted, n: &str) -> bool {
    p.notes.iter().any(|x| x == n)
}

const P5: &str = "underlay-page-005.pdf";
const NOTE5: &str = "underlay-content-not-drawn underlay-page-005.pdf";

fn plot(tag: &str, fills: bool, set: impl FnOnce(&mut Underlay)) -> Plotted {
    let dir = scratch(tag);
    let fixtures =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/attachments/underlays");
    fs::copy(fixtures.join(P5), dir.join(P5)).unwrap();
    plot_dir(&dir, P5, true, fills, false, set)
}

/// A one page PDF, 100 x 100 pt, that runs `content` with these `/Pattern` objects as 5 0 R onward,
/// named `/P0`, `/P1` and so on.
fn write_page(content: &str, patterns: &[String]) -> Vec<u8> {
    let names: String = (0..patterns.len())
        .map(|i| format!("/P{i} {} 0 R ", i + 5))
        .collect();
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_owned(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_owned(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
             /Resources << /Shading << {names}>> /Pattern << {names}>> /ExtGState << /Mask << /SMask << /S /Alpha >> >> >> >> >>"
        ),
        format!(
            "<< /Length {} >>\nstream\n{content}\nendstream",
            content.len()
        ),
    ];
    objects.extend_from_slice(patterns);
    let mut out = String::from("%PDF-1.5\n");
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(out.len());
        out += &format!("{} 0 obj\n{o}\nendobj\n", i + 1);
    }
    let xref = out.len();
    out += &format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1);
    for off in offsets {
        out += &format!("{off:010} 00000 n \n");
    }
    out += &format!(
        "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
        objects.len() + 1
    );
    out.into_bytes()
}

/// A coloured tiling at `step` whose cell is a red square of half the step.
fn dots(step: f64) -> String {
    let cell = format!("1 0 0 rg 0 0 {h} {h} re f", h = step / 2.0);
    format!(
        "<< /Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 {step} {step}] \
         /XStep {step} /YStep {step} /Resources << >> /Length {} >>\nstream\n{cell}\nendstream",
        cell.len()
    )
}

fn plot_page(tag: &str, content: &str, patterns: &[String]) -> Plotted {
    let dir = scratch(tag);
    fs::write(dir.join("page.pdf"), write_page(content, patterns)).unwrap();
    plot_dir(&dir, "page.pdf", true, true, false, |_| {})
}

const NOTE: &str = "underlay-content-not-drawn page.pdf";
const RED: [f64; 3] = [1.0, 0.0, 0.0];

/// The fills inside the page box `[x0, y0, x1, y1]`, given in page points.
fn within(ops: &[Operation], [x0, y0, x1, y1]: [f64; 4]) -> Vec<Fill> {
    fills(ops)
        .into_iter()
        .filter(|f| {
            let b = bbox(f);
            b[0] >= 50.0 + x0 - 0.1
                && b[1] >= 50.0 + y0 - 0.1
                && b[2] <= 50.0 + x1 + 0.1
                && b[3] <= 50.0 + y1 + 0.1
        })
        .collect()
}

fn count(ops: &[Operation], colour: [f64; 3]) -> usize {
    fills(ops)
        .iter()
        .filter(|f| nearc(f.colour, colour))
        .count()
}

const AXIAL: [f64; 4] = [5.0, 55.0, 45.0, 95.0];
const RADIAL: [f64; 4] = [55.0, 55.0, 95.0, 95.0];
const DOTS: [f64; 4] = [5.0, 5.0, 45.0, 45.0];
const HATCH: [f64; 4] = [55.0, 5.0, 95.0, 45.0];
const TEAL: [f64; 3] = [0.0, 0.6, 0.6];

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_an_axial_shading_plots_as_bands_across_its_axis() {
    let p = plot("axial", true, |_| {});
    let mut bands = within(&p.ops, AXIAL);
    assert!((32..=64).contains(&bands.len()), "{}", bands.len());
    bands.sort_by(|a, b| bbox(a)[0].total_cmp(&bbox(b)[0]));
    let (first, last) = (&bands[0], &bands[bands.len() - 1]);
    assert!(
        first.colour[0] > 0.95 && first.colour[2] < 0.05,
        "{:?}",
        first.colour
    );
    assert!(
        last.colour[2] > 0.95 && last.colour[0] < 0.05,
        "{:?}",
        last.colour
    );
    assert!(near(bbox(first)[0], 55.0) && near(bbox(last)[2], 95.0));
    for w in bands.windows(2) {
        assert!(near(bbox(&w[0])[2], bbox(&w[1])[0]), "the bands meet");
        assert!(w[0].colour[0] > w[1].colour[0]);
    }
    assert!(!has_note(&p, NOTE5), "{:?}", p.notes);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_a_radial_shading_plots_as_rings() {
    let p = plot("radial", true, |_| {});
    let rings = within(&p.ops, RADIAL);
    assert!((16..=64).contains(&rings.len()), "{}", rings.len());
    // Yellow in the middle, and the extended green out to the corners.
    let middle = rings
        .iter()
        .min_by(|a, b| (bbox(a)[2] - bbox(a)[0]).total_cmp(&(bbox(b)[2] - bbox(b)[0])))
        .unwrap();
    assert!(
        middle.colour[0] > 0.9 && middle.colour[1] > 0.9,
        "{:?}",
        middle.colour
    );
    assert!(
        rings
            .iter()
            .any(|f| nearc(f.colour, [0.0, 0.4, 0.0]) && near(bbox(f)[0], 105.0))
    );
    assert!(rings.iter().all(|f| f.even_odd));
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_a_coloured_tiling_repeats_its_cell_over_the_fill() {
    let p = plot("dots", true, |_| {});
    let red = within(&p.ops, DOTS);
    assert_eq!(red.len(), 25);
    assert!(red.iter().all(|f| nearc(f.colour, RED)));
    // A whole square: the cell at (10, 10) puts one at page (12..16, 12..16).
    assert!(red.iter().any(|f| {
        let b = bbox(f);
        near(b[0], 62.0) && near(b[1], 62.0) && near(b[2], 66.0) && near(b[3], 66.0)
    }));
    // A cut one: the cell at (0, 0) shows only (5..6, 5..6) of its square.
    assert!(red.iter().any(|f| {
        let b = bbox(f);
        near(b[0], 55.0) && near(b[1], 55.0) && near(b[2], 56.0) && near(b[3], 56.0)
    }));
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_an_uncoloured_tiling_plots_its_strokes_in_the_colour_of_the_fill() {
    let p = plot("hatch", true, |_| {});
    let teal = within(&p.ops, HATCH);
    assert!(teal.len() >= 25, "{}", teal.len());
    assert!(teal.iter().all(|f| nearc(f.colour, TEAL)));
    assert!(
        teal.iter().all(|f| bbox(f)[2] - bbox(f)[0] < 10.0),
        "no flat stand-in over the whole fill"
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_pattern_fills_follow_fade() {
    let p = plot("fade", true, |e| e.set_fade(50));
    let dots = within(&p.ops, DOTS);
    assert_eq!(dots.len(), 25);
    assert!(dots.iter().all(|f| nearc(f.colour, [1.0, 0.5, 0.5])));
    assert!(
        within(&p.ops, HATCH)
            .iter()
            .all(|f| nearc(f.colour, [0.5, 0.8, 0.8]))
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_a_rectangular_clip_cuts_pattern_fills() {
    // The clip keeps page (0, 0) to (25, 100): the left half of the axial fill and of the dots.
    let p = plot("clip", true, |e| {
        e.set_rectangular_clip(Vector2::new(0.0, 0.0), Vector2::new(25.0, 100.0))
    });
    let all = fills(&p.ops);
    assert!(
        all.iter().all(|f| bbox(f)[2] <= 75.1),
        "nothing past the clip"
    );
    let bands = within(&p.ops, [5.0, 55.0, 25.0, 95.0]);
    assert!(bands.len() >= 16, "{}", bands.len());
    assert!(bands.iter().all(|f| f.colour[0] > 0.4));
    assert_eq!(within(&p.ops, [5.0, 5.0, 25.0, 45.0]).len(), 15);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_with_fills_off_pattern_fills_are_left_out_and_say_so() {
    let p = plot("off", false, |_| {});
    assert!(fills(&p.ops).is_empty());
    assert!(has_note(&p, NOTE5), "{:?}", p.notes);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_a_soft_masked_pattern_fill_stays_a_note() {
    let p = plot_page(
        "masked",
        "/Mask gs /Pattern cs /P0 scn 0 0 40 40 re f",
        &[dots(10.0)],
    );
    assert_eq!(count(&p.ops, RED), 0);
    assert!(has_note(&p, NOTE), "{:?}", p.notes);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_a_black_to_white_shading_is_capped_at_64_bands() {
    let ramp = "<< /PatternType 2 /Shading << /ShadingType 2 /ColorSpace /DeviceGray \
                /Coords [0 0 100 0] /Function << /FunctionType 2 /Domain [0 1] /C0 [0] /C1 [1] /N 1 >> >> >>";
    let p = plot_page(
        "bands",
        "/Pattern cs /P0 scn 0 0 100 50 re f",
        &[ramp.to_owned()],
    );
    assert_eq!(within(&p.ops, [0.0, 0.0, 100.0, 50.0]).len(), 64);
    assert!(!has_note(&p, NOTE), "{:?}", p.notes);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_a_tiling_fill_is_capped_at_4096_tiles() {
    // 64 x 64 cells of 1 pt, and one column more.
    let at = plot_page("cap", "/Pattern cs /P0 scn 0 0 64 64 re f", &[dots(1.0)]);
    assert_eq!(count(&at.ops, RED), 4096);
    assert!(!has_note(&at, NOTE), "{:?}", at.notes);
    let over = plot_page(
        "over",
        "/Pattern cs /P0 scn 0 0 65 64 re f 0 0 1 rg 70 70 10 10 re f",
        &[dots(1.0)],
    );
    assert_eq!(count(&over.ops, RED), 0);
    assert_eq!(count(&over.ops, [0.0, 0.0, 0.0]), 0, "no flat stand-in");
    assert_eq!(
        count(&over.ops, [0.0, 0.0, 1.0]),
        1,
        "the flat fill still draws"
    );
    assert!(has_note(&over, NOTE), "{:?}", over.notes);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_pattern_fills_count_against_the_20000_cap() {
    // Five fills of 4096 tiles are 20480: four fit, the fifth does not.
    let content = "/Pattern cs /P0 scn 0 0 64 64 re f ".repeat(5);
    let p = plot_page("shared", &content, &[dots(1.0)]);
    assert_eq!(count(&p.ops, RED), 4 * 4096);
    assert!(has_note(&p, NOTE), "{:?}", p.notes);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_a_mesh_shading_pattern_says_it_is_not_drawn() {
    let mesh = "<< /PatternType 2 /Shading << /ShadingType 1 /ColorSpace /DeviceRGB \
                /Function << /FunctionType 2 /Domain [0 1] /C0 [0 0 0] /C1 [1 1 1] /N 1 >> >> >>";
    let p = plot_page(
        "mesh",
        "/Pattern cs /P0 scn 0 0 40 40 re f",
        &[mesh.to_owned()],
    );
    assert!(has_note(&p, NOTE), "{:?}", p.notes);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_a_shading_painted_with_sh_says_it_is_not_drawn() {
    let ramp = "<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 50 0] \
                /Function << /FunctionType 2 /Domain [0 1] /C0 [1 0 0] /C1 [0 0 1] /N 1 >> >>";
    let p = plot_page(
        "sh",
        "q 10 10 40 40 re W n /P0 sh Q 0 0 1 rg 70 70 10 10 re f",
        &[ramp.to_owned()],
    );
    assert!(has_note(&p, NOTE), "{:?}", p.notes);
    assert_eq!(
        count(&p.ops, [0.0, 0.0, 1.0]),
        1,
        "the flat fill still draws"
    );
}

/// A tiling whose cell shows text, which the reader does not read.
fn lettered() -> String {
    let cell = "BT 0 0 Td (a) Tj ET";
    format!(
        "<< /Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 10 10] \
         /XStep 10 /YStep 10 /Resources << >> /Length {} >>\nstream\n{cell}\nendstream",
        cell.len()
    )
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_a_fill_with_a_pattern_that_is_not_read_is_left_out() {
    let mesh = "<< /PatternType 2 /Shading << /ShadingType 1 /ColorSpace /DeviceRGB \
                /Function << /FunctionType 2 /Domain [0 1] /C0 [0 0 0] /C1 [1 1 1] /N 1 >> >> >>";
    for (tag, pattern) in [
        ("unread-mesh", mesh.to_owned()),
        ("unread-cell", lettered()),
    ] {
        let p = plot_page(
            tag,
            "/Pattern cs /P0 scn 0 0 40 40 re f 0 0 1 rg 70 70 10 10 re f",
            &[pattern],
        );
        assert_eq!(count(&p.ops, [0.0, 0.0, 0.0]), 0, "{tag}: no flat stand-in");
        assert_eq!(
            count(&p.ops, [0.0, 0.0, 1.0]),
            1,
            "{tag}: the flat fill draws"
        );
        assert!(has_note(&p, NOTE), "{tag}: {:?}", p.notes);
    }
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_a_path_filled_with_an_unread_pattern_keeps_its_stroke() {
    let p = plot_page(
        "unread-stroked",
        "/Pattern cs /P0 scn 1 0 0 RG 0 0 40 40 re B",
        &[lettered()],
    );
    assert!(fills(&p.ops).is_empty());
    assert!(
        p.ops.iter().any(|o| o.operator == "S"),
        "the outline is stroked"
    );
    assert!(has_note(&p, NOTE), "{:?}", p.notes);
}
