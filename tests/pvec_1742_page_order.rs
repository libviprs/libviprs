//! Issue #1742: an underlay's page plots in the order it paints, its fills have no edge, and its
//! shading fills share a budget of bands, with rings only as fine as their size on the page needs.
//! The fixture page 006 is written by tests/fixtures/attachments/generate.py. The underlay sits at
//! (50, 50) mm on an A3 sheet at scale 1, so a page point (x, y) is the sheet point (50 + x, 50 + y)
//! mm. Needs --features pvec-convert.

#![cfg(feature = "pvec-convert")]

use std::fs;
use std::path::{Path, PathBuf};

use acadrust::entities::{Line, Underlay, UnderlayDefinition, UnderlayType};
use acadrust::objects::ObjectType;
use acadrust::plot_style::PlotStyleTable;
use acadrust::types::{Color, Vector3};
use acadrust::{CadDocument, DwgWriter, EntityType};
use libviprs::cad::CadSource;
use libviprs::pvec::dwg_acadrust::AcadrustProvider;
use libviprs::pvec::{SourceUnit, ViewProfile};
use libviprs::pvec_convert::PdfPlot;
use lopdf::content::Operation;
use lopdf::{Document, Object};

const SHEET: &str = "Sheet A";

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("libviprs-1742-order-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

/// How a page is plotted.
#[derive(Default, Clone, Copy)]
struct How {
    /// The underlay is in model space, seen through a viewport.
    model: bool,
    /// A line of the drawing across the page before the underlay and one after it.
    lines: bool,
    /// No plot style table: the plot is monochrome.
    mono: bool,
    /// An STB as the plot style table, which applies nothing.
    stb: bool,
}

const BEFORE: Color = Color::Rgb {
    r: 255,
    g: 128,
    b: 0,
};
const AFTER: Color = Color::Rgb {
    r: 0,
    g: 128,
    b: 255,
};

fn drawing(file: &str, how: How) -> Vec<u8> {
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
    let line = |y: f64, colour: Color| {
        let mut l = Line::from_points(Vector3::new(40.0, y, 0.0), Vector3::new(160.0, y, 0.0));
        l.common.color = colour;
        EntityType::Line(l)
    };
    let mut entities = vec![EntityType::Underlay(e)];
    if how.lines {
        entities.insert(0, line(70.0, BEFORE));
        entities.push(line(90.0, AFTER));
    }
    for entity in entities {
        if how.model {
            doc.add_entity(entity).expect("entity");
        } else {
            doc.add_entity_to_layout(entity, SHEET).expect("entity");
        }
    }
    if how.model {
        // A window 200 by 150 mm centred at (210, 148) onto the model around (100, 100) at 1 : 1.
        let mut v = acadrust::entities::Viewport::new();
        v.id = 2;
        v.center = Vector3::new(210.0, 148.0, 0.0);
        v.width = 200.0;
        v.height = 150.0;
        v.view_center = Vector3::new(100.0, 100.0, 0.0);
        v.view_height = 150.0;
        doc.add_entity_to_layout(EntityType::Viewport(Box::new(v)), SHEET)
            .expect("viewport");
    }
    DwgWriter::write_to_vec(&doc).expect("write")
}

struct Plotted {
    notes: Vec<String>,
    ops: Vec<Operation>,
}

/// Plots page file `page`, already in `dir`.
fn plot_dir(dir: &Path, page: &str, how: How) -> Plotted {
    let bytes = drawing(page, how);
    let dest = dir.join("out.pdf");
    let mut plot = PdfPlot::new(CadSource::Bytes(&bytes), &dest)
        .unit(SourceUnit::Millimeters)
        .view_profile(ViewProfile::print_profile(SHEET))
        .layouts([SHEET])
        .underlays(dir)
        .texts(true)
        .fills(true);
    if how.stb {
        let mut table = PlotStyleTable::identity("own.stb");
        table.is_stb = true;
        plot = plot.plot_style_table(table);
    } else if !how.mono {
        plot = plot.plot_style_table(PlotStyleTable::identity("own.ctb"));
    }
    let out = plot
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

const P6: &str = "underlay-page-006.pdf";

fn plot_fixture(tag: &str, how: How) -> Plotted {
    let dir = scratch(tag);
    let fixtures =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/attachments/underlays");
    fs::copy(fixtures.join(P6), dir.join(P6)).unwrap();
    plot_dir(&dir, P6, how)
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

fn plot_page(tag: &str, content: &str, patterns: &[String], how: How) -> Plotted {
    let dir = scratch(tag);
    fs::write(dir.join("page.pdf"), write_page(content, patterns)).unwrap();
    plot_dir(&dir, "page.pdf", how)
}

const NOTE: &str = "underlay-content-not-drawn page.pdf";

fn has_note(p: &Plotted) -> bool {
    p.notes.iter().any(|x| x == NOTE)
}

fn real(o: &Object) -> f64 {
    o.as_float()
        .map(f64::from)
        .unwrap_or_else(|_| o.as_i64().unwrap() as f64)
}

/// One thing the plotted page paints, with its colour as bytes.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Paint {
    Fill([u8; 3]),
    Stroke([u8; 3]),
    Text,
    Picture,
}

use Paint::{Fill, Picture, Stroke, Text};

/// What the page paints, in order, each with the points of its subpaths (a repeated closing point
/// left off). The shows of one run of text are one entry.
fn painted(ops: &[Operation]) -> Vec<(Paint, Vec<Vec<[f64; 2]>>)> {
    let (mut fill, mut stroke) = ([0u8; 3], [0u8; 3]);
    let mut subs: Vec<Vec<[f64; 2]>> = Vec::new();
    let mut out: Vec<(Paint, Vec<Vec<[f64; 2]>>)> = Vec::new();
    for o in ops {
        let byte = |i: usize| (real(&o.operands[i]) * 255.0).round() as u8;
        let pt = |i: usize| [real(&o.operands[i]), real(&o.operands[i + 1])];
        let take = |subs: &mut Vec<Vec<[f64; 2]>>| {
            let mut taken = std::mem::take(subs);
            for s in &mut taken {
                if s.len() > 1 && s.first() == s.last() {
                    s.pop();
                }
            }
            taken
        };
        match o.operator.as_str() {
            "rg" => fill = [byte(0), byte(1), byte(2)],
            "g" => fill = [byte(0); 3],
            "RG" => stroke = [byte(0), byte(1), byte(2)],
            "G" => stroke = [byte(0); 3],
            "m" => subs.push(vec![pt(0)]),
            "l" => subs.last_mut().unwrap().push(pt(0)),
            "c" => subs.last_mut().unwrap().push(pt(4)),
            "f" | "F" | "f*" => out.push((Fill(fill), take(&mut subs))),
            "S" | "s" => out.push((Stroke(stroke), take(&mut subs))),
            "n" => subs.clear(),
            "Tj" | "TJ" if out.last().is_none_or(|l| l.0 != Text) => out.push((Text, Vec::new())),
            "Do" => out.push((Picture, Vec::new())),
            _ => {}
        }
    }
    out
}

fn order(p: &Plotted) -> Vec<Paint> {
    painted(&p.ops).into_iter().map(|(k, _)| k).collect()
}

const BLUE: [u8; 3] = [0, 0, 255];

/// Page 006 as it paints.
const PAGE: [Paint; 10] = [
    Fill(BLUE),
    Fill([0, 255, 0]),
    Stroke([255, 0, 0]),
    Picture,
    Fill([255, 255, 255]),
    Text,
    Fill([255, 0, 255]),
    Stroke([102, 0, 0]),
    Stroke([0, 255, 255]),
    Fill([255, 255, 0]),
];

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_a_page_plots_in_the_order_it_paints() {
    let p = plot_fixture("sheet", How::default());
    assert_eq!(order(&p), PAGE);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_a_page_seen_through_a_viewport_plots_in_the_order_it_paints() {
    let p = plot_fixture(
        "model",
        How {
            model: true,
            ..How::default()
        },
    );
    assert_eq!(order(&p), PAGE);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_an_underlay_keeps_its_place_among_the_drawing_s_entities() {
    for model in [false, true] {
        let how = How {
            model,
            lines: true,
            ..How::default()
        };
        let p = plot_page("place", "0 0 1 rg 10 10 60 60 re f", &[], how);
        assert_eq!(
            order(&p),
            [Stroke([255, 128, 0]), Fill(BLUE), Stroke([0, 128, 255])],
            "model {model}"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_a_fill_of_the_page_has_no_edge() {
    let p = plot_page("edge", "0 0 1 rg 10 10 60 60 re f", &[], How::default());
    assert_eq!(order(&p), [Fill(BLUE)]);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_a_monochrome_plot_fills_the_page_black_with_no_edge() {
    let how = How {
        mono: true,
        ..How::default()
    };
    let p = plot_page("mono", "0 0 1 rg 10 10 60 60 re f", &[], how);
    assert_eq!(order(&p), [Fill([0, 0, 0])]);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_a_plot_with_an_stb_keeps_the_colour_of_a_page_fill() {
    // An STB applies nothing and leaves the plot in colour, so a fill of the page keeps its own
    // colour, as a stroke of the page does.
    let how = How {
        stb: true,
        ..How::default()
    };
    let p = plot_page("stb", "0 0 1 rg 1 0 0 RG 10 10 60 60 re B", &[], how);
    assert_eq!(order(&p), [Fill(BLUE), Stroke([255, 0, 0])]);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_strokes_past_the_cap_of_an_underlay_say_they_are_not_drawn() {
    // One stroke more than the 100,000 an underlay adds to a sheet.
    let content = "0 0 m 1 1 l S ".repeat(100_001);
    let p = plot_page("cap", &content, &[], How::default());
    let strokes = order(&p).iter().filter(|k| matches!(k, Stroke(_))).count();
    assert_eq!(strokes, 100_000);
    assert!(has_note(&p), "{:?}", p.notes);
}

/// A shading pattern from black to white of `kind` over `coords`.
fn ramp(kind: u8, coords: &str, from: f64, to: f64) -> String {
    format!(
        "<< /PatternType 2 /Shading << /ShadingType {kind} /ColorSpace /DeviceGray \
         /Coords [{coords}] /Function << /FunctionType 2 /Domain [0 1] /C0 [{from}] /C1 [{to}] /N 1 >> >> >>"
    )
}

/// The page's fills that are not blue, and its blue ones.
fn fills_and_blue(p: &Plotted) -> (usize, usize) {
    let all = order(p);
    let blue = all.iter().filter(|k| **k == Fill(BLUE)).count();
    let fills = all.iter().filter(|k| matches!(k, Fill(_))).count();
    (fills - blue, blue)
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_the_shading_fills_of_a_page_share_4096_bands() {
    let strips = |n: usize| {
        let mut content = String::from("/Pattern cs /P0 scn ");
        for y in 0..n {
            content.push_str(&format!("0 {y} 1 1 re f "));
        }
        content + "0 0 1 rg 70 70 10 10 re f"
    };
    let axial = [ramp(2, "0 0 1 0", 0.0, 1.0)];
    // 64 fills of 64 bands.
    let at = plot_page("budget", &strips(64), &axial, How::default());
    assert_eq!(fills_and_blue(&at), (4096, 1));
    assert!(!has_note(&at), "{:?}", at.notes);
    let over = plot_page("over", &strips(66), &axial, How::default());
    assert_eq!(fills_and_blue(&over), (4096, 1), "flat fills still draw");
    assert!(has_note(&over), "{:?}", over.notes);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_radial_shading_fills_share_the_4096_bands() {
    let content = format!("/Pattern cs /P0 scn {}", "0 0 100 100 re f ".repeat(65));
    let p = plot_page(
        "radial-budget",
        &content,
        &[ramp(3, "50 50 0 50 50 40", 0.0, 1.0)],
        How::default(),
    );
    assert_eq!(fills_and_blue(&p), (4096, 0));
    assert!(has_note(&p), "{:?}", p.notes);
}

/// The most points of a subpath among the fills of a radial shading of radius `r` page points.
fn ring_sides(tag: &str, r: u32) -> usize {
    let p = plot_page(
        tag,
        "/Pattern cs /P0 scn 0 0 100 100 re f",
        &[ramp(3, &format!("50 50 0 50 50 {r}"), 0.0, 1.0)],
        How::default(),
    );
    assert!(!has_note(&p), "{:?}", p.notes);
    painted(&p.ops)
        .iter()
        .filter(|(k, _)| matches!(k, Fill(_)))
        .flat_map(|(_, subs)| subs.iter().map(Vec::len))
        .max()
        .expect("rings")
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_a_ring_has_as_many_sides_as_its_size_on_the_page_needs() {
    let small = ring_sides("small", 2);
    assert!((8..=24).contains(&small), "{small}");
    assert_eq!(ring_sides("large", 50), 64);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_a_radial_shading_between_close_colours_takes_few_bands() {
    let p = plot_page(
        "close",
        "/Pattern cs /P0 scn 0 0 100 100 re f",
        &[ramp(3, "50 50 0 50 50 40", 0.2, 0.28)],
        How::default(),
    );
    let n = fills_and_blue(&p).0;
    assert!((1..=6).contains(&n), "{n}");
}
