//! Issue #1750: an entity with a hyperlink becomes a link in the PDF, as AutoCAD's PDF export makes
//! it. The URL is the entity's `PE_URL` extended data; the plot writes one `/Link` annotation with a
//! `/URI` action for each entity on a page, over the page box of what is drawn (cut to the viewport
//! when the entity is seen through one). Only `http`, `https` and `mailto` links are kept; a relative one
//! is joined to HYPERLINKBASE only when that is `http` or `https`, and everything else is refused with
//! a note. A URI is at most 2048 bytes, a page has at most 10,000 links, and `hyperlinks(false)`
//! writes none.
//!
//! Every drawing is written in memory with acadrust. Needs `--features pvec-convert`.

#![cfg(feature = "pvec-convert")]

use std::fs;
use std::path::PathBuf;

use acadrust::entities::{Line, Viewport};
use acadrust::objects::ObjectType;
use acadrust::tables::AppId;
use acadrust::types::{Color, LineWeight, Vector3};
use acadrust::xdata::{ExtendedDataRecord, XDataValue};
use acadrust::{CadDocument, DwgWriter, EntityType};
use libviprs::cad::CadSource;
use libviprs::pvec::SourceUnit;
use libviprs::pvec::ViewProfile;
use libviprs::pvec::dwg_acadrust::AcadrustProvider;
use libviprs::pvec_convert::{PdfPlot, PdfPlotOutput};
use lopdf::{Document, Object};

const SHEET: &str = "Sheet A";
const PT_PER_MM: f64 = 72.0 / 25.4;

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("libviprs-1750-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

/// A drawing with one A3 paper layout (millimetres, 1 : 1), the application name registered and a
/// HYPERLINKBASE if one is given.
fn drawing(base: &str) -> CadDocument {
    let mut doc = CadDocument::new();
    let mut app = AppId::new("PE_URL");
    app.handle = doc.allocate_handle();
    doc.app_ids.add(app).unwrap();
    doc.header.hyperlink_base = base.to_string();
    doc.summary_info.hyperlink_base = base.to_string();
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
    doc
}

/// A line from (x0, y0) to (x1, y1) carrying the hyperlink `url` (and its description) as the
/// AutoCAD command that attaches one writes it: the URL, then the description between braces.
fn linked(x0: f64, y0: f64, x1: f64, y1: f64, url: &str, description: &str) -> EntityType {
    let mut line = Line::from_coords(x0, y0, 0.0, x1, y1, 0.0);
    line.common.color = Color::Index(7);
    line.common.line_weight = LineWeight::Value(25);
    let mut record = ExtendedDataRecord::new("PE_URL");
    record.add_value(XDataValue::String(url.into()));
    record.add_value(XDataValue::ControlString("{".into()));
    record.add_value(XDataValue::String(description.into()));
    record.add_value(XDataValue::ControlString("}".into()));
    line.common.extended_data.add_record(record);
    EntityType::Line(line)
}

fn plain(x0: f64, y0: f64, x1: f64, y1: f64) -> EntityType {
    EntityType::Line(Line::from_coords(x0, y0, 0.0, x1, y1, 0.0))
}

fn plot_with(
    doc: CadDocument,
    paper: Vec<EntityType>,
    tag: &str,
    configure: impl FnOnce(PdfPlot<'_>) -> PdfPlot<'_>,
) -> (PathBuf, PdfPlotOutput) {
    let mut doc = doc;
    for e in paper {
        doc.add_entity_to_layout(e, SHEET).expect("an entity");
    }
    let bytes = DwgWriter::write_to_vec(&doc).expect("write");
    let dir = scratch(tag);
    let dest = dir.join("out.pdf");
    let plot = PdfPlot::new(CadSource::Bytes(&bytes), &dest)
        .unit(SourceUnit::Millimeters)
        .view_profile(ViewProfile::print_profile(SHEET))
        .layouts([SHEET])
        .texts(true)
        .fills(true);
    let out = configure(plot)
        .convert_with::<AcadrustProvider>()
        .unwrap_or_else(|e| panic!("the sheet plots: {e:?}"));
    (dest, out)
}

/// The page's link annotations: rectangle in millimetres and the URI, in page order.
fn links(pdf: &PathBuf) -> Vec<([f64; 4], String)> {
    let doc = Document::load(pdf).unwrap();
    let page = doc.get_pages()[&1];
    let dict = doc.get_dictionary(page).unwrap();
    let Ok(annots) = dict
        .get(b"Annots")
        .and_then(|a| doc.dereference(a))
        .map(|(_, o)| o.clone())
    else {
        return Vec::new();
    };
    let real = |o: &Object| {
        o.as_float()
            .map(f64::from)
            .unwrap_or_else(|_| o.as_i64().unwrap() as f64)
    };
    annots
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            let (_, a) = doc.dereference(r).unwrap();
            let a = a.as_dict().unwrap();
            assert_eq!(a.get(b"Subtype").unwrap().as_name().unwrap(), b"Link");
            let rect: Vec<f64> = a
                .get(b"Rect")
                .unwrap()
                .as_array()
                .unwrap()
                .iter()
                .map(|v| real(v) / PT_PER_MM)
                .collect();
            let action = a.get(b"A").unwrap().as_dict().unwrap();
            assert_eq!(action.get(b"S").unwrap().as_name().unwrap(), b"URI");
            let uri =
                String::from_utf8(action.get(b"URI").unwrap().as_str().unwrap().to_vec()).unwrap();
            ([rect[0], rect[1], rect[2], rect[3]], uri)
        })
        .collect()
}

fn near(a: f64, b: f64) -> bool {
    (a - b).abs() < 0.5
}

fn refused(notes: &[String]) -> Vec<&str> {
    notes
        .iter()
        .filter(|n| n.starts_with("hyperlink"))
        .map(String::as_str)
        .collect()
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1750_pe_url_becomes_link_annotation() {
    let (pdf, out) = plot_with(
        drawing(""),
        vec![
            linked(
                100.0,
                100.0,
                150.0,
                100.0,
                "https://example.com/spec?a=1",
                "The spec",
            ),
            linked(200.0, 50.0, 200.0, 120.0, "mailto:plans@example.com", ""),
            plain(10.0, 10.0, 60.0, 10.0),
        ],
        "basic",
        |p| p,
    );
    let l = links(&pdf);
    assert_eq!(
        l.len(),
        2,
        "one link a linked entity, none for the plain line: {l:?}"
    );
    assert_eq!(l[0].1, "https://example.com/spec?a=1");
    // The page box of the line: x 100 to 150 mm, and y at 100 mm (a thin line gets a little height).
    assert!(
        near(l[0].0[0], 100.0) && near(l[0].0[2], 150.0),
        "{:?}",
        l[0].0
    );
    assert!(
        l[0].0[1] <= 100.0 + 0.5 && l[0].0[3] >= 100.0 - 0.5,
        "{:?}",
        l[0].0
    );
    assert_eq!(l[1].1, "mailto:plans@example.com");
    assert!(
        near(l[1].0[1], 50.0) && near(l[1].0[3], 120.0),
        "{:?}",
        l[1].0
    );
    assert!(refused(&out.notes).is_empty(), "{:?}", out.notes);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1750_link_rect_cut_to_viewport() {
    // A window 200 by 150 mm centred at (210, 148) onto model space at 1 : 1 around the origin shows
    // model x from -100 to 100. A linked line from -50 to 500 is cut at the window's right edge.
    let mut v = Viewport::new();
    v.id = 2;
    v.center = Vector3::new(210.0, 148.0, 0.0);
    v.width = 200.0;
    v.height = 150.0;
    v.view_center = Vector3::new(0.0, 0.0, 0.0);
    v.view_height = 150.0;
    let mut doc = drawing("");
    doc.add_entity(linked(
        -50.0,
        0.0,
        500.0,
        0.0,
        "https://example.com/model",
        "",
    ))
    .unwrap();
    let (pdf, _) = plot_with(
        doc,
        vec![EntityType::Viewport(Box::new(v))],
        "viewport",
        |p| p,
    );
    let l = links(&pdf);
    assert_eq!(l.len(), 1, "{l:?}");
    // Paper x from 160 (model -50) to 310 (model 100), the window's right edge.
    assert!(
        near(l[0].0[0], 160.0) && near(l[0].0[2], 310.0),
        "{:?}",
        l[0].0
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1750_javascript_and_file_refused() {
    let (pdf, out) = plot_with(
        drawing(""),
        vec![
            linked(10.0, 100.0, 50.0, 100.0, "javascript:alert(1)", ""),
            linked(10.0, 110.0, 50.0, 110.0, "file:///etc/passwd", ""),
            linked(10.0, 120.0, 50.0, 120.0, "C:\\Plans\\a.pdf", ""),
            linked(10.0, 130.0, 50.0, 130.0, "ftp://example.com/a", ""),
            linked(10.0, 140.0, 50.0, 140.0, "plans/a.pdf", ""),
            linked(10.0, 150.0, 50.0, 150.0, "HTTP://Example.com/ok", ""),
            linked(10.0, 160.0, 50.0, 160.0, "bad\u{1}char", ""),
        ],
        "refused",
        |p| p,
    );
    let l = links(&pdf);
    assert_eq!(l.len(), 1, "only the http link: {l:?}");
    assert_eq!(l[0].1.to_ascii_lowercase(), "http://example.com/ok");
    assert_eq!(
        refused(&out.notes),
        [
            "hyperlink-refused javascript",
            "hyperlink-refused file",
            "hyperlink-refused relative",
            "hyperlink-refused ftp",
            "hyperlink-refused invalid",
        ],
        "{:?}",
        out.notes
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1750_hyperlinkbase_joined_only_for_http() {
    let paper = || {
        vec![
            linked(10.0, 100.0, 50.0, 100.0, "plan.pdf", ""),
            linked(10.0, 110.0, 50.0, 110.0, "/abs/p.pdf", ""),
            linked(10.0, 120.0, 50.0, 120.0, "https://other.example/x", ""),
        ]
    };
    let (pdf, out) = plot_with(
        drawing("https://example.com/docs/"),
        paper(),
        "base-http",
        |p| p,
    );
    let uris: Vec<String> = links(&pdf).into_iter().map(|(_, u)| u).collect();
    assert_eq!(
        uris,
        [
            "https://example.com/docs/plan.pdf",
            "https://example.com/abs/p.pdf",
            "https://other.example/x"
        ],
        "{:?}",
        out.notes
    );
    // A base that is not http leaves the relative links refused; the absolute one still goes.
    let (pdf, out) = plot_with(drawing("file:///srv/plans/"), paper(), "base-file", |p| p);
    let uris: Vec<String> = links(&pdf).into_iter().map(|(_, u)| u).collect();
    assert_eq!(uris, ["https://other.example/x"]);
    assert_eq!(
        refused(&out.notes),
        ["hyperlink-refused relative"],
        "{:?}",
        out.notes
    );
    // No base at all is the same.
    let (pdf, _) = plot_with(drawing(""), paper(), "base-none", |p| p);
    assert_eq!(links(&pdf).len(), 1);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1750_uri_over_2048_refused() {
    let at_limit = format!(
        "https://example.com/{}",
        "a".repeat(2048 - "https://example.com/".len())
    );
    let over = format!("{at_limit}a");
    assert_eq!((at_limit.len(), over.len()), (2048, 2049));
    let (pdf, out) = plot_with(
        drawing(""),
        vec![
            linked(10.0, 100.0, 50.0, 100.0, &at_limit, ""),
            linked(10.0, 110.0, 50.0, 110.0, &over, ""),
        ],
        "long",
        |p| p,
    );
    let l = links(&pdf);
    assert_eq!(l.len(), 1, "{}", l.len());
    assert_eq!(l[0].1, at_limit);
    assert_eq!(
        refused(&out.notes),
        ["hyperlink-refused too-long"],
        "{:?}",
        out.notes
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1750_links_capped_per_page() {
    // 10,001 linked entities: the first 10,000 in drawing order are links, and the plot says how many it left out.
    let many: Vec<EntityType> = (0..10_001)
        .map(|i| {
            let (x, y) = (f64::from(i % 400), f64::from(i / 400));
            linked(x, y, x + 0.5, y, &format!("https://example.com/{i}"), "")
        })
        .collect();
    let (pdf, out) = plot_with(drawing(""), many, "capped", |p| p);
    let l = links(&pdf);
    assert_eq!(l.len(), 10_000);
    assert_eq!(l[0].1, "https://example.com/0");
    assert_eq!(l[9_999].1, "https://example.com/9999");
    assert_eq!(
        refused(&out.notes),
        ["hyperlinks-capped 1"],
        "{:?}",
        out.notes
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1750_hyperlinks_false_writes_none() {
    let (pdf, out) = plot_with(
        drawing(""),
        vec![linked(
            100.0,
            100.0,
            150.0,
            100.0,
            "https://example.com/spec",
            "",
        )],
        "off",
        |p| p.hyperlinks(false),
    );
    assert!(links(&pdf).is_empty());
    assert!(refused(&out.notes).is_empty());
    // And with it on (the default) the same drawing has its link.
    let (pdf, _) = plot_with(
        drawing(""),
        vec![linked(
            100.0,
            100.0,
            150.0,
            100.0,
            "https://example.com/spec",
            "",
        )],
        "on",
        |p| p.hyperlinks(true),
    );
    assert_eq!(links(&pdf).len(), 1);
}
