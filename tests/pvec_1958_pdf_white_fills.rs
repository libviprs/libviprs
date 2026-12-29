#![cfg(feature = "pvec-write")]

use libviprs::pvec::pdf_page_to_pvec;
use libviprs::pvec::pdf_vector::{PdfVectorLimits, extract_page_paths_from_bytes};
use lopdf::{Dictionary, Document, Object, Stream, dictionary};
use pvec_facade::PvecReader;
use pvec_facade::components::{
    Fill, FillPaintStream, FillRule, HatchStream, ItemKind, PaintOrderStream, TextStream,
};

const LINE: &str = "0 G 10 50 m 90 50 l S ";
const MASK: &str = "1 g 40 40 20 20 re f ";

struct Written {
    order: PaintOrderStream,
    hatch: Option<HatchStream>,
    fills: Option<FillPaintStream>,
}

fn convert(content: &str) -> Written {
    let mut doc = Document::with_version("1.7");
    let pages_id = doc.new_object_id();
    let contents = doc.add_object(Stream::new(Dictionary::new(), content.as_bytes().to_vec()));
    let font = doc.add_object(dictionary! {
        "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica",
    });
    let image = doc.add_object(Stream::new(
        dictionary! {
            "Type" => "XObject", "Subtype" => "Image", "Width" => 8, "Height" => 8,
            "ColorSpace" => "DeviceGray", "BitsPerComponent" => 8,
        },
        vec![64u8; 64],
    ));
    let page = doc.add_object(dictionary! {
        "Type" => "Page", "Parent" => pages_id,
        "MediaBox" => vec![0.into(), 0.into(), 200.into(), 200.into()],
        "Contents" => contents,
        "Resources" => dictionary! {
            "Font" => dictionary! { "F1" => font },
            "XObject" => dictionary! { "Im1" => image },
        },
    });
    doc.objects.insert(
        pages_id,
        Object::Dictionary(dictionary! {
            "Type" => "Pages", "Kids" => vec![Object::from(page)], "Count" => 1,
        }),
    );
    let catalog = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages_id });
    doc.trailer.set("Root", catalog);
    let mut pdf = Vec::new();
    doc.save_to(&mut pdf).unwrap();
    let page = extract_page_paths_from_bytes(&pdf, 1, &PdfVectorLimits::default()).unwrap();
    let bytes = pdf_page_to_pvec(&page, "test", "0").unwrap();
    let (streams, _) = PvecReader::open(bytes).unwrap().streams().unwrap();
    let find = |cap| streams.iter().find(|s| s.capability == cap);
    let written = Written {
        order: PaintOrderStream::decode(&find(PaintOrderStream::CAPABILITY).unwrap().payload)
            .unwrap(),
        hatch: find(HatchStream::CAPABILITY).map(|s| HatchStream::decode(&s.payload).unwrap()),
        fills: find(FillPaintStream::CAPABILITY)
            .map(|s| FillPaintStream::decode(&s.payload).unwrap()),
    };
    let hatches = written.hatch.as_ref().map_or(0, |h| h.records.len() as u32);
    let texts = find(TextStream::CAPABILITY).map_or(0, |s| {
        TextStream::decode(&s.payload).unwrap().records.len() as u32
    });
    let rasters = written
        .order
        .items()
        .filter(|(kind, _)| *kind == ItemKind::Raster)
        .count() as u32;
    written
        .order
        .validate(|_| true, hatches, rasters, texts)
        .unwrap();
    if let Some(fills) = &written.fills {
        fills.validate(hatches).unwrap();
    }
    written
}

fn kinds(written: &Written) -> Vec<ItemKind> {
    written.order.items().map(|(kind, _)| kind).collect()
}

fn white_hatches(written: &Written) -> usize {
    written.hatch.as_ref().map_or(0, |hatch| {
        hatch
            .records
            .iter()
            .filter(|record| matches!(record.fill, Fill::Solid { rgba } if rgba == 0xFFFF_FFFF))
            .count()
    })
}

#[test]
fn issue_1958_a_white_fill_over_an_earlier_stroke_is_kept_after_it_in_paint_order() {
    let w = convert(&format!("{LINE}{MASK}"));
    assert_eq!(white_hatches(&w), 1);
    assert_eq!(kinds(&w), [ItemKind::Stroke, ItemKind::Fill]);
    let fills = w.fills.as_ref().unwrap();
    assert_eq!(fills.assignments.len(), 1);
    assert_eq!(fills.assignments[0].rule, FillRule::NonZero);
}

#[test]
fn issue_1958_a_white_fill_on_an_empty_area_is_still_dropped() {
    let w = convert(&format!("{LINE}1 g 40 100 20 20 re f"));
    assert_eq!(white_hatches(&w), 0);
    assert_eq!(kinds(&w), [ItemKind::Stroke]);
}

#[test]
fn issue_1958_a_white_fill_inside_the_bounds_of_an_earlier_item_is_kept_even_off_its_line() {
    let w = convert("0 G 0 0 m 100 100 l S 1 g 60 10 20 20 re f");
    assert_eq!(white_hatches(&w), 1);
    assert_eq!(kinds(&w), [ItemKind::Stroke, ItemKind::Fill]);
}

#[test]
fn issue_1958_a_white_fill_touching_the_bounds_of_an_earlier_item_is_kept() {
    let w = convert("0 G 0 0 m 50 50 l S 1 g 50 10 20 20 re f");
    assert_eq!(white_hatches(&w), 1);
    assert_eq!(kinds(&w), [ItemKind::Stroke, ItemKind::Fill]);
}

#[test]
fn issue_1958_a_white_fill_outside_the_bounds_of_every_earlier_item_is_dropped() {
    let w = convert("0 G 0 0 m 50 50 l S 1 g 60 10 20 20 re f");
    assert_eq!(white_hatches(&w), 0);
    assert_eq!(kinds(&w), [ItemKind::Stroke]);
}

#[test]
fn issue_1958_a_white_fill_painted_before_the_stroke_is_dropped() {
    let w = convert(&format!("{MASK}{LINE}"));
    assert_eq!(white_hatches(&w), 0);
    assert_eq!(kinds(&w), [ItemKind::Stroke]);
}

#[test]
fn issue_1958_a_stroked_white_fill_over_a_line_keeps_the_hatch_and_the_outline() {
    let w = convert(&format!("{LINE}1 g 0 G 40 40 20 20 re B"));
    assert_eq!(white_hatches(&w), 1);
    assert_eq!(
        kinds(&w),
        [ItemKind::Stroke, ItemKind::Fill, ItemKind::Stroke]
    );
}

#[test]
fn issue_1958_a_white_fill_over_an_earlier_fill_is_kept() {
    let w = convert(&format!("0 g 30 30 40 40 re f {MASK}"));
    assert_eq!(white_hatches(&w), 1);
    assert_eq!(kinds(&w), [ItemKind::Fill, ItemKind::Fill]);
}

#[test]
fn issue_1958_a_white_fill_over_earlier_text_is_kept() {
    let w = convert(&format!("BT /F1 12 Tf 42 46 Td (Hi) Tj ET {MASK}"));
    assert_eq!(white_hatches(&w), 1);
    assert_eq!(kinds(&w), [ItemKind::Text, ItemKind::Fill]);
}

#[test]
fn issue_1958_a_white_fill_over_an_earlier_raster_is_kept() {
    let w = convert(&format!("q 30 0 0 30 35 35 cm /Im1 Do Q {MASK}"));
    assert_eq!(white_hatches(&w), 1);
    assert_eq!(kinds(&w), [ItemKind::Raster, ItemKind::Fill]);
}

#[test]
fn issue_1958_a_white_fill_away_from_earlier_text_and_rasters_is_dropped() {
    let w = convert(&format!(
        "q 30 0 0 30 150 10 cm /Im1 Do Q BT /F1 12 Tf 120 150 Td (Hi) Tj ET {MASK}{LINE}"
    ));
    assert_eq!(white_hatches(&w), 0);
    assert_eq!(
        kinds(&w),
        [ItemKind::Raster, ItemKind::Text, ItemKind::Stroke]
    );
}

#[test]
fn issue_1958_a_white_fill_dropped_for_covering_nothing_hides_nothing_from_the_next_one() {
    let w = convert(&format!("{LINE}1 g 40 100 20 20 re f 45 105 10 10 re f"));
    assert_eq!(white_hatches(&w), 0);
    assert_eq!(kinds(&w), [ItemKind::Stroke]);
}

#[test]
fn issue_1958_a_white_fill_over_an_earlier_kept_white_fill_is_kept_too() {
    let w = convert(&format!("{LINE}{MASK}45 45 10 10 re f"));
    assert_eq!(white_hatches(&w), 2);
    assert_eq!(
        kinds(&w),
        [ItemKind::Stroke, ItemKind::Fill, ItemKind::Fill]
    );
}

#[test]
fn issue_1958_a_coloured_fill_with_nothing_under_it_is_still_written() {
    let w = convert("0 g 40 100 20 20 re f");
    assert_eq!(white_hatches(&w), 0);
    assert_eq!(kinds(&w), [ItemKind::Fill]);
}
