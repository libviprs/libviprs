#![cfg(feature = "pvec-write")]

use libviprs::pvec::pdf_page_to_pvec_report;
use libviprs::pvec::pdf_vector::{PdfVectorLimits, extract_page_paths_from_bytes};
use lopdf::{Dictionary, Document, Object, Stream, dictionary};

fn four_font_sheet() -> Vec<u8> {
    let mut doc = Document::with_version("1.7");
    let pages_id = doc.new_object_id();
    let content = "10 10 m 600 10 l S \
        BT /F1 10 Tf 72 700 Td (GRID A) Tj ET \
        BT /F2 10 Tf 72 680 Td (Room 101) Tj ET \
        BT /F2 10 Tf 72 660 Td (Room 102) Tj ET \
        BT /F3 10 Tf 72 640 Td (see detail) Tj ET \
        BT /F4 10 Tf 72 620 Td (MASTER FLOOR PLAN) Tj ET \
        BT /F1 10 Tf 72 600 Td (GRID B) Tj ET";
    let content = doc.add_object(Stream::new(Dictionary::new(), content.as_bytes().to_vec()));
    let mut fonts = Dictionary::new();
    for (key, base_font) in [
        ("F1", "ArialNarrow"),
        ("F2", "ArialMT"),
        ("F3", "Arial-ItalicMT"),
        ("F4", "ArialNarrow-Bold"),
    ] {
        let font = doc.add_object(dictionary! {
            "Type" => "Font", "Subtype" => "Type1",
            "BaseFont" => Object::Name(base_font.as_bytes().to_vec()),
        });
        fonts.set(key.as_bytes().to_vec(), font);
    }
    let page = doc.add_object(dictionary! {
        "Type" => "Page", "Parent" => pages_id,
        "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
        "Contents" => content,
        "Resources" => dictionary! { "Font" => fonts },
    });
    doc.objects.insert(
        pages_id,
        Object::Dictionary(dictionary! {
            "Type" => "Pages", "Kids" => vec![Object::from(page)], "Count" => 1,
        }),
    );
    let catalog = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages_id });
    doc.trailer.set("Root", catalog);
    let mut out = Vec::new();
    doc.save_to(&mut out).unwrap();
    out
}

#[test]
fn the_conversion_report_counts_faces_and_runs() {
    let page =
        extract_page_paths_from_bytes(&four_font_sheet(), 1, &PdfVectorLimits::default()).unwrap();
    let (_, report) = pdf_page_to_pvec_report(&page, "libviprs-1961", "1", false).unwrap();
    assert_eq!(report.text_faces, 4);
    assert_eq!(report.text_font_runs, 5);
}
