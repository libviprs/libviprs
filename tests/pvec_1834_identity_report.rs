#![cfg(all(
    feature = "pvec-convert",
    feature = "dwg-acadrust",
    feature = "pvec-raster"
))]

use acadrust::entities::Line;
use acadrust::types::Handle;
use acadrust::{CadDocument, DwgWriter, EntityType};
use libviprs::cad::CadSource;
use libviprs::pvec::SourceUnit;
use libviprs::pvec_convert::{PdfConversion, PvecConversion};
use lopdf::dictionary;

fn drawing(lines: &[(u64, f64)]) -> Vec<u8> {
    let mut doc = CadDocument::new();
    for (handle, x) in lines {
        let mut l = Line::from_coords(*x, 0.0, 0.0, *x + 10.0, 0.0, 0.0);
        l.common.handle = Handle::new(*handle);
        doc.add_entity(EntityType::Line(l)).unwrap();
    }
    DwgWriter::write_to_vec(&doc).unwrap()
}

fn compile(
    dwg: &[u8],
    previous: Option<(Vec<u8>, Vec<u8>)>,
    tag: &str,
) -> (libviprs::pvec::report::ConversionReport, Vec<u8>, Vec<u8>) {
    let dir = std::env::temp_dir().join(format!("libviprs-1834-rep-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let out = dir.join("o.pvec");
    let done = PvecConversion::new(CadSource::Bytes(dwg), &out)
        .unit(SourceUnit::Millimeters)
        .identity(previous)
        .convert()
        .unwrap();
    let artifact = std::fs::read(&out).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    (done.report, artifact, done.id_map.unwrap_or_default())
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1834_the_first_revision_reports_what_it_allocated() {
    let (report, _, _) = compile(
        &drawing(&[(0x100, 0.0), (0x101, 20.0), (0x102, 40.0)]),
        None,
        "first",
    );
    let block = report.identity.expect("an identity block");
    assert_eq!(block.ordinal, 0);
    assert_eq!(block.lineage.len(), 32);
    assert_eq!(
        (block.carried, block.changed, block.retired, block.allocated),
        (0, 0, 0, 3)
    );
    assert_eq!((block.weak, block.successors), (0, 0));
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1834_a_later_revision_reports_carried_changed_retired_and_allocated() {
    let (_, artifact, map) = compile(
        &drawing(&[(0x100, 0.0), (0x101, 20.0), (0x102, 40.0)]),
        None,
        "a",
    );
    let (report, _, _) = compile(
        &drawing(&[(0x100, 0.0), (0x101, 25.0), (0x103, 60.0)]),
        Some((artifact, map)),
        "b",
    );
    let block = report.identity.expect("an identity block");
    assert_eq!(block.ordinal, 1);
    assert_eq!(
        (block.carried, block.changed, block.retired, block.allocated),
        (2, 1, 1, 1)
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1834_a_conversion_without_identity_has_no_block() {
    let dir = std::env::temp_dir().join(format!("libviprs-1834-rep-none-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let done = PvecConversion::new(
        CadSource::Bytes(&drawing(&[(0x100, 0.0)])),
        &dir.join("o.pvec"),
    )
    .unit(SourceUnit::Millimeters)
    .convert()
    .unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(done.report.identity.is_none());
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1834_the_block_is_in_the_report_json() {
    let (report, _, _) = compile(&drawing(&[(0x100, 0.0)]), None, "json");
    let json = report.to_json_string().unwrap();
    assert!(json.contains("\"identity\""));
    assert!(json.contains("\"allocated\""));
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1834_a_pdf_conversion_reports_the_block_too() {
    let mut doc = lopdf::Document::with_version("1.5");
    let pages = doc.new_object_id();
    let stream = doc.add_object(lopdf::Stream::new(
        lopdf::Dictionary::new(),
        b"10 10 m 100 10 l S".to_vec(),
    ));
    let page = doc.add_object(dictionary! {
        "Type" => "Page", "Parent" => pages,
        "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
        "Contents" => stream,
    });
    doc.objects.insert(
        pages,
        lopdf::Object::Dictionary(dictionary! {
            "Type" => "Pages", "Kids" => vec![lopdf::Object::from(page)], "Count" => 1,
        }),
    );
    let catalog = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages });
    doc.trailer.set("Root", catalog);
    let mut bytes = Vec::new();
    doc.save_to(&mut bytes).unwrap();
    let dir = std::env::temp_dir().join(format!("libviprs-1834-rep-pdf-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let done = PdfConversion::new(CadSource::Bytes(&bytes), &dir.join("o.pvec"))
        .identity(None)
        .convert()
        .unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    let block = done.report.identity.expect("an identity block");
    assert_eq!(block.allocated, 1);
}
