//! Issue #1742: the stream reads behind a PDF underlay are bounded. A tiling cell, a form or a
//! page in the optional content scan, and the data of a sampled or calculator shading function are
//! decoded under a limit, hex and ASCII85 chains are read, and a stream whose filters fail is not
//! read at all, never taken as its stored bytes. Every fixture is built in memory.

use std::io::Write;

use libviprs::pvec::pdf_layers::pdf_manifest;
use libviprs::pvec::pdf_vector::{PdfVectorLimits, PdfVectorPage, extract_page_paths_from_bytes};
use lopdf::{Dictionary, Document, Object, ObjectId, Stream, dictionary};

/// The bytes of one cell or one function stream that are read.
const SMALL_CAP: usize = 1 << 20;
/// The decoded bytes the optional content scan spends on one file.
const FILE_CAP: usize = 64 << 20;

fn flate(raw: &[u8]) -> Vec<u8> {
    let mut e = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
    e.write_all(raw).unwrap();
    e.finish().unwrap()
}

fn hex(data: &[u8]) -> Vec<u8> {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = Vec::with_capacity(data.len() * 2 + 1);
    for b in data {
        out.push(DIGITS[usize::from(b >> 4)]);
        out.push(DIGITS[usize::from(b & 15)]);
    }
    out.push(b'>');
    out
}

/// ASCII85 with the `~>` terminator and no `z` shortcut.
fn ascii85(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() / 4 * 5 + 8);
    for chunk in data.chunks(4) {
        let mut word = [0u8; 4];
        word[..chunk.len()].copy_from_slice(chunk);
        let mut value = u32::from_be_bytes(word);
        let mut digits = [0u8; 5];
        for digit in digits.iter_mut().rev() {
            *digit = (value % 85) as u8 + 33;
            value /= 85;
        }
        out.extend_from_slice(&digits[..chunk.len() + 1]);
    }
    out.extend_from_slice(b"~>");
    out
}

/// `payload` followed by enough spaces to pass `cap`.
fn bloated(payload: &[u8], cap: usize) -> Vec<u8> {
    let mut out = payload.to_vec();
    out.resize(cap + (64 << 10), b' ');
    out
}

fn stream(mut dict: Dictionary, filter: &str, body: Vec<u8>) -> Stream {
    dict.set("Filter", Object::Name(filter.as_bytes().to_vec()));
    Stream::new(dict, body)
}

/// A one page PDF. `build` adds the objects and gives the page's contents, its resources and
/// extra catalog entries.
fn pdf(build: impl FnOnce(&mut Document) -> (Vec<ObjectId>, Dictionary, Dictionary)) -> Vec<u8> {
    let mut doc = Document::with_version("1.7");
    let pages_id = doc.new_object_id();
    let (contents, resources, mut catalog) = build(&mut doc);
    let contents: Vec<Object> = contents.into_iter().map(Object::Reference).collect();
    let page = doc.add_object(dictionary! {
        "Type" => "Page", "Parent" => pages_id,
        "MediaBox" => vec![0.into(), 0.into(), 100.into(), 100.into()],
        "Contents" => contents, "Resources" => resources,
    });
    doc.objects.insert(
        pages_id,
        Object::Dictionary(dictionary! {
            "Type" => "Pages", "Kids" => vec![Object::from(page)], "Count" => 1,
        }),
    );
    catalog.set("Type", "Catalog");
    catalog.set("Pages", pages_id);
    let root = doc.add_object(catalog);
    doc.trailer.set("Root", root);
    let mut out = Vec::new();
    doc.save_to(&mut out).unwrap();
    out
}

fn page_of(bytes: &[u8]) -> PdfVectorPage {
    extract_page_paths_from_bytes(bytes, 1, &PdfVectorLimits::default()).expect("the page reads")
}

const CELL: &[u8] = b"1 0 0 rg 0 0 5 5 re f";

/// Whether the cell of a tiling pattern stored as `body` under `filter` is read.
fn tiling_read(filter: &str, body: Vec<u8>) -> bool {
    let bytes = pdf(|doc| {
        let dict = dictionary! {
            "PatternType" => 1, "PaintType" => 1, "TilingType" => 1,
            "BBox" => vec![0.into(), 0.into(), 10.into(), 10.into()],
            "XStep" => 10, "YStep" => 10, "Resources" => Dictionary::new(),
        };
        let pattern = doc.add_object(stream(dict, filter, body));
        let content = doc.add_object(Stream::new(
            Dictionary::new(),
            b"/Pattern cs /P1 scn 10 10 80 80 re f".to_vec(),
        ));
        let resources = dictionary! { "Pattern" => dictionary! { "P1" => pattern } };
        (vec![content], resources, Dictionary::new())
    });
    let page = page_of(&bytes);
    assert_eq!(page.tilings.len() + page.tilings_not_read as usize, 1);
    page.tilings.len() == 1 && page.tilings[0].primitives.len() == 1
}

/// The first and last stop of a shading whose function is the stream `body` under `filter`.
fn shading_ends(function: Dictionary, filter: &str, body: Vec<u8>) -> Option<[[u8; 3]; 2]> {
    let bytes = pdf(|doc| {
        let function = doc.add_object(stream(function, filter, body));
        let shading = doc.add_object(dictionary! {
            "ShadingType" => 2, "ColorSpace" => "DeviceRGB",
            "Coords" => vec![0.into(), 0.into(), 100.into(), 0.into()],
            "Function" => function,
        });
        let content = doc.add_object(Stream::new(Dictionary::new(), b"/Sh1 sh".to_vec()));
        let resources = dictionary! { "Shading" => dictionary! { "Sh1" => shading } };
        (vec![content], resources, Dictionary::new())
    });
    let page = page_of(&bytes);
    assert_eq!(page.shadings.len() + page.shadings_not_sampled as usize, 1);
    page.shadings
        .first()
        .map(|s| [s.stops[0].rgb, s.stops[s.stops.len() - 1].rgb])
}

fn rgb_range() -> Vec<Object> {
    [0, 1, 0, 1, 0, 1].into_iter().map(Object::from).collect()
}

/// Two samples, red then blue.
const SAMPLES: &[u8] = &[255, 0, 0, 0, 0, 255];

fn sampled_read(filter: &str, body: Vec<u8>) -> bool {
    let function = dictionary! {
        "FunctionType" => 0, "Domain" => vec![0.into(), 1.into()], "Range" => rgb_range(),
        "Size" => vec![2.into()], "BitsPerSample" => 8,
    };
    match shading_ends(function, filter, body) {
        Some(ends) => {
            assert_eq!(ends, [[255, 0, 0], [0, 0, 255]], "wrong samples");
            true
        }
        None => false,
    }
}

const PROGRAM: &[u8] = b"{ pop 0 1 0 }";

fn calculator_read(filter: &str, body: Vec<u8>) -> bool {
    let function = dictionary! {
        "FunctionType" => 4, "Domain" => vec![0.into(), 1.into()], "Range" => rgb_range(),
    };
    match shading_ends(function, filter, body) {
        Some(ends) => {
            assert_eq!(ends, [[0, 255, 0], [0, 255, 0]], "wrong colours");
            true
        }
        None => false,
    }
}

const SPAN: &[u8] = b"/OC /P1 BDC 0 0 m 1 1 l S EMC";

/// A page of the optional content scan: one group, with `build` giving the contents and adding to
/// the resources, which already name the group `P1`. The group's span count.
fn spans(build: impl FnOnce(&mut Document, &mut Dictionary) -> Vec<ObjectId>) -> u32 {
    let bytes = pdf(|doc| {
        let group = doc.add_object(dictionary! {
            "Type" => "OCG", "Name" => Object::string_literal("Walls"),
        });
        let mut resources = dictionary! { "Properties" => dictionary! { "P1" => group } };
        let contents = build(doc, &mut resources);
        let catalog = dictionary! {
            "OCProperties" => dictionary! {
                "OCGs" => vec![Object::from(group)], "D" => Dictionary::new(),
            },
        };
        (contents, resources, catalog)
    });
    pdf_manifest(&bytes).expect("the manifest reads").layers[0].spans
}

fn form_dict() -> Dictionary {
    dictionary! {
        "Type" => "XObject", "Subtype" => "Form",
        "BBox" => vec![0.into(), 0.into(), 100.into(), 100.into()],
    }
}

/// Whether the scan reads a form stored as `body` under `filter`.
fn form_read(filter: &str, body: Vec<u8>) -> bool {
    let n = spans(|doc, resources| {
        let form = doc.add_object(stream(form_dict(), filter, body));
        resources.set("XObject", dictionary! { "Fm1" => form });
        vec![doc.add_object(Stream::new(Dictionary::new(), b"/Fm1 Do".to_vec()))]
    });
    assert!(n <= 1, "{n} spans");
    n == 1
}

/// Whether the scan reads a page content stream stored as `body` under `filter`.
fn page_read(filter: &str, body: Vec<u8>) -> bool {
    let n = spans(|doc, _| vec![doc.add_object(stream(Dictionary::new(), filter, body))]);
    assert!(n <= 1, "{n} spans");
    n == 1
}

macro_rules! site {
    ($name:ident, $read:ident, $payload:expr, $cap:expr) => {
        mod $name {
            use super::*;

            #[test]
            fn a_small_flate_stream_is_read() {
                assert!($read("FlateDecode", flate($payload)));
            }

            #[test]
            fn a_flate_bomb_is_not_read() {
                assert!(!$read("FlateDecode", flate(&bloated($payload, $cap))));
            }

            #[test]
            fn hex_is_read() {
                assert!($read("ASCIIHexDecode", hex($payload)));
            }

            #[test]
            fn hex_past_the_cap_is_not_read() {
                assert!(!$read("ASCIIHexDecode", hex(&bloated($payload, $cap))));
            }

            #[test]
            fn ascii85_is_read_by_both_names() {
                assert!($read("ASCII85Decode", ascii85($payload)));
                assert!($read("A85", ascii85($payload)));
            }

            #[test]
            fn ascii85_past_the_cap_is_not_read() {
                assert!(!$read("ASCII85Decode", ascii85(&bloated($payload, $cap))));
            }

            #[test]
            fn a_filter_that_fails_never_gives_the_stored_bytes() {
                // The stored bytes are valid on their own, so reading them would show.
                assert!(!$read("RunLengthDecode", $payload.to_vec()));
                assert!(!$read("FlateDecode", $payload.to_vec()));
            }
        }
    };
}

site!(tiling_cell, tiling_read, CELL, SMALL_CAP);
site!(sampled_function, sampled_read, SAMPLES, SMALL_CAP);
site!(calculator_function, calculator_read, PROGRAM, SMALL_CAP);
site!(layer_scan_form, form_read, SPAN, FILE_CAP);
site!(layer_scan_page, page_read, SPAN, FILE_CAP);

#[test]
fn the_layer_scan_has_one_budget_for_the_whole_file() {
    // Two forms that each fit on their own and not together: only the first is read.
    let body = flate(&bloated(SPAN, FILE_CAP / 8 * 5));
    let n = spans(|doc, resources| {
        let one = doc.add_object(stream(form_dict(), "FlateDecode", body.clone()));
        let two = doc.add_object(stream(form_dict(), "FlateDecode", body));
        resources.set("XObject", dictionary! { "Fm1" => one, "Fm2" => two });
        vec![doc.add_object(Stream::new(Dictionary::new(), b"/Fm1 Do /Fm2 Do".to_vec()))]
    });
    assert_eq!(n, 1);
}
