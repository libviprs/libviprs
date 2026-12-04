//! Issue #1811: a content stream whose filter chain has `ASCIIHexDecode` is read, not refused.
//!
//! lopdf 0.36 has no hex decoder (it answers `Unimplemented`), and #1809 only gave the image path
//! its own. `stream_bytes` still handed the ASCII stages of a content stream to lopdf, so a page
//! whose content is hex text came back as a refused page. Every fixture is built in memory.

use std::io::Write;

use libviprs::pvec::pdf_vector::{
    PdfVectorError, PdfVectorLimits, PdfVectorPage, extract_page_paths_from_bytes,
};
use lopdf::{Dictionary, Document, Object, Stream, dictionary};

/// Three stroked segments.
const CONTENT: &str = "0 0 m 10 10 l S\n20 20 m 30 30 l S\n40 40 m 50 50 l S\n";

fn flate(raw: &[u8]) -> Vec<u8> {
    let mut e = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
    e.write_all(raw).unwrap();
    e.finish().unwrap()
}

fn hex(data: &[u8]) -> Vec<u8> {
    let mut out: Vec<u8> = data
        .iter()
        .flat_map(|b| format!("{b:02x}").into_bytes())
        .collect();
    out.push(b'>');
    out
}

/// ASCII85 with the `~>` terminator and no `z` shortcut.
fn ascii85(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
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

fn filter(names: &[&str]) -> Dictionary {
    let list: Vec<Object> = names
        .iter()
        .map(|n| Object::Name(n.as_bytes().to_vec()))
        .collect();
    let value = if list.len() == 1 {
        list[0].clone()
    } else {
        Object::Array(list)
    };
    dictionary! { "Filter" => value }
}

/// A one-page PDF whose content stream has `dict` and `body`; `form` paints it from a Form XObject.
fn pdf(dict: Dictionary, body: Vec<u8>, form: bool) -> Vec<u8> {
    let mut doc = Document::with_version("1.7");
    let pages_id = doc.new_object_id();
    let mut resources = Dictionary::new();
    let content = if form {
        let mut fd = dict;
        fd.set("Type", "XObject");
        fd.set("Subtype", "Form");
        fd.set("BBox", vec![0.into(), 0.into(), 100.into(), 100.into()]);
        let fid = doc.add_object(Stream::new(fd, body));
        resources.set("XObject", dictionary! { "Fm1" => fid });
        Stream::new(Dictionary::new(), b"/Fm1 Do".to_vec())
    } else {
        Stream::new(dict, body)
    };
    let cid = doc.add_object(content);
    let page = doc.add_object(dictionary! {
        "Type" => "Page", "Parent" => pages_id,
        "MediaBox" => vec![0.into(), 0.into(), 200.into(), 100.into()],
        "Contents" => cid, "Resources" => resources,
    });
    doc.objects.insert(
        pages_id,
        Object::Dictionary(dictionary! {
            "Type" => "Pages", "Kids" => vec![page.into()], "Count" => 1,
        }),
    );
    let root = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages_id });
    doc.trailer.set("Root", root);
    let mut out = Vec::new();
    doc.save_to(&mut out).unwrap();
    out
}

fn run(bytes: &[u8], limits: &PdfVectorLimits) -> Result<PdfVectorPage, PdfVectorError> {
    extract_page_paths_from_bytes(bytes, 1, limits)
}

fn read_ok(bytes: &[u8]) {
    let page = run(bytes, &PdfVectorLimits::default()).unwrap_or_else(|e| panic!("refused: {e}"));
    assert_eq!(page.entities.len(), 3, "{:?}", page.entities);
}

#[test]
fn hex_alone_is_read() {
    read_ok(&pdf(
        filter(&["ASCIIHexDecode"]),
        hex(CONTENT.as_bytes()),
        false,
    ));
}

#[test]
fn the_short_name_ahx_is_read() {
    read_ok(&pdf(filter(&["AHx"]), hex(CONTENT.as_bytes()), false));
}

#[test]
fn the_short_names_a85_and_fl_are_read() {
    // Abbreviations are an inline image's spelling, but stream_bytes takes them on a stream too,
    // and lopdf knows neither `A85` nor `AHx`, so they go through the same reader.
    read_ok(&pdf(filter(&["A85"]), ascii85(CONTENT.as_bytes()), false));
    let body = hex(&flate(CONTENT.as_bytes()));
    read_ok(&pdf(filter(&["AHx", "Fl"]), body, false));
}

#[test]
fn hex_then_flate_is_read() {
    let body = hex(&flate(CONTENT.as_bytes()));
    read_ok(&pdf(
        filter(&["ASCIIHexDecode", "FlateDecode"]),
        body,
        false,
    ));
}

#[test]
fn hex_then_ascii85_is_read() {
    let body = hex(&ascii85(CONTENT.as_bytes()));
    read_ok(&pdf(
        filter(&["ASCIIHexDecode", "ASCII85Decode"]),
        body,
        false,
    ));
}

#[test]
fn hex_with_white_space_and_no_closing_mark_is_read() {
    // 7.4.2: white space between digits is ignored, and the end of the data ends the text.
    let mut body = Vec::new();
    for (i, b) in CONTENT.bytes().enumerate() {
        body.extend_from_slice(format!("{b:02X}").as_bytes());
        body.extend_from_slice(if i % 5 == 4 { b"\r\n" } else { b" " });
    }
    read_ok(&pdf(filter(&["ASCIIHexDecode"]), body, false));
}

#[test]
fn hex_in_a_form_xobject_is_read() {
    read_ok(&pdf(
        filter(&["ASCIIHexDecode"]),
        hex(CONTENT.as_bytes()),
        true,
    ));
}

#[test]
fn a_hex_stream_that_decodes_past_the_content_limit_is_over_the_limit() {
    let limits = PdfVectorLimits {
        max_content_bytes: 20,
        ..PdfVectorLimits::default()
    };
    let bytes = pdf(filter(&["ASCIIHexDecode"]), hex(CONTENT.as_bytes()), false);
    match run(&bytes, &limits) {
        Err(PdfVectorError::ContentBytesExceeded { limit: 20, .. }) => {}
        other => panic!("expected ContentBytesExceeded, got {other:?}"),
    }
}

#[test]
fn a_bad_hex_digit_is_an_error_not_a_fall_back_to_the_raw_text() {
    let bytes = pdf(filter(&["ASCIIHexDecode"]), b"30 30 zz>".to_vec(), false);
    match run(&bytes, &PdfVectorLimits::default()) {
        Err(PdfVectorError::ContentStream { detail, .. }) => {
            assert!(detail.contains("hex"), "{detail}");
        }
        other => panic!("expected ContentStream, got {other:?}"),
    }
}

#[test]
fn ascii85_z_grows_four_times_and_is_held_to_the_limit() {
    // Ten `z` are forty zero bytes. A limit of 20 refuses it, so the stage cannot be said to
    // only shrink.
    let limits = PdfVectorLimits {
        max_content_bytes: 20,
        ..PdfVectorLimits::default()
    };
    let bytes = pdf(filter(&["ASCII85Decode"]), b"zzzzzzzzzz~>".to_vec(), false);
    match run(&bytes, &limits) {
        Err(PdfVectorError::ContentBytesExceeded { limit: 20, .. }) => {}
        other => panic!("expected ContentBytesExceeded, got {other:?}"),
    }
}

#[test]
fn a_lone_decode_parms_dictionary_with_several_filters_is_refused_not_misapplied() {
    let mut dict = filter(&["ASCIIHexDecode", "FlateDecode"]);
    dict.set(
        "DecodeParms",
        dictionary! { "Predictor" => 12, "Columns" => 4 },
    );
    let bytes = pdf(dict, hex(&flate(CONTENT.as_bytes())), false);
    assert!(matches!(
        run(&bytes, &PdfVectorLimits::default()),
        Err(PdfVectorError::ContentStream { .. })
    ));
}
