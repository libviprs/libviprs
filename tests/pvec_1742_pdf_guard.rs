//! Issue #1742: lopdf inflates cross reference streams and object streams while it loads a file,
//! with no bound. Every place that loads a PDF reads those streams first, under a limit of
//! 64 MiB a stream and 256 MiB a file, and refuses the file that goes past one. This is
//! hardening: the guard is a second reader in front of lopdf, not a limit inside it. The
//! fixtures are built in memory; the cells for the readers that take a path write one to disk.

use std::io::Write;

use libviprs::pdf::page_rotate;
use libviprs::pvec::pdf_layers::{PdfLayersError, pdf_manifest};
use libviprs::pvec::pdf_vector::{PdfVectorError, PdfVectorLimits, extract_page_paths_from_bytes};
use libviprs::{PdfError, extract_page_image, extract_page_image_with_password, pdf_info};

const MIB: usize = 1 << 20;
const STREAM_CAP: usize = 64 * MIB;
const FILE_CAP: usize = 256 * MIB;

fn flate(raw: &[u8]) -> Vec<u8> {
    let mut e = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
    e.write_all(raw).unwrap();
    e.finish().unwrap()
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

/// The body of an object stream holding object 20, padded to `size` bytes.
fn objects(size: usize) -> Vec<u8> {
    let mut raw = b"20 0 (held)".to_vec();
    raw.resize(size, b' ');
    raw
}

/// A stream object's body: `dict` without its brackets, a true `/Length`, then the data.
fn stream(dict: &str, data: &[u8]) -> Vec<u8> {
    raw_stream(&format!("{dict} /Length {}", data.len()), data)
}

fn raw_stream(dict: &str, data: &[u8]) -> Vec<u8> {
    let mut out = format!("<< {dict} >>\nstream\n").into_bytes();
    out.extend_from_slice(data);
    out.extend_from_slice(b"\nendstream");
    out
}

fn object_stream(extra: &str, data: &[u8]) -> Vec<u8> {
    stream(&format!("/Type /ObjStm /N 1 /First 5 {extra}"), data)
}

/// The header and a one page document in objects 1 to 3, then `more` from object 4 on. Returns
/// the bytes and where each object starts.
fn body(more: &[Vec<u8>]) -> (Vec<u8>, Vec<usize>) {
    let mut all: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>".to_vec(),
    ];
    all.extend_from_slice(more);
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, object) in all.iter().enumerate() {
        offsets.push(out.len());
        out.extend(format!("{} 0 obj\n", i + 1).bytes());
        out.extend_from_slice(object);
        out.extend_from_slice(b"\nendobj\n");
    }
    (out, offsets)
}

/// Closes `out` with a cross reference table for objects 1.. at `offsets`.
fn table(mut out: Vec<u8>, offsets: &[usize], trailer: &str) -> Vec<u8> {
    let at = out.len();
    out.extend(format!("xref\n0 {}\n0000000000 65535 f \n", offsets.len() + 1).bytes());
    for offset in offsets {
        out.extend(format!("{offset:010} 00000 n \n").bytes());
    }
    out.extend(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R {trailer} >>\nstartxref\n{at}\n%%EOF",
            offsets.len() + 1
        )
        .bytes(),
    );
    out
}

fn classic(more: &[Vec<u8>]) -> Vec<u8> {
    let (out, offsets) = body(more);
    table(out, &offsets, "")
}

/// Appends a cross reference stream as object 4, its data padded to `size` bytes and then
/// deflated, and returns the bytes and where it starts. `names` carries its `/Type`.
fn append_xref_stream(names: &str, size: usize) -> (Vec<u8>, usize) {
    let (mut out, mut offsets) = body(&[]);
    let at = out.len();
    offsets.push(at);
    let mut entries = vec![0u8, 0, 0, 0, 0, 0xff, 0xff];
    for offset in offsets {
        entries.push(1);
        entries.extend((offset as u32).to_be_bytes());
        entries.extend([0, 0]);
    }
    entries.resize(size.max(entries.len()), 0);
    let dict = format!("{names} /Size 5 /W [1 4 2] /Root 1 0 R /Filter /FlateDecode");
    out.extend_from_slice(b"4 0 obj\n");
    out.extend(stream(&dict, &flate(&entries)));
    out.extend_from_slice(b"\nendobj\n");
    (out, at)
}

fn xref_stream(names: &str, size: usize) -> Vec<u8> {
    let (mut out, at) = append_xref_stream(names, size);
    out.extend(format!("startxref\n{at}\n%%EOF").bytes());
    out
}

fn paths(bytes: &[u8]) -> Result<(), PdfVectorError> {
    extract_page_paths_from_bytes(bytes, 1, &PdfVectorLimits::default()).map(drop)
}

fn refused(bytes: &[u8], cap: usize) {
    match paths(bytes) {
        Err(PdfVectorError::ContentBytesExceeded { limit, .. }) => assert_eq!(limit, cap as u64),
        other => panic!("expected the {cap} byte limit, got {other:?}"),
    }
}

fn bomb_object_stream() -> Vec<u8> {
    classic(&[object_stream(
        "/Filter /FlateDecode",
        &flate(&objects(STREAM_CAP + 1)),
    )])
}

#[test]
fn an_object_stream_under_the_limit_is_read() {
    paths(&classic(&[object_stream(
        "/Filter /FlateDecode",
        &flate(&objects(STREAM_CAP)),
    )]))
    .unwrap();
}

#[test]
fn a_cross_reference_stream_under_the_limit_is_read() {
    paths(&xref_stream("/Type /XRef", 0)).unwrap();
}

#[test]
fn a_bomb_in_an_object_stream_is_refused() {
    refused(&bomb_object_stream(), STREAM_CAP);
}

#[test]
fn a_bomb_in_a_cross_reference_stream_is_refused() {
    refused(&xref_stream("/Type /XRef", STREAM_CAP + 1), STREAM_CAP);
}

#[test]
fn a_bomb_in_a_cross_reference_stream_without_a_type_is_refused() {
    refused(&xref_stream("", STREAM_CAP + 1), STREAM_CAP);
}

/// What follows `%%EOF` must not turn the `startxref` number into something else.
#[test]
fn a_bomb_followed_by_what_reads_like_a_reference_is_refused() {
    let mut file = xref_stream("/Type /XRef", STREAM_CAP + 1);
    file.extend_from_slice(b"\n0 R");
    refused(&file, STREAM_CAP);
}

#[test]
fn a_bomb_behind_an_escaped_type_name_is_refused() {
    let data = flate(&objects(STREAM_CAP + 1));
    let file = classic(&[stream(
        "/Ty#70e /Obj#53tm /N 1 /First 5 /Fi#6cter /Flate#44ecode",
        &data,
    )]);
    refused(&file, STREAM_CAP);
}

#[test]
fn a_bomb_behind_an_escaped_prev_is_refused() {
    let (out, at) = append_xref_stream("/Type /XRef", STREAM_CAP + 1);
    let offsets: Vec<usize> = [1, 2, 3]
        .map(|n| {
            let head = format!("{n} 0 obj");
            out.windows(head.len())
                .position(|w| w == head.as_bytes())
                .unwrap()
        })
        .to_vec();
    refused(&table(out, &offsets, &format!("/Pr#65v {at}")), STREAM_CAP);
}

#[test]
fn a_bomb_whose_length_is_a_reference_is_refused() {
    let data = flate(&objects(STREAM_CAP + 1));
    let file = classic(&[
        raw_stream(
            "/Type /ObjStm /N 1 /First 5 /Filter /FlateDecode /Length 5 0 R",
            &data,
        ),
        data.len().to_string().into_bytes(),
    ]);
    refused(&file, STREAM_CAP);
}

#[test]
fn a_bomb_whose_length_reaches_past_an_early_endstream_is_refused() {
    // A stored block that spells `endstream`, then the deflated padding.
    let early = b"20 0 (held)\nendstream\nendobj\n";
    let mut data = vec![0x78, 0x01, 0x00];
    data.extend((early.len() as u16).to_le_bytes());
    data.extend((!(early.len() as u16)).to_le_bytes());
    data.extend_from_slice(early);
    let mut rest = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::fast());
    rest.write_all(&vec![b' '; STREAM_CAP + 1]).unwrap();
    data.extend(rest.finish().unwrap());
    // The Adler-32 of the stored block and the spaces after it.
    let (mut low, mut high) = (1u32, 0u32);
    for &b in early
        .iter()
        .chain(std::iter::repeat_n(&b' ', STREAM_CAP + 1))
    {
        low = (low + u32::from(b)) % 65521;
        high = (high + low) % 65521;
    }
    data.extend((high << 16 | low).to_be_bytes());
    refused(
        &classic(&[object_stream("/Filter /FlateDecode", &data)]),
        STREAM_CAP,
    );
}

/// A `/Length` that stops short of `endstream` makes lopdf read a plain dictionary, so nothing
/// is inflated and there is nothing to refuse.
#[test]
fn a_length_that_ends_nowhere_leaves_nothing_to_inflate() {
    let file = classic(&[raw_stream(
        "/Type /ObjStm /N 1 /First 5 /Filter /FlateDecode /Length 8",
        &flate(&objects(STREAM_CAP + 1)),
    )]);
    paths(&file).unwrap();
}

#[test]
fn a_bomb_behind_ascii85_and_flate_is_refused() {
    let data = ascii85(&flate(&objects(STREAM_CAP + 1)));
    let file = classic(&[object_stream(
        "/Filter [/ASCII85Decode /FlateDecode]",
        &data,
    )]);
    refused(&file, STREAM_CAP);
}

#[test]
fn a_bomb_in_an_lzw_object_stream_is_refused() {
    let data = weezl::encode::Encoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8)
        .encode(&objects(STREAM_CAP + 1))
        .unwrap();
    refused(
        &classic(&[object_stream("/Filter /LZWDecode", &data)]),
        STREAM_CAP,
    );
}

#[test]
fn a_predictor_row_past_the_limit_is_refused() {
    let extra = format!(
        "/Filter /FlateDecode /DecodeParms << /Predictor 12 /Columns {} >>",
        STREAM_CAP + 1
    );
    refused(
        &classic(&[object_stream(&extra, &flate(&objects(64)))]),
        STREAM_CAP,
    );
}

/// lopdf inflates an object stream once for each reference that reaches it.
#[test]
fn many_references_to_one_object_stream_count_each_time() {
    let (out, mut offsets) = body(&[object_stream(
        "/Filter /FlateDecode",
        &flate(&objects(60 * MIB)),
    )]);
    offsets.extend([offsets[3]; 4]);
    refused(&table(out, &offsets, ""), FILE_CAP);
}

/// An owner password only file, which lopdf opens and whose object streams it then inflates.
#[test]
fn a_bomb_in_an_encrypted_object_stream_is_refused() {
    use lopdf::{
        Document, EncryptionState, EncryptionVersion, Object, Permissions, Stream, StringFormat,
        dictionary,
    };
    let mut doc = Document::with_version("1.6");
    let pages = doc.new_object_id();
    doc.objects.insert(
        pages,
        Object::Dictionary(dictionary! { "Type" => "Pages", "Kids" => vec![], "Count" => 0 }),
    );
    let root = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages });
    // lopdf's writer drops object streams, so it is saved under another name and renamed.
    doc.add_object(Stream::new(
        dictionary! { "Type" => "ObjStx", "N" => 1, "First" => 5, "Filter" => "FlateDecode" },
        flate(&objects(STREAM_CAP + 1)),
    ));
    doc.trailer.set("Root", root);
    let id = Object::String(vec![7; 16], StringFormat::Hexadecimal);
    doc.trailer.set("ID", vec![id.clone(), id]);
    let state = EncryptionState::try_from(EncryptionVersion::V2 {
        document: &doc,
        owner_password: "owner",
        user_password: "",
        key_length: 128,
        permissions: Permissions::all(),
    })
    .unwrap();
    doc.encrypt(&state).unwrap();
    let mut file = Vec::new();
    doc.save_to(&mut file).unwrap();
    let at = file.windows(6).position(|w| w == b"ObjStx").unwrap();
    file[at..at + 6].copy_from_slice(b"ObjStm");
    refused(&file, STREAM_CAP);
}

#[test]
fn the_layer_manifest_refuses_a_bomb() {
    match pdf_manifest(&bomb_object_stream()) {
        Err(PdfLayersError::Read(why)) => assert!(why.contains(&STREAM_CAP.to_string()), "{why}"),
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_readers_that_take_a_path_refuse_a_bomb() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bomb.pdf");
    std::fs::write(&path, bomb_object_stream()).unwrap();
    let over = |e: PdfError| {
        assert!(
            matches!(e, PdfError::DecompressionLimitExceeded { limit } if limit == STREAM_CAP),
            "{e:?}"
        );
    };
    over(pdf_info(&path).map(drop).unwrap_err());
    over(page_rotate(&path, 1).map(drop).unwrap_err());
    over(extract_page_image(&path, 1).map(drop).unwrap_err());
    let decode = extract_page_image_with_password(&path, 1, "")
        .map(drop)
        .unwrap_err();
    assert!(
        decode.to_string().contains(&STREAM_CAP.to_string()),
        "{decode}"
    );
}
