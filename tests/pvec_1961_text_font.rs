#![cfg(feature = "pvec-write")]

use libviprs::pvec::pdf_page_to_pvec;
use libviprs::pvec::pdf_vector::{PdfVectorLimits, PdfVectorPage, extract_page_paths_from_bytes};
use lopdf::content::Content;
use lopdf::{Dictionary, Document, Object, Stream, dictionary};
use pvec_capabilities::CapabilityId;
use pvec_facade::PvecReader;
use pvec_facade::components::{TextFontStream, TextStream};

const TEXT_FONT: CapabilityId = CapabilityId::new(32);
const SANS: u8 = 1;
const BOLD: u8 = 1;
const ITALIC: u8 = 2;
const NARROW: u8 = 4;

const FOUR_FONTS: [(&str, &str); 4] = [
    ("F1", "ABCDEF+ArialNarrow"),
    ("F2", "ArialMT"),
    ("F3", "Arial-ItalicMT"),
    ("F4", "ArialNarrow-Bold"),
];

const SHEET: &str = "10 10 m 600 10 l S \
    BT /F1 10 Tf 72 700 Td (GRID A) Tj ET \
    BT /F2 10 Tf 72 680 Td (Room 101) Tj ET \
    BT /F2 10 Tf 72 660 Td (Room 102) Tj ET \
    BT /F3 10 Tf 72 640 Td (see detail) Tj ET \
    BT /F4 10 Tf 72 620 Td (MASTER FLOOR PLAN) Tj ET \
    BT /F1 10 Tf 72 600 Td (GRID B) Tj ET";

#[derive(Debug, Clone, PartialEq)]
struct Face {
    class: u8,
    flags: u8,
    weight: u16,
    width: u16,
    name: String,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Run {
    first: u32,
    count: u32,
    face: u32,
}

fn pdf(fonts: &[(&str, Option<&str>)], content: &str) -> Vec<u8> {
    let mut doc = Document::with_version("1.7");
    let pages_id = doc.new_object_id();
    let content = doc.add_object(Stream::new(Dictionary::new(), content.as_bytes().to_vec()));
    let mut font_resources = Dictionary::new();
    for (key, base_font) in fonts {
        let mut font = dictionary! { "Type" => "Font", "Subtype" => "Type1" };
        if let Some(base_font) = base_font {
            font.set("BaseFont", Object::Name(base_font.as_bytes().to_vec()));
        }
        font_resources.set(key.as_bytes().to_vec(), doc.add_object(font));
    }
    let page = doc.add_object(dictionary! {
        "Type" => "Page", "Parent" => pages_id,
        "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
        "Contents" => content,
        "Resources" => dictionary! { "Font" => font_resources },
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

fn page(pdf: &[u8]) -> PdfVectorPage {
    extract_page_paths_from_bytes(pdf, 1, &PdfVectorLimits::default()).unwrap()
}

fn named(fonts: &[(&'static str, &'static str)]) -> Vec<(&'static str, Option<&'static str>)> {
    fonts.iter().map(|&(key, name)| (key, Some(name))).collect()
}

fn unnamed(fonts: &[(&'static str, &'static str)]) -> Vec<(&'static str, Option<&'static str>)> {
    fonts.iter().map(|&(key, _)| (key, None)).collect()
}

fn streams(bytes: &[u8]) -> Vec<(CapabilityId, Vec<u8>)> {
    let (streams, skipped) = PvecReader::open(bytes.to_vec()).unwrap().streams().unwrap();
    assert!(skipped.is_empty(), "the reader skipped {skipped:?}");
    streams
        .into_iter()
        .map(|stream| (stream.capability, stream.payload))
        .collect()
}

fn text_records(bytes: &[u8]) -> Vec<String> {
    let (_, payload) = streams(bytes)
        .into_iter()
        .find(|(capability, _)| *capability == TextStream::CAPABILITY)
        .expect("no text stream");
    TextStream::decode(&payload)
        .unwrap()
        .records
        .into_iter()
        .map(|record| record.text)
        .collect()
}

fn text_font(bytes: &[u8]) -> Option<(Vec<Face>, Vec<Run>)> {
    let (_, payload) = streams(bytes)
        .into_iter()
        .find(|(capability, _)| *capability == TEXT_FONT)?;
    let (_, text_payload) = streams(bytes)
        .into_iter()
        .find(|(capability, _)| *capability == TextStream::CAPABILITY)
        .expect("no text stream");
    let decoded = TextFontStream::decode(&payload).expect("pvec cannot decode stream 32");
    decoded
        .validate(&TextStream::decode(&text_payload).unwrap())
        .expect("stream 32 does not validate against the text stream");
    let mut at = 0usize;
    let mut take = |n: usize| {
        let bytes = payload[at..at + n].to_vec();
        at += n;
        bytes
    };
    let u16_at = |b: &[u8]| u16::from_le_bytes([b[0], b[1]]);
    let u32_at = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let header = take(8);
    let (face_count, run_count) = (u32_at(&header[0..4]), u32_at(&header[4..8]));
    let mut faces = Vec::new();
    for _ in 0..face_count {
        let fixed = take(8);
        let name = take(usize::from(u16_at(&fixed[6..8])));
        faces.push(Face {
            class: fixed[0],
            flags: fixed[1],
            weight: u16_at(&fixed[2..4]),
            width: u16_at(&fixed[4..6]),
            name: String::from_utf8(name).unwrap(),
        });
    }
    let mut runs = Vec::new();
    for _ in 0..run_count {
        let run = take(12);
        runs.push(Run {
            first: u32_at(&run[0..4]),
            count: u32_at(&run[4..8]),
            face: u32_at(&run[8..12]),
        });
    }
    assert_eq!(at, payload.len(), "stream 32 has bytes after its last run");
    assert_eq!(decoded.faces.len(), faces.len());
    assert_eq!(decoded.runs.len(), runs.len());
    for (read, own) in decoded.faces.iter().zip(&faces) {
        assert_eq!(read.name, own.name);
        assert_eq!(
            u8::from(read.bold) | u8::from(read.italic) << 1 | u8::from(read.narrow) << 2,
            own.flags
        );
        assert_eq!((read.weight, read.width), (own.weight, own.width));
    }
    for (read, own) in decoded.runs.iter().zip(&runs) {
        assert_eq!(
            (read.first, read.count, read.face),
            (own.first, own.count, own.face)
        );
    }
    Some((faces, runs))
}

fn face_of_record(runs: &[Run], record: u32) -> Option<u32> {
    runs.iter()
        .find(|run| (run.first..run.first + run.count).contains(&record))
        .map(|run| run.face)
}

fn base_fonts_of_shown_text(pdf: &[u8]) -> Vec<String> {
    let doc = Document::load_mem(pdf).unwrap();
    let page_id = *doc.get_pages().get(&1).unwrap();
    let fonts = doc.get_page_fonts(page_id).unwrap();
    let content = Content::decode(&doc.get_page_content(page_id).unwrap()).unwrap();
    let mut current = None;
    let mut shown = Vec::new();
    for operation in content.operations {
        match operation.operator.as_str() {
            "Tf" => {
                current = operation
                    .operands
                    .first()
                    .and_then(|o| o.as_name().ok())
                    .map(<[u8]>::to_vec)
            }
            "Tj" | "TJ" | "'" | "\"" => {
                let font = fonts.get(current.as_ref().unwrap()).unwrap();
                let base = font.get(b"BaseFont").unwrap().as_name().unwrap();
                let base = String::from_utf8(base.to_vec()).unwrap();
                let stripped = match base.split_once('+') {
                    Some((tag, rest))
                        if tag.len() == 6 && tag.bytes().all(|b| b.is_ascii_uppercase()) =>
                    {
                        rest.to_owned()
                    }
                    _ => base,
                };
                shown.push(stripped);
            }
            _ => {}
        }
    }
    shown
}

fn sheet() -> (Vec<u8>, Vec<u8>) {
    let pdf = pdf(&named(&FOUR_FONTS), SHEET);
    let bytes = pdf_page_to_pvec(&page(&pdf), "libviprs-1961", "1").unwrap();
    (pdf, bytes)
}

#[test]
fn the_four_font_sheet_gives_four_faces_in_first_use_order() {
    let (_, bytes) = sheet();
    let (faces, _) = text_font(&bytes).expect("no text_font stream (capability 32)");
    assert_eq!(
        faces,
        vec![
            Face {
                class: SANS,
                flags: NARROW,
                weight: 0,
                width: 0,
                name: "ArialNarrow".into()
            },
            Face {
                class: SANS,
                flags: 0,
                weight: 0,
                width: 0,
                name: "ArialMT".into()
            },
            Face {
                class: SANS,
                flags: ITALIC,
                weight: 0,
                width: 0,
                name: "Arial-ItalicMT".into()
            },
            Face {
                class: SANS,
                flags: BOLD | NARROW,
                weight: 0,
                width: 0,
                name: "ArialNarrow-Bold".into()
            },
        ]
    );
}

#[test]
fn the_runs_are_merged_and_cover_every_text_record() {
    let (_, bytes) = sheet();
    let (_, runs) = text_font(&bytes).expect("no text_font stream (capability 32)");
    assert_eq!(
        runs,
        vec![
            Run {
                first: 0,
                count: 1,
                face: 0
            },
            Run {
                first: 1,
                count: 2,
                face: 1
            },
            Run {
                first: 3,
                count: 1,
                face: 2
            },
            Run {
                first: 4,
                count: 1,
                face: 3
            },
            Run {
                first: 5,
                count: 1,
                face: 0
            },
        ]
    );
    let records = text_records(&bytes).len() as u32;
    assert_eq!(records, 6);
    for record in 0..records {
        assert!(
            face_of_record(&runs, record).is_some(),
            "record {record} has no face"
        );
    }
}

#[test]
fn every_record_has_the_face_of_the_tf_it_was_shown_under() {
    let (pdf, bytes) = sheet();
    let (faces, runs) = text_font(&bytes).expect("no text_font stream (capability 32)");
    let records = text_records(&bytes);
    let shown = base_fonts_of_shown_text(&pdf);
    assert_eq!(records.len(), shown.len(), "{records:?} against {shown:?}");
    for (record, base_font) in shown.iter().enumerate() {
        let face = face_of_record(&runs, record as u32)
            .unwrap_or_else(|| panic!("record {record} ({}) has no face", records[record]));
        assert_eq!(
            &faces[face as usize].name, base_font,
            "record {record} ({})",
            records[record]
        );
    }
}

#[test]
fn every_other_stream_is_byte_identical_to_the_artifact_without_fonts() {
    let (_, with_fonts) = sheet();
    let without = pdf_page_to_pvec(
        &page(&pdf(&unnamed(&FOUR_FONTS), SHEET)),
        "libviprs-1961",
        "1",
    )
    .unwrap();
    assert!(
        text_font(&with_fonts).is_some(),
        "no text_font stream (capability 32)"
    );
    let others: Vec<_> = streams(&with_fonts)
        .into_iter()
        .filter(|(capability, _)| *capability != TEXT_FONT)
        .collect();
    assert_eq!(others, streams(&without));
}

#[test]
fn a_page_with_one_font_gives_one_face_and_one_run() {
    let content = "10 10 m 600 10 l S \
        BT /F2 10 Tf 72 700 Td (one) Tj ET \
        BT /F2 12 Tf 72 680 Td (two) Tj ET \
        BT /F2 10 Tf 72 660 Td (three) Tj ET";
    let bytes = pdf_page_to_pvec(
        &page(&pdf(&named(&FOUR_FONTS[1..2]), content)),
        "libviprs-1961",
        "1",
    )
    .unwrap();
    let (faces, runs) = text_font(&bytes).expect("no text_font stream (capability 32)");
    assert_eq!(faces.len(), 1, "{faces:?}");
    assert_eq!(faces[0].name, "ArialMT");
    assert_eq!(
        runs,
        vec![Run {
            first: 0,
            count: 3,
            face: 0
        }]
    );
}

#[test]
fn a_page_whose_fonts_state_nothing_gives_no_text_font_stream() {
    let bytes = pdf_page_to_pvec(
        &page(&pdf(&unnamed(&FOUR_FONTS), SHEET)),
        "libviprs-1961",
        "1",
    )
    .unwrap();
    assert_eq!(text_records(&bytes).len(), 6);
    assert_eq!(text_font(&bytes), None);
}

#[test]
fn records_with_nothing_stated_are_left_out_of_the_runs() {
    let fonts = [("F1", Some("ArialMT")), ("F2", None)];
    let content = "10 10 m 600 10 l S \
        BT /F2 10 Tf 72 700 Td (nothing) Tj ET \
        BT /F1 10 Tf 72 680 Td (arial) Tj ET \
        BT /F2 10 Tf 72 660 Td (nothing again) Tj ET";
    let bytes = pdf_page_to_pvec(&page(&pdf(&fonts, content)), "libviprs-1961", "1").unwrap();
    let (faces, runs) = text_font(&bytes).expect("no text_font stream (capability 32)");
    assert_eq!(faces.len(), 1, "{faces:?}");
    assert_eq!(
        runs,
        vec![Run {
            first: 1,
            count: 1,
            face: 0
        }]
    );
}

#[test]
fn the_run_cut_at_4096_bytes_still_gets_its_face() {
    let long = "x".repeat(5000);
    let content = format!("10 10 m 600 10 l S BT /F4 1 Tf 0 700 Td ({long}) Tj ET");
    let bytes = pdf_page_to_pvec(
        &page(&pdf(&named(&FOUR_FONTS), &content)),
        "libviprs-1961",
        "1",
    )
    .unwrap();
    let records = text_records(&bytes);
    assert_eq!(records.len(), 1);
    assert_eq!(records[0].len(), 4096);
    let (faces, runs) = text_font(&bytes).expect("no text_font stream (capability 32)");
    assert_eq!(
        runs,
        vec![Run {
            first: 0,
            count: 1,
            face: 0
        }]
    );
    assert_eq!(faces[0].name, "ArialNarrow-Bold");
    assert_eq!(faces[0].flags, BOLD | NARROW);
}

#[test]
fn the_same_page_twice_gives_the_same_bytes() {
    let (_, first) = sheet();
    let (_, second) = sheet();
    assert_eq!(first, second);
}

#[test]
fn a_base_font_that_cleans_to_nothing_states_nothing() {
    let fonts = [("F1", Some("ABCDEF+")), ("F2", Some("\u{1}\u{2}"))];
    let content = "10 10 m 600 10 l S \
        BT /F1 10 Tf 72 700 Td (tag only) Tj ET \
        BT /F2 10 Tf 72 680 Td (controls only) Tj ET";
    let bytes = pdf_page_to_pvec(&page(&pdf(&fonts, content)), "libviprs-1961", "1").unwrap();
    assert_eq!(text_records(&bytes).len(), 2);
    assert_eq!(text_font(&bytes), None);
}

fn distinct_faces(count: usize) -> Vec<u8> {
    let keys: Vec<String> = (0..count).map(|k| format!("K{k}")).collect();
    let names: Vec<String> = (0..count).map(|k| format!("Face{k:04}")).collect();
    let fonts: Vec<(&str, Option<&str>)> = keys
        .iter()
        .zip(&names)
        .map(|(key, name)| (key.as_str(), Some(name.as_str())))
        .collect();
    let mut content = String::from("10 10 m 600 10 l S");
    for key in &keys {
        content.push_str(&format!(" BT /{key} 10 Tf 72 700 Td (t) Tj ET"));
    }
    pdf_page_to_pvec(&page(&pdf(&fonts, &content)), "libviprs-1961", "1").unwrap()
}

#[test]
fn the_face_table_stops_at_4096_and_the_next_record_gets_no_run() {
    for count in [4095usize, 4096, 4097] {
        let bytes = distinct_faces(count);
        assert_eq!(text_records(&bytes).len(), count);
        let (faces, runs) = text_font(&bytes).expect("no text_font stream (capability 32)");
        assert_eq!(faces.len(), count.min(4096), "{count} fonts");
        assert_eq!(runs.len(), count.min(4096), "{count} fonts");
        assert_eq!(
            face_of_record(&runs, count as u32 - 1).is_some(),
            count <= 4096,
            "{count} fonts"
        );
    }
}
