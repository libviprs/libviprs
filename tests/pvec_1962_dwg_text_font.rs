#![cfg(feature = "pvec-convert")]

use std::fs;
use std::path::PathBuf;

use acadrust::entities::Text;
use acadrust::tables::TextStyle;
use acadrust::{CadDocument, DwgWriter, DxfWriter, EntityType, Vector3};
use libviprs::cad::CadSource;
use libviprs::pvec::SourceUnit;
use libviprs::pvec::components::StreamSelection;
use libviprs::pvec::publish::open_published;
use libviprs::pvec_convert::PvecConversion;
use pvec_capabilities::CapabilityId;
use pvec_facade::components::TextStream;

const TEXT_FONT: CapabilityId = CapabilityId::new(32);
const STROKE: u8 = 6;
const BOLD: u8 = 1;
const ITALIC: u8 = 2;
const NARROW: u8 = 4;
const TRUE_TYPE_BOLD: i32 = 0x0200_0000;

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

struct Converted {
    texts: Vec<String>,
    font: Option<(Vec<Face>, Vec<Run>)>,
}

impl Converted {
    fn face_of(&self, text: &str) -> Option<&Face> {
        let record = self
            .texts
            .iter()
            .position(|t| t == text)
            .unwrap_or_else(|| panic!("no record {text:?} in {:?}", self.texts))
            as u32;
        let (faces, runs) = self.font.as_ref()?;
        runs.iter()
            .find(|run| (run.first..run.first + run.count).contains(&record))
            .map(|run| &faces[run.face as usize])
    }
}

fn decode_text_font(payload: &[u8]) -> (Vec<Face>, Vec<Run>) {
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
    (faces, runs)
}

fn convert(tag: &str, bytes: &[u8]) -> Converted {
    let dir = std::env::temp_dir().join(format!("libviprs-1962-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let dest: PathBuf = dir.join("o.pvec");
    PvecConversion::new(CadSource::Bytes(bytes), &dest)
        .unit(SourceUnit::Millimeters)
        .components(StreamSelection {
            line_style: true,
            ..StreamSelection::NONE
        })
        .annotations(true)
        .convert()
        .unwrap();
    let reader = open_published(&dest).unwrap();
    let (streams, skipped) = reader.streams().unwrap();
    assert!(skipped.is_empty(), "the reader skipped {skipped:?}");
    let texts = streams
        .iter()
        .find(|s| s.capability == TextStream::CAPABILITY)
        .map(|s| TextStream::decode(&s.payload).unwrap().records)
        .unwrap_or_default()
        .into_iter()
        .map(|record| record.text)
        .collect();
    let font = streams
        .iter()
        .find(|s| s.capability == TEXT_FONT)
        .map(|s| decode_text_font(&s.payload));
    let _ = fs::remove_dir_all(dir);
    Converted { texts, font }
}

fn true_type(name: &str, bits: i32) -> TextStyle {
    let mut style = TextStyle::new(name);
    style.font_file = "arial.ttf".into();
    style.true_type_font = "Arial".into();
    style.true_type_font_flags |= bits;
    style
}

fn text(doc: &mut CadDocument, value: &str, y: f64, style: &str, width_factor: f64) {
    let mut text = Text::with_value(value, Vector3::new(0.0, y, 0.0)).with_height(2.5);
    text.style = style.into();
    text.width_factor = width_factor;
    doc.add_entity(EntityType::Text(text)).unwrap();
}

fn frame(doc: &mut CadDocument) {
    doc.add_entity(EntityType::Line(acadrust::entities::Line::from_points(
        Vector3::new(-500.0, -500.0, 0.0),
        Vector3::new(500.0, 500.0, 0.0),
    )))
    .unwrap();
}

fn three_styles() -> CadDocument {
    let mut doc = CadDocument::new();
    frame(&mut doc);
    let mut shx = TextStyle::new("ROMANS");
    shx.font_file = "romans.shx".into();
    doc.text_styles.add(shx).unwrap();
    doc.text_styles
        .add(true_type("ARIAL BOLD", TRUE_TYPE_BOLD))
        .unwrap();
    let mut narrow = true_type("ARIAL NARROW", 0);
    narrow.width_factor = 0.8;
    doc.text_styles.add(narrow).unwrap();
    text(&mut doc, "SHX LABEL", 0.0, "ROMANS", 1.0);
    text(&mut doc, "BOLD TITLE", 10.0, "ARIAL BOLD", 1.0);
    text(&mut doc, "NARROW NOTE", 20.0, "ARIAL NARROW", 0.8);
    text(&mut doc, "PLAIN", 30.0, "Standard", 1.0);
    doc
}

fn dwg(doc: &CadDocument) -> Vec<u8> {
    DwgWriter::write_to_vec(doc).unwrap()
}

fn dxf(doc: &CadDocument) -> Vec<u8> {
    DxfWriter::new(doc).write_to_vec().unwrap()
}

fn assert_three_faces(converted: &Converted) {
    let (faces, _) = converted
        .font
        .as_ref()
        .expect("no text_font stream (capability 32)");
    assert_eq!(faces.len(), 3, "{faces:?}");
    let shx = converted
        .face_of("SHX LABEL")
        .expect("the SHX text has no face");
    assert_eq!(shx.class, STROKE, "{shx:?}");
    assert_eq!(shx.flags, 0, "{shx:?}");
    assert_eq!(shx.name, "romans", "{shx:?}");
    let bold = converted
        .face_of("BOLD TITLE")
        .expect("the bold text has no face");
    assert_ne!(bold.class, STROKE, "{bold:?}");
    assert_eq!(bold.flags, BOLD, "{bold:?}");
    assert_eq!(bold.name, "Arial", "{bold:?}");
    let narrow = converted
        .face_of("NARROW NOTE")
        .expect("the narrow text has no face");
    assert_ne!(narrow.class, STROKE, "{narrow:?}");
    assert_eq!(narrow.flags, NARROW, "{narrow:?}");
    assert_eq!(narrow.width, 80, "{narrow:?}");
    assert_eq!(narrow.name, "Arial", "{narrow:?}");
    assert_eq!(
        converted.face_of("PLAIN"),
        None,
        "the default style states nothing"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_dwg_with_three_styles_gives_stroke_bold_and_narrow_faces() {
    assert_three_faces(&convert("dwg", &dwg(&three_styles())));
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_dxf_with_three_styles_gives_stroke_bold_and_narrow_faces() {
    assert_three_faces(&convert("dxf", &dxf(&three_styles())));
}

#[test]
#[cfg_attr(miri, ignore)]
fn an_oblique_style_is_italic() {
    let mut doc = CadDocument::new();
    frame(&mut doc);
    let mut slanted = true_type("SLANTED", 0);
    slanted.oblique_angle = 15f64.to_radians();
    doc.text_styles.add(slanted).unwrap();
    let mut note = Text::with_value("SLANTED NOTE", Vector3::new(0.0, 0.0, 0.0)).with_height(2.5);
    note.style = "SLANTED".into();
    note.oblique_angle = 15f64.to_radians();
    doc.add_entity(EntityType::Text(note)).unwrap();
    for converted in [
        convert("oblique-dwg", &dwg(&doc)),
        convert("oblique-dxf", &dxf(&doc)),
    ] {
        let face = converted
            .face_of("SLANTED NOTE")
            .expect("the oblique text has no face");
        assert_eq!(face.flags, ITALIC, "{face:?}");
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_drawing_whose_text_all_uses_the_default_style_gives_no_text_font_stream() {
    let mut doc = CadDocument::new();
    frame(&mut doc);
    text(&mut doc, "PLAIN", 0.0, "Standard", 1.0);
    text(&mut doc, "PLAIN TOO", 10.0, "Standard", 1.0);
    for converted in [
        convert("plain-dwg", &dwg(&doc)),
        convert("plain-dxf", &dxf(&doc)),
    ] {
        assert_eq!(converted.texts.len(), 2, "{:?}", converted.texts);
        assert_eq!(converted.font, None);
    }
}

fn hostile_style(family: &str) -> CadDocument {
    let mut doc = CadDocument::new();
    frame(&mut doc);
    let mut style = TextStyle::new("HOSTILE");
    style.font_file = "arial.ttf".into();
    style.true_type_font = family.into();
    doc.text_styles.add(style).unwrap();
    text(&mut doc, "HOSTILE NOTE", 0.0, "HOSTILE", 1.0);
    doc
}

#[test]
#[cfg_attr(miri, ignore)]
fn an_arabic_letter_mark_in_a_family_name_is_dropped_and_the_drawing_still_converts() {
    let doc = hostile_style("Arial\u{061c}Narrow");
    for converted in [
        convert("alm-dwg", &dwg(&doc)),
        convert("alm-dxf", &dxf(&doc)),
    ] {
        let face = converted
            .face_of("HOSTILE NOTE")
            .expect("the text has no face");
        assert_eq!(face.name, "ArialNarrow", "{face:?}");
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn bidi_and_replacement_characters_are_dropped_from_a_family_name() {
    let doc = hostile_style("Ar\u{202e}ial\u{2066}\u{fffd}Narrow\u{200f}");
    for converted in [
        convert("bidi-dwg", &dwg(&doc)),
        convert("bidi-dxf", &dxf(&doc)),
    ] {
        let face = converted
            .face_of("HOSTILE NOTE")
            .expect("the text has no face");
        assert_eq!(face.name, "ArialNarrow", "{face:?}");
    }
}

fn both(tag: &str, doc: &CadDocument) -> [Converted; 2] {
    [
        convert(&format!("{tag}-dwg"), &dwg(doc)),
        convert(&format!("{tag}-dxf"), &dxf(doc)),
    ]
}

fn styled(doc: &mut CadDocument, style: &str, value: &str, y: f64) {
    text(doc, value, y, style, 1.0);
}

fn family_style(doc: &mut CadDocument, name: &str, family: &str) {
    let mut style = TextStyle::new(name);
    style.font_file = "arial.ttf".into();
    style.true_type_font = family.into();
    doc.text_styles.add(style).unwrap();
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_family_name_is_cut_at_127_bytes_on_a_character_boundary() {
    let cases = [
        ("n126", "a".repeat(126), "a".repeat(126)),
        ("n127", "a".repeat(127), "a".repeat(127)),
        ("n128", "a".repeat(128), "a".repeat(127)),
        (
            "fits",
            format!("{}\u{e9}", "a".repeat(125)),
            format!("{}\u{e9}", "a".repeat(125)),
        ),
        (
            "straddle",
            format!("{}\u{e9}", "a".repeat(126)),
            "a".repeat(126),
        ),
    ];
    let mut doc = CadDocument::new();
    frame(&mut doc);
    for (index, (label, family, _)) in cases.iter().enumerate() {
        family_style(&mut doc, &label.to_uppercase(), family);
        styled(&mut doc, &label.to_uppercase(), label, index as f64 * 10.0);
    }
    for converted in both("cut", &doc) {
        for (label, _, expected) in &cases {
            let face = converted.face_of(label).expect("the text has no face");
            assert_eq!(&face.name, expected, "{label}");
            assert!(face.name.len() <= 127, "{label}");
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn control_characters_are_dropped_from_a_family_name() {
    let mut doc = CadDocument::new();
    frame(&mut doc);
    family_style(&mut doc, "CONTROLS", "Ar\u{1}ial\u{7}\u{7f}Narrow");
    styled(&mut doc, "CONTROLS", "CONTROL NOTE", 0.0);
    for converted in both("controls", &doc) {
        let face = converted
            .face_of("CONTROL NOTE")
            .expect("the text has no face");
        assert_eq!(face.name, "ArialNarrow", "{face:?}");
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn width_factors_at_and_around_the_narrow_and_width_limits() {
    let cases = [
        (0.90, NARROW, 90),
        (0.91, 0, 91),
        (0.25, NARROW, 25),
        (0.24, NARROW, 0),
        (4.0, 0, 400),
        (4.01, 0, 0),
        (1.0, 0, 0),
        (0.0, 0, 0),
        (-1.0, 0, 0),
        (f64::NAN, 0, 0),
    ];
    let mut doc = CadDocument::new();
    frame(&mut doc);
    doc.text_styles.add(true_type("ARIAL", 0)).unwrap();
    for (index, (factor, _, _)) in cases.iter().enumerate() {
        text(
            &mut doc,
            &format!("W{index}"),
            index as f64 * 10.0,
            "ARIAL",
            *factor,
        );
    }
    for converted in both("widths", &doc) {
        for (index, (factor, flags, width)) in cases.iter().enumerate() {
            let face = converted
                .face_of(&format!("W{index}"))
                .expect("the text has no face");
            assert_eq!(
                (face.flags, face.width),
                (*flags, *width),
                "factor {factor}"
            );
            assert_eq!(face.name, "Arial", "factor {factor}");
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn an_shx_file_given_with_a_directory_is_named_by_its_stem() {
    let mut doc = CadDocument::new();
    frame(&mut doc);
    for (index, (style, path)) in [
        ("WIN", "C:\\fonts\\romans.shx"),
        ("UNIX", "fonts/romans.shx"),
    ]
    .into_iter()
    .enumerate()
    {
        let mut shx = TextStyle::new(style);
        shx.font_file = path.into();
        doc.text_styles.add(shx).unwrap();
        styled(
            &mut doc,
            style,
            &format!("{style} NOTE"),
            index as f64 * 10.0,
        );
    }
    for converted in both("dirs", &doc) {
        for style in ["WIN", "UNIX"] {
            let face = converted
                .face_of(&format!("{style} NOTE"))
                .expect("the text has no face");
            assert_eq!(
                (face.class, face.name.as_str()),
                (STROKE, "romans"),
                "{style}"
            );
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_face_table_stops_at_4096_styles_and_the_next_text_gets_no_face() {
    for count in [4096usize, 4097] {
        let mut doc = CadDocument::new();
        frame(&mut doc);
        for index in 0..count {
            let mut shx = TextStyle::new(format!("S{index}"));
            shx.font_file = format!("f{index}.shx");
            doc.text_styles.add(shx).unwrap();
            styled(
                &mut doc,
                &format!("S{index}"),
                &format!("T{index}"),
                index as f64,
            );
        }
        let converted = convert(&format!("cap{count}"), &dwg(&doc));
        let (faces, runs) = converted.font.as_ref().expect("no text_font stream");
        assert_eq!(faces.len(), 4096, "{count} styles");
        assert_eq!(runs.len(), 4096, "{count} styles");
        assert_eq!(
            converted.face_of(&format!("T{}", count - 1)).is_some(),
            count == 4096,
            "{count} styles"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_style_with_no_font_states_nothing() {
    let mut doc = CadDocument::new();
    frame(&mut doc);
    let mut blank = TextStyle::new("BLANK");
    blank.font_file = String::new();
    doc.text_styles.add(blank).unwrap();
    styled(&mut doc, "BLANK", "BLANK NOTE", 0.0);
    for converted in both("blank", &doc) {
        assert_eq!(converted.texts.len(), 1, "{:?}", converted.texts);
        assert_eq!(converted.font, None);
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_standard_style_with_a_width_factor_or_an_oblique_states_something() {
    let mut doc = CadDocument::new();
    frame(&mut doc);
    text(&mut doc, "SQUEEZED", 0.0, "Standard", 0.8);
    let mut slanted = Text::with_value("SLANTED", Vector3::new(0.0, 10.0, 0.0)).with_height(2.5);
    slanted.style = "Standard".into();
    slanted.oblique_angle = 15f64.to_radians();
    doc.add_entity(EntityType::Text(slanted)).unwrap();
    for converted in both("standard", &doc) {
        let squeezed = converted
            .face_of("SQUEEZED")
            .expect("no face for the narrow text");
        assert_eq!(
            (squeezed.flags, squeezed.width),
            (NARROW, 80),
            "{squeezed:?}"
        );
        let slanted = converted
            .face_of("SLANTED")
            .expect("no face for the oblique text");
        assert_eq!(slanted.flags, ITALIC, "{slanted:?}");
    }
}
