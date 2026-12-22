use libviprs::pvec::pdf_vector::{PdfVectorLimits, PdfVectorPage, extract_page_paths_from_bytes};
use libviprs::pvec::{PdfFontClass, PdfFontIdentity};
use lopdf::{Dictionary, Document, Object, Stream, dictionary};

const CMAP: &str = "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
    /CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n\
    1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n\
    1 beginbfchar\n<0001> <0041>\nendbfchar\n\
    endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n";

const TYPE3_CMAP: &str = "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
    1 begincodespacerange\n<00> <FF>\nendcodespacerange\n\
    1 beginbfchar\n<41> <0041>\nendbfchar\n\
    endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n";

enum Font {
    Simple {
        subtype: &'static str,
        base: Option<Vec<u8>>,
        descriptor: Option<Dictionary>,
    },
    Type0 {
        base: &'static str,
        descendant_base: &'static str,
        descriptor: Dictionary,
    },
    Type3,
}

fn simple(base: &str, descriptor: Option<Dictionary>) -> Font {
    Font::Simple {
        subtype: "TrueType",
        base: Some(base.as_bytes().to_vec()),
        descriptor,
    }
}

fn descriptor(name: &str, flags: i64) -> Dictionary {
    dictionary! {
        "Type" => "FontDescriptor", "FontName" => name, "Flags" => flags, "ItalicAngle" => 0,
        "CapHeight" => 716, "StemV" => 80,
    }
}

fn pdf(fonts: Vec<Font>) -> Vec<u8> {
    let mut doc = Document::with_version("1.7");
    let pages_id = doc.new_object_id();
    let mut font_resources = Dictionary::new();
    let mut content = String::new();
    for (i, f) in fonts.into_iter().enumerate() {
        let key = format!("F{i}");
        let y = 20 + 20 * i;
        let id = match f {
            Font::Simple {
                subtype,
                base,
                descriptor,
            } => {
                let mut d = dictionary! {
                    "Type" => "Font", "Subtype" => subtype, "FirstChar" => 65, "LastChar" => 65,
                    "Widths" => vec![600.into()],
                };
                if let Some(b) = base {
                    d.set("BaseFont", Object::Name(b));
                }
                if let Some(desc) = descriptor {
                    d.set("FontDescriptor", doc.add_object(desc));
                }
                content.push_str(&format!("BT /{key} 10 Tf 20 {y} Td (A) Tj ET\n"));
                doc.add_object(d)
            }
            Font::Type0 {
                base,
                descendant_base,
                descriptor,
            } => {
                let desc = doc.add_object(descriptor);
                let cid = doc.add_object(dictionary! {
                    "Type" => "Font", "Subtype" => "CIDFontType2", "BaseFont" => descendant_base,
                    "FontDescriptor" => desc,
                    "CIDSystemInfo" => dictionary! {
                        "Registry" => Object::string_literal("Adobe"),
                        "Ordering" => Object::string_literal("Identity"), "Supplement" => 0,
                    },
                });
                let map = doc.add_object(Stream::new(Dictionary::new(), CMAP.as_bytes().to_vec()));
                content.push_str(&format!("BT /{key} 10 Tf 20 {y} Td <0001> Tj ET\n"));
                doc.add_object(dictionary! {
                    "Type" => "Font", "Subtype" => "Type0", "BaseFont" => base,
                    "Encoding" => "Identity-H", "DescendantFonts" => vec![cid.into()], "ToUnicode" => map,
                })
            }
            Font::Type3 => {
                let glyph = doc.add_object(Stream::new(Dictionary::new(), b"600 0 d0".to_vec()));
                let map = doc.add_object(Stream::new(
                    Dictionary::new(),
                    TYPE3_CMAP.as_bytes().to_vec(),
                ));
                content.push_str(&format!("BT /{key} 10 Tf 20 {y} Td (A) Tj ET\n"));
                doc.add_object(dictionary! {
                    "Type" => "Font", "Subtype" => "Type3",
                    "FontBBox" => vec![0.into(), 0.into(), 600.into(), 700.into()],
                    "FontMatrix" => vec![Object::Real(0.001), 0.into(), 0.into(), Object::Real(0.001), 0.into(), 0.into()],
                    "CharProcs" => dictionary! { "A" => glyph },
                    "Encoding" => dictionary! { "Type" => "Encoding", "Differences" => vec![65.into(), Object::Name(b"A".to_vec())] },
                    "FirstChar" => 65, "LastChar" => 65, "Widths" => vec![600.into()], "ToUnicode" => map,
                })
            }
        };
        font_resources.set(key, id);
    }
    let content = doc.add_object(Stream::new(Dictionary::new(), content.into_bytes()));
    let page = doc.add_object(dictionary! {
        "Type" => "Page", "Parent" => pages_id,
        "MediaBox" => vec![0.into(), 0.into(), 400.into(), 400.into()],
        "Contents" => content,
        "Resources" => dictionary! { "Font" => font_resources },
    });
    doc.objects.insert(
        pages_id,
        Object::Dictionary(
            dictionary! { "Type" => "Pages", "Kids" => vec![page.into()], "Count" => 1 },
        ),
    );
    let root = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages_id });
    doc.trailer.set("Root", root);
    let mut out = Vec::new();
    doc.save_to(&mut out).unwrap();
    out
}

fn page(fonts: Vec<Font>) -> PdfVectorPage {
    extract_page_paths_from_bytes(&pdf(fonts), 1, &PdfVectorLimits::default()).unwrap()
}

fn fonts_of(fonts: Vec<Font>) -> Vec<Option<PdfFontIdentity>> {
    let n = fonts.len();
    let p = page(fonts);
    assert_eq!(p.texts.len(), n, "every font gives its run");
    let mut texts = p.texts;
    texts.sort_by(|a, b| a.start[1].total_cmp(&b.start[1]));
    texts.into_iter().map(|t| t.font).collect()
}

fn only(font: Font) -> PdfFontIdentity {
    fonts_of(vec![font])
        .remove(0)
        .expect("a font identity is stated")
}

fn style(f: &PdfFontIdentity) -> (PdfFontClass, bool, bool, bool) {
    (f.class, f.bold, f.italic, f.narrow)
}

const SANS: PdfFontClass = PdfFontClass::Sans;

#[test]
fn issue_1960_the_four_fonts_of_the_evidence_sheet() {
    let got = fonts_of(vec![
        simple(
            "ABCDEF+ArialNarrow",
            Some(descriptor("ABCDEF+ArialNarrow", 32)),
        ),
        simple("ArialMT", Some(descriptor("ArialMT", 32))),
        simple(
            "Arial-ItalicMT",
            Some(dictionary! {
                "Type" => "FontDescriptor", "FontName" => "Arial-ItalicMT", "Flags" => 96, "ItalicAngle" => -12,
                "CapHeight" => 716,
            }),
        ),
        simple(
            "GHIJKL+ArialNarrow-Bold",
            Some(descriptor("GHIJKL+ArialNarrow-Bold", 32)),
        ),
    ]);
    let got: Vec<_> = got.into_iter().map(|f| f.expect("stated")).collect();
    assert_eq!(style(&got[0]), (SANS, false, false, true), "ArialNarrow");
    assert_eq!(style(&got[1]), (SANS, false, false, false), "ArialMT");
    assert_eq!(style(&got[2]), (SANS, false, true, false), "Arial-ItalicMT");
    assert_eq!(
        style(&got[3]),
        (SANS, true, false, true),
        "ArialNarrow-Bold"
    );
    let names: Vec<_> = got.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "ArialNarrow",
            "ArialMT",
            "Arial-ItalicMT",
            "ArialNarrow-Bold"
        ]
    );
    assert!(
        got.iter().all(|f| f.weight == 0 && f.width == 0),
        "nothing in the descriptors states a number"
    );
}

#[test]
fn issue_1960_the_subset_tag_is_stripped() {
    let f = only(simple("ABCDEF+ArialNarrow-Bold", None));
    assert_eq!(f.name, "ArialNarrow-Bold");
    assert_eq!(style(&f), (SANS, true, false, true));
    assert_eq!(
        only(simple("ABCDE+Arial", None)).name,
        "ABCDE+Arial",
        "five letters is not a subset tag"
    );
    assert_eq!(
        only(simple("abcdef+Arial", None)).name,
        "abcdef+Arial",
        "lower case is not a subset tag"
    );
}

#[test]
fn issue_1960_names_classify_with_no_descriptor() {
    use PdfFontClass::*;
    for (name, want) in [
        ("Arial,Bold", (Sans, true, false, false)),
        ("Arial-BoldItalicMT", (Sans, true, true, false)),
        ("Helvetica-Oblique", (Sans, false, true, false)),
        ("Times-Roman", (Serif, false, false, false)),
        ("Courier", (Monospace, false, false, false)),
        ("TimesNewRomanPS-BoldMT", (Serif, true, false, false)),
        ("Helvetica-Condensed-Black", (Sans, true, false, true)),
        ("Symbol", (Symbol, false, false, false)),
        ("ZapfDingbats", (Symbol, false, false, false)),
        ("Courier-BoldOblique", (Monospace, true, true, false)),
        ("SomethingElse", (Unknown, false, false, false)),
    ] {
        let f = only(Font::Simple {
            subtype: "Type1",
            base: Some(name.as_bytes().to_vec()),
            descriptor: None,
        });
        assert_eq!(style(&f), want, "{name}");
        assert_eq!(f.name, name);
        assert_eq!(
            (f.weight, f.width),
            (0, 0),
            "{name}: a name states no number"
        );
    }
}

#[test]
fn issue_1960_the_descriptor_wins_over_the_name() {
    let mut d = descriptor("Arial-Bold", 32);
    d.set("FontWeight", 300);
    let f = only(simple("Arial-Bold", Some(d)));
    assert_eq!((f.bold, f.weight), (false, 300));
    let mut d = descriptor("ArialNarrow", 32);
    d.set("FontStretch", "Normal");
    let f = only(simple("ArialNarrow", Some(d)));
    assert_eq!((f.narrow, f.width), (false, 100));
}

#[test]
fn issue_1960_descriptor_numbers_and_flags() {
    use PdfFontClass::*;
    let with = |flags: i64, extra: &[(&str, Object)]| {
        let mut d = descriptor("Plain", flags);
        for (k, v) in extra {
            d.set(*k, v.clone());
        }
        only(simple("Plain", Some(d)))
    };
    let f = with(32, &[("FontWeight", 700.into())]);
    assert_eq!((f.bold, f.weight), (true, 700));
    let f = with(32, &[("FontWeight", 600.into())]);
    assert_eq!((f.bold, f.weight), (true, 600));
    let f = with(32 | (1 << 18), &[]);
    assert_eq!((f.bold, f.weight), (true, 0), "ForceBold");
    let f = with(32 | 64, &[]);
    assert!(f.italic, "the Italic flag");
    let f = with(32, &[("ItalicAngle", Object::Real(-9.5))]);
    assert!(f.italic, "a non-zero italic angle");
    for (stretch, width, narrow) in [
        ("UltraCondensed", 50, true),
        ("ExtraCondensed", 62, true),
        ("Condensed", 75, true),
        ("SemiCondensed", 87, true),
        ("Normal", 100, false),
        ("SemiExpanded", 112, false),
        ("Expanded", 125, false),
        ("ExtraExpanded", 150, false),
        ("UltraExpanded", 200, false),
    ] {
        let f = with(
            32,
            &[("FontStretch", Object::Name(stretch.as_bytes().to_vec()))],
        );
        assert_eq!((f.width, f.narrow), (width, narrow), "{stretch}");
    }
    assert_eq!(
        with(1 | 2, &[]).class,
        Monospace,
        "FixedPitch wins over Serif"
    );
    assert_eq!(with(8 | 2, &[]).class, Script, "Script wins over Serif");
    assert_eq!(with(2, &[]).class, Serif);
    assert_eq!(with(4, &[]).class, Symbol, "Symbolic with no known name");
    assert_eq!(with(32, &[]).class, Unknown);
    let f = only(simple("ArialMT", Some(descriptor("ArialMT", 4))));
    assert_eq!(f.class, Sans, "a known sans name wins over Symbolic");
    let mut d = descriptor("XYZ123", 32);
    d.set("FontFamily", Object::string_literal("Arial Narrow"));
    let f = only(simple("XYZ123", Some(d)));
    assert_eq!(
        (f.class, f.narrow),
        (Sans, true),
        "the family names the font when the base name does not"
    );
}

#[test]
fn issue_1960_a_type0_font_reads_the_descendant_descriptor() {
    let mut d = descriptor("ABCDEF+SampleMono", 1);
    d.set("FontWeight", 700);
    d.set("FontStretch", "Condensed");
    let f = only(Font::Type0 {
        base: "ABCDEF+SampleMono-Identity-H",
        descendant_base: "ABCDEF+SampleMono",
        descriptor: d,
    });
    assert_eq!(style(&f), (PdfFontClass::Monospace, true, false, true));
    assert_eq!((f.weight, f.width), (700, 75));
    assert_eq!(f.name, "SampleMono");
}

#[test]
fn issue_1960_a_hostile_name_comes_out_clean_and_short() {
    let long = [b"Arial".as_slice(), &[b'x'; 295]].concat();
    for raw in [
        b"Arial\x00Bold".to_vec(),
        b"Arial\nBold".to_vec(),
        "Arial\u{202e}Bold".as_bytes().to_vec(),
        "Arial\u{2066}Bold\u{200f}".as_bytes().to_vec(),
        b"Arial\xffBold".to_vec(),
        b"Arial\x7fBold".to_vec(),
        long,
    ] {
        let f = only(Font::Simple {
            subtype: "TrueType",
            base: Some(raw.clone()),
            descriptor: None,
        });
        assert!(f.name.len() <= 127, "{} bytes", f.name.len());
        assert!(f.name.starts_with("Arial"), "{:?}", f.name);
        let bidi = |c: char| matches!(c, '\u{061c}' | '\u{200e}' | '\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}');
        assert!(
            !f.name
                .chars()
                .any(|c| c.is_control() || bidi(c) || c == '\u{fffd}'),
            "{:?}",
            f.name
        );
        assert_eq!(f.class, SANS);
    }
    let cut = only(simple(&"\u{e9}".repeat(100), None));
    assert!(
        cut.name.len() <= 127 && cut.name.chars().all(|c| c == '\u{e9}'),
        "cut on a character boundary"
    );
}

#[test]
fn issue_1960_a_type3_font_and_a_font_with_no_basefont_state_nothing() {
    let got = fonts_of(vec![
        Font::Type3,
        Font::Simple {
            subtype: "TrueType",
            base: None,
            descriptor: Some(descriptor("Arial-Bold", 32)),
        },
    ]);
    assert_eq!(got, vec![None, None]);
    let p = page(vec![Font::Type3]);
    assert_eq!(p.texts[0].text, "A", "the run keeps its text");
}

#[test]
fn issue_1960_a_stated_number_always_agrees_with_its_flag() {
    let mut all = Vec::new();
    for w in [1i64, 100, 300, 599, 600, 900, 1000, 1500, -5] {
        let mut d = descriptor("Arial-Bold", 32);
        d.set("FontWeight", w);
        all.push(only(simple("Arial-Bold", Some(d))));
    }
    for s in ["Condensed", "SemiCondensed", "Normal", "Wide", "Expanded"] {
        let mut d = descriptor("ArialNarrow", 32);
        d.set("FontStretch", Object::Name(s.as_bytes().to_vec()));
        all.push(only(simple("ArialNarrow", Some(d))));
    }
    for f in &all {
        assert!(f.weight <= 1000);
        assert!(f.weight == 0 || f.bold == (f.weight >= 600), "{f:?}");
        assert!(
            f.width == 0 || ((25..=400).contains(&f.width) && f.narrow == (f.width <= 90)),
            "{f:?}"
        );
    }
    assert_eq!(
        (all[7].weight, all[7].bold),
        (0, true),
        "1500 is out of range, so the name decides"
    );
}
