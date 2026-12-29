use super::pdf_vector::{PdfPoint, PdfVectorError, PdfVectorLimits, stream_bytes};
use lopdf::{Dictionary, Document, Object};
use std::collections::BTreeMap;
use std::rc::Rc;

type Matrix = [f64; 6];
const IDENTITY: Matrix = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];

fn then(a: &Matrix, b: &Matrix) -> Matrix {
    [
        a[0] * b[0] + a[1] * b[2],
        a[0] * b[1] + a[1] * b[3],
        a[2] * b[0] + a[3] * b[2],
        a[2] * b[1] + a[3] * b[3],
        a[4] * b[0] + a[5] * b[2] + b[4],
        a[4] * b[1] + a[5] * b[3] + b[5],
    ]
}

fn apply(m: &Matrix, p: PdfPoint) -> PdfPoint {
    [
        m[0] * p[0] + m[2] * p[1] + m[4],
        m[1] * p[0] + m[3] * p[1] + m[5],
    ]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PdfFontClass {
    Unknown,
    Sans,
    Serif,
    Monospace,
    Script,
    Symbol,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PdfFontIdentity {
    pub class: PdfFontClass,
    pub bold: bool,
    pub italic: bool,
    pub narrow: bool,
    pub weight: u16,
    pub width: u16,
    pub name: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PdfTextRun {
    pub text: String,
    pub start: PdfPoint,
    pub end: PdfPoint,
    pub cap_height: f64,
    pub fill_colour: [u8; 3],
    pub sequence: u64,
    pub paint_order: u64,
    pub active_clips: Vec<u64>,
    pub text_clipped: bool,
    pub font: Option<PdfFontIdentity>,
}

struct Font {
    code_bytes: usize,
    vertical: bool,
    to_unicode: BTreeMap<u32, String>,
    latin1: bool,
    first_char: u32,
    widths: Vec<f64>,
    cid_widths: BTreeMap<u32, f64>,
    default_width: f64,
    cap_height: f64,
    identity: Option<PdfFontIdentity>,
}

pub(crate) struct TextContext<'a> {
    pub(crate) ctm: [f64; 6],
    pub(crate) render_mode: i64,
    pub(crate) fill: [u8; 3],
    pub(crate) sequence: u64,
    pub(crate) paint_order: u64,
    pub(crate) active_clips: &'a [u64],
    pub(crate) text_clipped: bool,
}

#[derive(Clone)]
pub(crate) struct TextParams {
    size: f64,
    char_space: f64,
    word_space: f64,
    scale: f64,
    leading: f64,
    rise: f64,
    font: Option<Rc<Font>>,
}

impl Default for TextParams {
    fn default() -> Self {
        Self {
            size: 0.0,
            char_space: 0.0,
            word_space: 0.0,
            scale: 1.0,
            leading: 0.0,
            rise: 0.0,
            font: None,
        }
    }
}

pub(crate) struct TextTracker {
    tm: Matrix,
    tlm: Matrix,
    pub(crate) params: TextParams,
    cache: BTreeMap<(u32, u16), Rc<Font>>,
    limits: PdfVectorLimits,
    font_bytes: u64,
    pub(crate) runs: Vec<PdfTextRun>,
    pub(crate) unrecovered: u32,
}

impl TextTracker {
    pub(crate) fn new(limits: &PdfVectorLimits) -> Self {
        Self {
            tm: IDENTITY,
            tlm: IDENTITY,
            params: TextParams::default(),
            cache: BTreeMap::new(),
            limits: *limits,
            font_bytes: 0,
            runs: Vec::new(),
            unrecovered: 0,
        }
    }

    pub(crate) fn operator(
        &mut self,
        doc: &Document,
        resources: Option<&Dictionary>,
        operator: &str,
        operands: &[Object],
        context: &TextContext,
    ) -> Result<(), PdfVectorError> {
        let num = |i: usize| operands.get(i).and_then(number);
        match operator {
            "BT" => {
                self.tm = IDENTITY;
                self.tlm = IDENTITY;
            }
            "Tc" => self.params.char_space = num(0).unwrap_or(0.0),
            "Tw" => self.params.word_space = num(0).unwrap_or(0.0),
            "Tz" => self.params.scale = num(0).unwrap_or(100.0) / 100.0,
            "TL" => self.params.leading = num(0).unwrap_or(0.0),
            "Ts" => self.params.rise = num(0).unwrap_or(0.0),
            "Tf" => {
                self.params.size = num(1).unwrap_or(0.0);
                self.params.font = self.load_font(doc, resources, operands.first())?;
            }
            "Td" | "TD" => {
                let (tx, ty) = (num(0).unwrap_or(0.0), num(1).unwrap_or(0.0));
                if operator == "TD" {
                    self.params.leading = -ty;
                }
                self.move_line(tx, ty);
            }
            "Tm" => {
                if operands.len() == 6 {
                    let v: Vec<f64> = operands.iter().filter_map(number).collect();
                    if v.len() == 6 {
                        self.tm = [v[0], v[1], v[2], v[3], v[4], v[5]];
                        self.tlm = self.tm;
                    }
                }
            }
            "T*" => self.move_line(0.0, -self.params.leading),
            "Tj" | "TJ" | "'" | "\"" => {
                if operator == "'" || operator == "\"" {
                    if operator == "\"" {
                        self.params.word_space = num(0).unwrap_or(self.params.word_space);
                        self.params.char_space = num(1).unwrap_or(self.params.char_space);
                    }
                    self.move_line(0.0, -self.params.leading);
                }
                self.show(operator, operands, context);
            }
            _ => {}
        }
        Ok(())
    }

    fn move_line(&mut self, tx: f64, ty: f64) {
        self.tlm = then(&[1.0, 0.0, 0.0, 1.0, tx, ty], &self.tlm);
        self.tm = self.tlm;
    }

    fn show(&mut self, operator: &str, operands: &[Object], context: &TextContext) {
        let TextContext {
            ctm,
            render_mode,
            fill,
            sequence,
            paint_order,
            active_clips,
            text_clipped,
        } = *context;
        let Some(font) = self.params.font.clone() else {
            let shown = match operator {
                "TJ" => matches!(operands.first(), Some(Object::Array(items))
                    if items.iter().any(|i| matches!(i, Object::String(b, _) if !b.is_empty()))),
                "\"" => matches!(operands.get(2), Some(Object::String(b, _)) if !b.is_empty()),
                _ => matches!(operands.first(), Some(Object::String(b, _)) if !b.is_empty()),
            };
            if shown && (render_mode == 0 || render_mode == 2) {
                self.unrecovered = self.unrecovered.saturating_add(1);
            }
            return;
        };
        let mut pieces: Vec<(&[u8], f64)> = Vec::new();
        fn strings(o: &Object) -> Option<&[u8]> {
            match o {
                Object::String(bytes, _) => Some(bytes.as_slice()),
                _ => None,
            }
        }
        match operator {
            "TJ" => {
                let Some(Object::Array(items)) = operands.first() else {
                    return;
                };
                for item in items {
                    match (strings(item), number(item)) {
                        (Some(bytes), _) => pieces.push((bytes, 0.0)),
                        (None, Some(n)) => pieces.push((&[], n)),
                        _ => {}
                    }
                }
            }
            "\"" => pieces.extend(operands.get(2).and_then(strings).map(|b| (b, 0.0))),
            _ => pieces.extend(operands.first().and_then(strings).map(|b| (b, 0.0))),
        }
        let mut text = String::new();
        let mut lost = false;
        let mut advance = 0.0;
        let vertical = font.vertical;
        let (fs, th) = (
            self.params.size,
            if vertical { 1.0 } else { self.params.scale },
        );
        for (bytes, kern) in pieces {
            advance -= kern / 1000.0 * fs * th;
            for code in bytes.chunks(font.code_bytes) {
                let code = code.iter().fold(0u32, |acc, b| (acc << 8) | u32::from(*b));
                match font.to_unicode.get(&code) {
                    Some(s) => text.push_str(s),
                    None if font.latin1 => {
                        text.extend(char::from_u32(code).filter(|c| !c.is_control()));
                    }
                    None => lost = true,
                }
                let width = font.width(code);
                let space = if font.code_bytes == 1 && code == 32 {
                    self.params.word_space
                } else {
                    0.0
                };
                advance += if vertical {
                    -fs + self.params.char_space + space
                } else {
                    (width / 1000.0 * fs + self.params.char_space + space) * th
                };
            }
        }
        let visible = render_mode == 0 || render_mode == 2;
        let text = text.trim().to_owned();
        if visible && lost {
            self.unrecovered = self.unrecovered.saturating_add(1);
        }
        let trm = then(&self.tm, &ctm);
        if visible && !text.is_empty() && fs > 0.0 && advance.is_finite() {
            let start = apply(&trm, [0.0, self.params.rise]);
            let end = if vertical {
                apply(&trm, [0.0, self.params.rise + advance])
            } else {
                apply(&trm, [advance, self.params.rise])
            };
            let scale = (trm[2] * trm[2] + trm[3] * trm[3]).sqrt();
            self.runs.push(PdfTextRun {
                text,
                start,
                end,
                cap_height: fs * scale * font.cap_height / 1000.0,
                fill_colour: fill,
                sequence,
                paint_order,
                active_clips: active_clips.to_vec(),
                text_clipped,
                font: font.identity.clone(),
            });
        }
        let (dx, dy) = if vertical {
            (0.0, advance)
        } else {
            (advance, 0.0)
        };
        self.tm = then(&[1.0, 0.0, 0.0, 1.0, dx, dy], &self.tm);
    }

    fn load_font(
        &mut self,
        doc: &Document,
        resources: Option<&Dictionary>,
        name: Option<&Object>,
    ) -> Result<Option<Rc<Font>>, PdfVectorError> {
        let Some(Object::Name(name)) = name else {
            return Ok(None);
        };
        let Some(entry) = resources
            .and_then(|r| r.get(b"Font").ok())
            .and_then(|o| doc.dereference(o).ok())
            .and_then(|(_, o)| o.as_dict().ok())
            .and_then(|f| f.get(name).ok())
        else {
            return Ok(None);
        };
        let key = match entry {
            Object::Reference(id) => Some(*id),
            _ => None,
        };
        if let Some(font) = key.and_then(|k| self.cache.get(&k)) {
            return Ok(Some(font.clone()));
        }
        let Some(dict) = doc
            .dereference(entry)
            .ok()
            .and_then(|(_, o)| o.as_dict().ok())
        else {
            return Ok(None);
        };
        let Some(font) = Font::read(doc, dict, &self.limits, &mut self.font_bytes)? else {
            return Ok(None);
        };
        let font = Rc::new(font);
        if let Some(key) = key {
            self.cache.insert(key, font.clone());
        }
        Ok(Some(font))
    }
}

impl Font {
    fn width(&self, code: u32) -> f64 {
        if self.code_bytes == 2 {
            return self
                .cid_widths
                .get(&code)
                .copied()
                .unwrap_or(self.default_width);
        }
        code.checked_sub(self.first_char)
            .and_then(|i| self.widths.get(i as usize))
            .copied()
            .unwrap_or(self.default_width)
    }

    fn read(
        doc: &Document,
        font: &Dictionary,
        limits: &PdfVectorLimits,
        spent: &mut u64,
    ) -> Result<Option<Font>, PdfVectorError> {
        let dict = |o: &Object| doc.dereference(o).ok()?.1.as_dict().ok().cloned();
        let Some(subtype) = font.get(b"Subtype").ok().and_then(|s| s.as_name().ok()) else {
            return Ok(None);
        };
        let is_type0 = subtype == b"Type0";
        let to_unicode = match font.get(b"ToUnicode") {
            Ok(o) => match side_stream(doc, o, limits, spent)? {
                Some(bytes) => parse_cmap(&String::from_utf8_lossy(&bytes), limits, spent)?,
                None => BTreeMap::new(),
            },
            Err(_) => BTreeMap::new(),
        };
        let mut out = Font {
            code_bytes: 1,
            vertical: false,
            to_unicode,
            latin1: !is_type0 && subtype != b"Type3",
            first_char: 0,
            widths: Vec::new(),
            cid_widths: BTreeMap::new(),
            default_width: 500.0,
            cap_height: 700.0,
            identity: None,
        };
        let descriptor_cap = |holder: &Dictionary| {
            holder
                .get(b"FontDescriptor")
                .ok()
                .and_then(dict)
                .and_then(|d| d.get(b"CapHeight").ok().and_then(number))
                .filter(|c| *c > 0.0)
        };
        if is_type0 {
            let Some(encoding) = font.get(b"Encoding").ok().and_then(|e| e.as_name().ok()) else {
                return Ok(None);
            };
            if !encoding.starts_with(b"Identity") || out.to_unicode.is_empty() {
                return Ok(None);
            }
            out.code_bytes = 2;
            out.vertical = encoding == b"Identity-V";
            let Some(cid) = font
                .get(b"DescendantFonts")
                .ok()
                .and_then(|d| doc.dereference(d).ok())
                .and_then(|(_, o)| o.as_array().ok())
                .and_then(|a| a.first())
                .and_then(dict)
            else {
                return Ok(None);
            };
            out.identity = cid
                .get(b"BaseFont")
                .or_else(|_| font.get(b"BaseFont"))
                .ok()
                .and_then(|b| b.as_name().ok())
                .map(|base| font_identity(doc, &cid, base));
            out.default_width = cid.get(b"DW").ok().and_then(number).unwrap_or(1000.0);
            if let Some(cap) = descriptor_cap(&cid) {
                out.cap_height = cap;
            }
            if let Some(map) = cid.get(b"CIDToGIDMap").ok().filter(|o| {
                doc.dereference(o)
                    .is_ok_and(|(_, o)| matches!(o, Object::Stream(_)))
            }) && let Some(bytes) = side_stream(doc, map, limits, spent)?
            {
                let glyphs = (bytes.len() as u64).div_ceil(2);
                if glyphs > MAX_CID_GLYPHS {
                    return Err(font_limit("glyphs", MAX_CID_GLYPHS, glyphs));
                }
            }
            if let Some(Object::Array(w)) = cid
                .get(b"W")
                .ok()
                .and_then(|o| doc.dereference(o).ok())
                .map(|(_, o)| o)
            {
                let mut count = 0u64;
                let too_many = |n: u64| font_limit("cid widths", MAX_CID_WIDTHS, n);
                'widths: {
                    let mut i = 0;
                    while i < w.len() {
                        let Some(first) = number(&w[i]).map(|n| n as u32) else {
                            break 'widths;
                        };
                        match w
                            .get(i + 1)
                            .and_then(|o| doc.dereference(o).ok())
                            .map(|(_, o)| o)
                        {
                            Some(Object::Array(list)) => {
                                count += list.len() as u64;
                                if count > MAX_CID_WIDTHS {
                                    return Err(too_many(count));
                                }
                                for (k, width) in list.iter().enumerate() {
                                    if let Some(width) = number(width) {
                                        out.cid_widths
                                            .insert(first.saturating_add(k as u32), width);
                                    }
                                }
                                i += 2;
                            }
                            Some(last) => {
                                let (Some(last), Some(width)) = (
                                    number(last).map(|n| n as u32),
                                    w.get(i + 2).and_then(number),
                                ) else {
                                    break 'widths;
                                };
                                let last = last.min(first.saturating_add(65_535));
                                count += u64::from(last.saturating_sub(first)) + 1;
                                if count > MAX_CID_WIDTHS {
                                    return Err(too_many(count));
                                }
                                for cid in first..=last {
                                    out.cid_widths.insert(cid, width);
                                }
                                i += 3;
                            }
                            None => break 'widths,
                        }
                    }
                }
            }
        } else {
            out.identity = font
                .get(b"BaseFont")
                .ok()
                .and_then(|b| b.as_name().ok())
                .filter(|_| subtype != b"Type3")
                .map(|base| font_identity(doc, font, base));
            out.first_char = font
                .get(b"FirstChar")
                .ok()
                .and_then(number)
                .map_or(0, |n| n.max(0.0) as u32);
            if let Some(Object::Array(w)) = font
                .get(b"Widths")
                .ok()
                .and_then(|o| doc.dereference(o).ok())
                .map(|(_, o)| o)
            {
                out.widths = w.iter().map(|o| number(o).unwrap_or(0.0)).collect();
            }
            if let Some(d) = font.get(b"FontDescriptor").ok().and_then(dict) {
                out.default_width = d
                    .get(b"MissingWidth")
                    .ok()
                    .and_then(number)
                    .unwrap_or(500.0);
            }
            if let Some(cap) = descriptor_cap(font) {
                out.cap_height = cap;
            }
        }
        Ok(Some(out))
    }
}

fn clean_font_name(raw: &[u8]) -> String {
    let raw = match raw.get(6) {
        Some(b'+') if raw[..6].iter().all(u8::is_ascii_uppercase) => &raw[7..],
        _ => raw,
    };
    let bidi = |c: char| matches!(c, '\u{061c}' | '\u{200e}' | '\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}');
    let mut name = String::new();
    for c in String::from_utf8_lossy(raw)
        .chars()
        .filter(|c| !c.is_control() && !bidi(*c) && *c != '\u{fffd}')
    {
        if name.len() + c.len_utf8() > 127 {
            break;
        }
        name.push(c);
    }
    name
}

fn font_identity(doc: &Document, holder: &Dictionary, base: &[u8]) -> PdfFontIdentity {
    use PdfFontClass::*;
    let descriptor = holder
        .get(b"FontDescriptor")
        .ok()
        .and_then(|o| doc.dereference(o).ok())
        .and_then(|(_, o)| o.as_dict().ok());
    let entry = |key: &[u8]| descriptor.and_then(|d| d.get(key).ok());
    let flags = entry(b"Flags").and_then(number).map_or(0, |f| f as i64);
    let name = clean_font_name(base);
    let family = entry(b"FontFamily")
        .and_then(|o| doc.dereference(o).ok())
        .and_then(|(_, o)| match o {
            Object::String(bytes, _) => Some(clean_font_name(bytes)),
            _ => None,
        })
        .unwrap_or_default();
    let words = format!("{name}{family}")
        .to_lowercase()
        .replace([' ', '-', '_', ','], "");
    let has = |tokens: &[&str]| tokens.iter().any(|t| words.contains(t));
    let known: [(PdfFontClass, &[&str]); 5] = [
        (Symbol, &["symbol", "dingbat", "wingding", "webding"]),
        (Script, &["script", "corsiva", "chancery"]),
        (
            Monospace,
            &[
                "courier",
                "consolas",
                "lucidaconsole",
                "menlo",
                "monaco",
                "sansmono",
                "liberationmono",
                "andalemono",
                "monospace",
            ],
        ),
        (
            Sans,
            &[
                "arial",
                "helvetica",
                "verdana",
                "tahoma",
                "calibri",
                "segoe",
                "sans",
                "gill",
                "futura",
                "univers",
                "frutiger",
                "centurygothic",
                "trebuchet",
                "myriad",
                "roboto",
                "franklingothic",
                "swiss",
            ],
        ),
        (
            Serif,
            &[
                "times",
                "georgia",
                "garamond",
                "cambria",
                "palatino",
                "bookantiqua",
                "bookman",
                "centuryschoolbook",
                "baskerville",
                "serif",
            ],
        ),
    ];
    let named = known
        .into_iter()
        .find(|(_, tokens)| has(tokens))
        .map(|(class, _)| class);
    let class = if flags & 1 != 0 {
        Monospace
    } else if flags & 8 != 0 {
        Script
    } else if flags & 2 != 0 {
        Serif
    } else if let Some(class) = named {
        class
    } else if flags & 4 != 0 {
        Symbol
    } else {
        Unknown
    };
    let weight = entry(b"FontWeight")
        .and_then(number)
        .filter(|w| (1.0..=1000.0).contains(w))
        .map_or(0, |w| w.round() as u16);
    let width = match entry(b"FontStretch").and_then(|o| o.as_name().ok()) {
        Some(b"UltraCondensed") => 50,
        Some(b"ExtraCondensed") => 62,
        Some(b"Condensed") => 75,
        Some(b"SemiCondensed") => 87,
        Some(b"Normal") => 100,
        Some(b"SemiExpanded") => 112,
        Some(b"Expanded") => 125,
        Some(b"ExtraExpanded") => 150,
        Some(b"UltraExpanded") => 200,
        _ => 0,
    };
    PdfFontIdentity {
        class,
        bold: if weight != 0 {
            weight >= 600
        } else {
            flags & (1 << 18) != 0 || has(&["bold", "black", "heavy", "demi"])
        },
        italic: flags & 64 != 0
            || entry(b"ItalicAngle")
                .and_then(number)
                .is_some_and(|a| a != 0.0)
            || has(&["italic", "oblique"]),
        narrow: if width != 0 {
            width <= 90
        } else {
            has(&["narrow", "cond"])
        },
        weight,
        width,
        name,
    }
}

const MAX_CMAP_ENTRIES: u64 = 131_072;
const MAX_CID_WIDTHS: u64 = 131_072;
const MAX_CMAP_DESTINATION: u64 = 64;
const MAX_CID_GLYPHS: u64 = 65_536;

fn font_limit(what: &'static str, limit: u64, observed: u64) -> PdfVectorError {
    PdfVectorError::FontLimitExceeded {
        what,
        limit,
        observed,
    }
}

fn side_stream(
    doc: &Document,
    object: &Object,
    limits: &PdfVectorLimits,
    spent: &mut u64,
) -> Result<Option<Vec<u8>>, PdfVectorError> {
    let Some(stream) = doc
        .dereference(object)
        .ok()
        .and_then(|(_, o)| o.as_stream().ok())
    else {
        return Ok(None);
    };
    let local = PdfVectorLimits {
        max_content_bytes: limits.max_font_bytes.saturating_sub(*spent),
        ..*limits
    };
    match stream_bytes(stream, 0, &local, &mut 0) {
        Ok(bytes) => {
            *spent = spent.saturating_add(bytes.len() as u64);
            Ok(Some(bytes))
        }
        Err(PdfVectorError::ContentBytesExceeded { observed, .. }) => Err(font_limit(
            "font bytes",
            limits.max_font_bytes,
            spent.saturating_add(observed),
        )),
        Err(_) => Ok(None),
    }
}

fn parse_cmap(
    text: &str,
    limits: &PdfVectorLimits,
    spent: &mut u64,
) -> Result<BTreeMap<u32, String>, PdfVectorError> {
    let mut charge = |bytes: u64| {
        *spent = spent.saturating_add(bytes);
        if *spent > limits.max_font_bytes {
            Err(font_limit("font bytes", limits.max_font_bytes, *spent))
        } else {
            Ok(())
        }
    };
    let short = |t: &str| {
        let units = (t.len() / 4) as u64;
        if units > MAX_CMAP_DESTINATION {
            Err(font_limit("cmap destination", MAX_CMAP_DESTINATION, units))
        } else {
            Ok(())
        }
    };
    let hex = |t: &str| u32::from_str_radix(t, 16).ok();
    let utf16 = |t: &str| {
        let units: Vec<u16> = (0..t.len() / 4)
            .filter_map(|k| u16::from_str_radix(t.get(k * 4..k * 4 + 4)?, 16).ok())
            .collect();
        String::from_utf16_lossy(&units)
    };
    let mut map = BTreeMap::new();
    let mut entries = 0u64;
    let too_many = |n: u64| font_limit("cmap entries", MAX_CMAP_ENTRIES, n);
    for (begin, end, range) in [
        ("beginbfchar", "endbfchar", false),
        ("beginbfrange", "endbfrange", true),
    ] {
        let mut rest = text;
        while let Some(at) = rest.find(begin) {
            rest = &rest[at + begin.len()..];
            let stop = rest.find(end).unwrap_or(rest.len());
            let mut tokens: Vec<String> = Vec::new();
            let mut chars = rest[..stop].chars();
            while let Some(c) = chars.next() {
                match c {
                    '<' => tokens.push(chars.by_ref().take_while(|c| *c != '>').collect()),
                    '[' | ']' => tokens.push(c.to_string()),
                    _ => {}
                }
            }
            let mut k = 0;
            while k < tokens.len() {
                if !range {
                    let Some(dest) = tokens.get(k + 1) else { break };
                    if let Some(code) = hex(&tokens[k]) {
                        entries += 1;
                        if entries > MAX_CMAP_ENTRIES {
                            return Err(too_many(entries));
                        }
                        short(dest)?;
                        let built = utf16(dest);
                        charge(built.len() as u64)?;
                        map.insert(code, built);
                    }
                    k += 2;
                    continue;
                }
                let (Some(lo), Some(hi), Some(dest)) = (
                    tokens.get(k).and_then(|t| hex(t)),
                    tokens.get(k + 1).and_then(|t| hex(t)),
                    tokens.get(k + 2),
                ) else {
                    break;
                };
                let hi = hi.min(lo.saturating_add(65_535));
                if dest == "[" {
                    let list: Vec<&String> =
                        tokens[k + 3..].iter().take_while(|t| *t != "]").collect();
                    for (code, item) in (lo..=hi).zip(&list) {
                        entries += 1;
                        if entries > MAX_CMAP_ENTRIES {
                            return Err(too_many(entries));
                        }
                        short(item)?;
                        let built = utf16(item);
                        charge(built.len() as u64)?;
                        map.insert(code, built);
                    }
                    k += 4 + list.len();
                } else {
                    entries = entries.saturating_add(u64::from(hi.saturating_sub(lo)) + 1);
                    if entries > MAX_CMAP_ENTRIES {
                        return Err(too_many(entries));
                    }
                    short(dest)?;
                    let base = utf16(dest);
                    charge((base.len() as u64 + 4) * (u64::from(hi - lo) + 1))?;
                    for code in lo..=hi {
                        let mut units = base.clone();
                        if let Some(last) = units.pop() {
                            units.extend(char::from_u32(u32::from(last) + (code - lo)));
                        }
                        map.insert(code, units);
                    }
                    k += 3;
                }
            }
            rest = &rest[stop..];
        }
    }
    Ok(map)
}

fn number(o: &Object) -> Option<f64> {
    match o {
        Object::Integer(i) => Some(*i as f64),
        Object::Real(r) => Some(f64::from(*r)),
        _ => None,
    }
}
