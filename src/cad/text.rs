//! The string a person reads, out of the string a drawing stores.
//!
//! [`Text`](crate::cad::Text) carries decoded characters, but MTEXT stores
//! *formatting* in the same string: `\P` ends a paragraph, `{\fArial|b1;bold}`
//! switches font for a group, `\S1#4;` stacks a fraction. Those are content in
//! the sense that they are not transport, and a viewer that drew them verbatim
//! would put `\H1x;` on the sheet. [`display_text`] reads them.
//!
//! It keeps what changes *which characters are shown*, and says what it let go:
//!
//! * `\P` and `\X` become a newline, `\~` a space, `\\`, `\{` and `\}` the
//!   character they escape, and `{` and `}` grouping vanish;
//! * `\S` stacks become `n/d` (for `/` and `#`) or `n d` (for `^`);
//! * a font change (`\f` or `\F`) is recorded in [`DisplayText::fonts`], because
//!   the output carries one font and a drawing that asked for another has been
//!   substituted, which the caller reports;
//! * every other code is dropped and counted in
//!   [`DisplayText::ignored`], by its letter, so a caller can say that heights
//!   or widths were not honoured instead of pretending they were.
//!
//! Anything this does not recognise is kept as the character after the
//! backslash and counted as ignored, which is how AutoCAD treats an unknown
//! escape. Nothing here panics on any input and the output is never longer than
//! the input.

use std::collections::BTreeMap;

/// A string as it is displayed, and what was set aside to get there.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DisplayText {
    /// The characters to draw. Lines are separated by `\n`.
    pub text: String,
    /// Font names the text asked for, in first-use order, without duplicates.
    pub fonts: Vec<String>,
    /// Formatting codes that were dropped, by their letter, with a count.
    ///
    /// Toggles (`L`, `l`, `O`, `o`, `K`, `k`) and colour and alignment codes
    /// (`C`, `c`, `A`) are in here too: the output has no underline or colour,
    /// and saying so is the point.
    pub ignored: BTreeMap<char, u64>,
}

impl DisplayText {
    /// Whether anything is left to draw.
    #[must_use]
    pub fn is_blank(&self) -> bool {
        self.text.trim().is_empty()
    }
}

/// Reads MTEXT formatting out of `content`.
///
/// ```
/// use libviprs::cad::display_text;
///
/// let d = display_text(r#"4'-0{\H1x;\S1#4;}""#);
/// assert_eq!(d.text, "4'-01/4\"");
/// assert_eq!(d.ignored.get(&'H'), Some(&1));
///
/// let d = display_text(r"Line one\PLine {\fArial|b1;two}");
/// assert_eq!(d.text, "Line one\nLine two");
/// assert_eq!(d.fonts, ["Arial"]);
/// ```
#[must_use]
pub fn display_text(content: &str) -> DisplayText {
    let mut out = DisplayText::default();
    let mut chars = content.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '{' | '}' => {}
            '\\' => {
                let Some(code) = chars.next() else { break };
                match code {
                    '\\' | '{' | '}' => out.text.push(code),
                    'P' | 'X' => out.text.push('\n'),
                    '~' => out.text.push(' '),
                    'L' | 'l' | 'O' | 'o' | 'K' | 'k' => bump(&mut out, code),
                    'f' | 'F' => {
                        let arg = until_semicolon(&mut chars);
                        // `\fArial|b0|i0|c0|p34;` : the name is the first field.
                        let name = arg.split('|').next().unwrap_or("").trim();
                        if !name.is_empty() && !out.fonts.iter().any(|f| f == name) {
                            out.fonts.push(name.to_owned());
                        }
                    }
                    'S' => {
                        let arg = until_semicolon(&mut chars);
                        out.text.push_str(&stack(&arg));
                    }
                    'U' if chars.peek() == Some(&'+') => {
                        // `\U+XXXX` reaches here only if nothing upstream
                        // decoded it. Decode it rather than draw the escape.
                        let mut look = chars.clone();
                        look.next();
                        let hex: String = look.by_ref().take(4).collect();
                        match (hex.len() == 4)
                            .then(|| u32::from_str_radix(&hex, 16).ok())
                            .flatten()
                            .and_then(char::from_u32)
                        {
                            Some(ch) => {
                                out.text.push(ch);
                                chars = look;
                            }
                            None => bump(&mut out, 'U'),
                        }
                    }
                    // Codes with an argument that ends at a semicolon.
                    'C' | 'c' | 'H' | 'T' | 'Q' | 'W' | 'A' | 'p' => {
                        let _ = until_semicolon(&mut chars);
                        bump(&mut out, code);
                    }
                    other => {
                        out.text.push(other);
                        bump(&mut out, other);
                    }
                }
            }
            other => out.text.push(other),
        }
    }
    out
}

fn bump(out: &mut DisplayText, code: char) {
    *out.ignored.entry(code).or_default() += 1;
}

/// Takes characters up to and including the next `;`, returning those before
/// it. A code with no terminator takes the rest of the string, which is as
/// much as can be said of one.
fn until_semicolon(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) -> String {
    let mut s = String::new();
    for c in chars.by_ref() {
        if c == ';' {
            break;
        }
        s.push(c);
    }
    s
}

/// `1#4`, `1/4` and `1^2` as text.
fn stack(arg: &str) -> String {
    if let Some((n, d)) = arg.split_once('^') {
        return format!("{n} {d}");
    }
    if let Some((n, d)) = arg.split_once('#').or_else(|| arg.split_once('/')) {
        return format!("{n}/{d}");
    }
    arg.to_owned()
}

pub fn decode_escapes(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    let mut copied = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' if bytes.get(i + 1) == Some(&b'\\') => {
                i += 2;
            }
            b'\\' if bytes.get(i + 1) == Some(&b'U') && bytes.get(i + 2) == Some(&b'+') => {
                let hex = text.get(i + 3..i + 7);
                let ch = hex
                    .filter(|h| h.bytes().all(|b| b.is_ascii_hexdigit()))
                    .and_then(|h| u32::from_str_radix(h, 16).ok())
                    .and_then(char::from_u32);
                if let Some(ch) = ch {
                    out.push_str(&text[copied..i]);
                    out.push(ch);
                    i += 7;
                    copied = i;
                } else {
                    i += 3;
                }
            }
            b'%' if bytes.get(i + 1) == Some(&b'%') => {
                let ch = match bytes.get(i + 2) {
                    Some(b'c' | b'C') => Some('\u{2205}'),
                    Some(b'd' | b'D') => Some('\u{b0}'),
                    Some(b'p' | b'P') => Some('\u{b1}'),
                    _ => None,
                };
                if let Some(ch) = ch {
                    out.push_str(&text[copied..i]);
                    out.push(ch);
                    i += 3;
                    copied = i;
                } else {
                    // `%%%` is a literal percent; step over all three so the
                    // `%%c` hiding in `%%%c` is not read as a code.
                    i += if bytes.get(i + 2) == Some(&b'%') {
                        3
                    } else {
                        2
                    };
                }
            }
            _ => i += 1,
        }
    }
    out.push_str(&text[copied..]);
    out
}

#[cfg(feature = "dwg-acadrust")]
pub(crate) fn height_factor(content: &str, base: f64) -> f64 {
    let mut chars = content.chars().peekable();
    let (mut factor, mut outer) = (1.0_f64, Vec::new());
    let mut shown: Vec<(f64, u64)> = Vec::new();
    let mut count = |factor: f64, n: u64| match shown
        .iter_mut()
        .find(|(f, _)| (f - factor).abs() <= 1e-9 * factor.abs())
    {
        Some((_, seen)) => *seen += n,
        None => shown.push((factor, n)),
    };
    while let Some(c) = chars.next() {
        match c {
            '{' => outer.push(factor),
            '}' => factor = outer.pop().unwrap_or(factor),
            '\\' => match chars.next() {
                Some('H') => {
                    let arg = until_semicolon(&mut chars);
                    let value = match arg.strip_suffix(['x', 'X']) {
                        Some(relative) => relative.trim().parse::<f64>().ok().map(|v| factor * v),
                        None => arg
                            .trim()
                            .parse::<f64>()
                            .ok()
                            .filter(|_| base > 0.0 && base.is_finite())
                            .map(|v| v / base),
                    };
                    if let Some(v) = value.filter(|v| *v > 0.0 && v.is_finite()) {
                        factor = v;
                    }
                }
                Some('f' | 'F' | 'C' | 'c' | 'T' | 'Q' | 'W' | 'A' | 'p') => {
                    let _ = until_semicolon(&mut chars);
                }
                Some('S') => {
                    let n = until_semicolon(&mut chars).chars().count() as u64;
                    count(factor, n);
                }
                Some('\\' | '{' | '}') => count(factor, 1),
                Some(_) | None => {}
            },
            c if !c.is_whitespace() => count(factor, 1),
            _ => {}
        }
    }
    shown
        .iter()
        .fold(None, |best: Option<(f64, u64)>, &(f, n)| match best {
            Some((_, most)) if most >= n => best,
            _ => Some((f, n)),
        })
        .map_or(1.0, |(f, _)| f)
}

/// The text of a TOLERANCE (a feature control frame) as a person reads it.
///
/// A frame's string switches to the `gdt` font for its symbols, so a letter inside a
/// `{\Fgdt;…}` group stands for one: `j` is position (⌖), `n` a diameter (⌀), `m` maximum material
/// condition (Ⓜ), `b` perpendicularity (⊥) and so on, after AutoCAD's `gdt.shx`. A letter with no
/// symbol stays as it is. `%%v` divides the frame's cells: the cells of each row are joined with
/// `" | "` and an empty cell is dropped, since the frame itself is not drawn. The rest of the
/// string goes through [`display_text`], so rows come out one per line; the transport escapes
/// ([`decode_escapes`]) are still the caller's to decode.
#[cfg(feature = "dwg-acadrust")]
pub(crate) fn gdt_text(content: &str) -> String {
    /// Stands in for `%%v` until the rows are known; [`display_text`] passes it through.
    const CELL: char = '\u{1f}';
    let mut mapped = String::with_capacity(content.len());
    // Whether the gdt font is on, for the group being read and the groups around it.
    let (mut gdt, mut outer) = (false, Vec::new());
    let mut chars = content.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '{' => {
                outer.push(gdt);
                mapped.push(c);
            }
            '}' => {
                gdt = outer.pop().unwrap_or(false);
                mapped.push(c);
            }
            '\\' => match chars.next() {
                Some('f' | 'F') => {
                    let arg = until_semicolon(&mut chars);
                    gdt = arg
                        .split('|')
                        .next()
                        .is_some_and(|name| name.trim().eq_ignore_ascii_case("gdt"));
                }
                // A code's argument is not text, so none of it is mapped.
                Some(code @ ('C' | 'c' | 'H' | 'T' | 'Q' | 'W' | 'A' | 'p' | 'S')) => {
                    mapped.push('\\');
                    mapped.push(code);
                    mapped.push_str(&until_semicolon(&mut chars));
                    mapped.push(';');
                }
                Some(code) => {
                    mapped.push('\\');
                    mapped.push(code);
                }
                None => {}
            },
            // A `%%` code is read whole, so the letter after it is never a symbol: `%%v` is a
            // cell break and every other one (`%%c`, and `%%%` for a percent) is left for
            // [`decode_escapes`].
            '%' if chars.peek() == Some(&'%') => {
                chars.next();
                match chars.next() {
                    Some('v' | 'V') => mapped.push(CELL),
                    Some(code) => {
                        mapped.push_str("%%");
                        mapped.push(code);
                    }
                    None => mapped.push_str("%%"),
                }
            }
            _ if gdt => mapped.push(match c {
                'a' => '\u{2220}',
                'b' => '\u{22a5}',
                'c' => '\u{23e5}',
                'd' => '\u{2313}',
                'e' => '\u{25cb}',
                'f' => '\u{2225}',
                'g' => '\u{232d}',
                'h' => '\u{2197}',
                'i' => '\u{232f}',
                'j' => '\u{2316}',
                'k' => '\u{2312}',
                'l' => '\u{24c1}',
                'm' => '\u{24c2}',
                'n' => '\u{2300}',
                'p' => '\u{24c5}',
                'r' => '\u{25ce}',
                's' => '\u{24c8}',
                't' => '\u{2330}',
                'u' => '\u{23e4}',
                other => other,
            }),
            _ => mapped.push(c),
        }
    }
    display_text(&mapped)
        .text
        .split('\n')
        .map(|row| {
            row.split(CELL)
                .map(str::trim)
                .filter(|cell| !cell.is_empty())
                .collect::<Vec<_>>()
                .join(" | ")
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(feature = "dwg-acadrust")]
    fn a_feature_control_frame_reads_as_its_symbols_and_cells() {
        // g13_tolerance.dwg's frame.
        let frame = r"{\Fgdt;j}%%v{\Fgdt;n}0.25{\Fgdt;m}%%vA%%v%%v%%v\P{\Fgdt;b}%%v0.5%%vB";
        assert_eq!(
            gdt_text(frame),
            "\u{2316} | \u{2300}0.25\u{24c2} | A\n\u{22a5} | 0.5 | B"
        );
        // The same letters outside the font are letters, a group ends the font, and a code's
        // argument is never mapped.
        assert_eq!(gdt_text(r"jn{\Fgdt;j}j"), "jn\u{2316}j");
        assert_eq!(gdt_text(r"{\Fgdt;{\H2x;a}}a"), "\u{2220}a");
        assert_eq!(gdt_text(r"{\fArial|b0;{\Fgdt;p}}%%V5"), "\u{24c5} | 5");
        // A newline separates rows as well as \P, and a letter with no symbol stays.
        assert_eq!(gdt_text("{\\Fgdt;q}%%v1\n2"), "q | 1\n2");
        assert_eq!(gdt_text("%%c5 %%%v"), "%%c5 %%%v");
    }

    #[cfg(feature = "dwg-acadrust")]
    #[test]
    fn a_height_code_over_all_the_text_scales_the_height() {
        assert_eq!(height_factor(r"\H0.5x;No.", 10.0), 0.5);
        assert_eq!(height_factor(r"\H2.5;No.", 10.0), 0.25);
        assert_eq!(height_factor(r"{\fArial|b0;\H0.25x;No.}", 10.0), 0.25);
        assert_eq!(height_factor("No.", 10.0), 1.0);
        assert_eq!(height_factor("", 10.0), 1.0);
    }

    #[cfg(feature = "dwg-acadrust")]
    #[test]
    fn a_height_code_in_a_group_ends_with_the_group() {
        assert_eq!(height_factor(r"Revision {\H0.5x;a}", 10.0), 1.0);
        assert_eq!(height_factor(r"\H0.5x;Drawing {\H2x;a}", 10.0), 0.5);
        assert_eq!(height_factor(r"{\H0.5x;a{\H0.5x;b}c}", 10.0), 0.5);
    }

    #[cfg(feature = "dwg-acadrust")]
    #[test]
    fn a_height_code_that_is_not_a_height_is_left_alone() {
        assert_eq!(height_factor(r"\H0x;No.", 10.0), 1.0);
        assert_eq!(height_factor(r"\Hx;No.", 10.0), 1.0);
        assert_eq!(height_factor(r"\H-3;No.", 10.0), 1.0);
        assert_eq!(height_factor(r"\H2.5;No.", 0.0), 1.0);
        assert_eq!(height_factor(r"\H", 10.0), 1.0);
    }

    #[test]
    fn plain_text_passes_through() {
        let d = display_text("Hello this is a single line text");
        assert_eq!(d.text, "Hello this is a single line text");
        assert!(d.fonts.is_empty() && d.ignored.is_empty());
    }

    #[test]
    fn paragraphs_and_escapes() {
        assert_eq!(display_text(r"a\Pb\Xc").text, "a\nb\nc");
        assert_eq!(display_text(r"50\~mm").text, "50 mm");
        assert_eq!(display_text(r"\\ \{ \}").text, r"\ { }");
        assert_eq!(display_text("{grouped}").text, "grouped");
    }

    #[test]
    fn the_real_drawing_cases() {
        // Both strings are from sample_AC1018.dwg.
        let d = display_text(r#"4'-0{\H1x;\S1#4;}""#);
        assert_eq!(d.text, "4'-01/4\"");
        assert_eq!(d.ignored.get(&'H'), Some(&1));
        let d = display_text(r"\A1;7.0711");
        assert_eq!(d.text, "7.0711");
        assert_eq!(d.ignored.get(&'A'), Some(&1));
    }

    #[test]
    fn stacks_in_each_form() {
        assert_eq!(display_text(r"\S1/2;").text, "1/2");
        assert_eq!(display_text(r"\S1#2;").text, "1/2");
        assert_eq!(display_text(r"\S+0.1^-0.2;").text, "+0.1 -0.2");
        assert_eq!(display_text(r"\Sabc;").text, "abc");
    }

    #[test]
    fn fonts_are_named_once_and_not_drawn() {
        let d = display_text(
            r"{\fArial|b1|i0|c0|p34;A}{\fTimes New Roman;B}{\fArial|b0;C}\Fromans.shx;D",
        );
        assert_eq!(d.text, "ABCD");
        assert_eq!(d.fonts, ["Arial", "Times New Roman", "romans.shx"]);
    }

    #[test]
    fn dropped_codes_are_counted_by_letter() {
        let d = display_text(r"\H2x;a\W0.8;b\T1.5;c\Q15;d\C1;e\LU\lx\O\o\K\k");
        assert_eq!(d.text, "abcdeUx");
        for (k, n) in [
            ('H', 1),
            ('W', 1),
            ('T', 1),
            ('Q', 1),
            ('C', 1),
            ('L', 1),
            ('l', 1),
            ('O', 1),
            ('o', 1),
            ('K', 1),
            ('k', 1),
        ] {
            assert_eq!(d.ignored.get(&k), Some(&n), "{k}");
        }
    }

    #[test]
    fn an_unknown_escape_keeps_its_character_and_is_counted() {
        let d = display_text(r"a\zb");
        assert_eq!(d.text, "azb");
        assert_eq!(d.ignored.get(&'z'), Some(&1));
    }

    #[test]
    fn a_leftover_unicode_escape_is_decoded() {
        assert_eq!(display_text(r"90\U+00B0").text, "90\u{b0}");
        // Not four hex digits: counted, not guessed.
        let d = display_text(r"\U+12");
        assert_eq!(d.ignored.get(&'U'), Some(&1));
    }

    #[test]
    fn hostile_input_neither_panics_nor_grows() {
        for s in [
            r"\",
            r"\f",
            r"\S",
            r"{{{{",
            r"\f|||;;;",
            "\\\\\\\\\\",
            r"\U+",
            r"\U+D800",
        ] {
            let d = display_text(s);
            assert!(d.text.len() <= s.len() + 8, "{s:?} -> {:?}", d.text);
        }
        let long = "\\H1;".repeat(100_000);
        assert!(display_text(&long).text.is_empty());
        let many = "{".repeat(1_000_000);
        assert!(display_text(&many).text.is_empty());
    }

    #[test]
    fn blank_text_is_noticed() {
        assert!(display_text(r"\A1;").is_blank());
        assert!(display_text("  \\P ").is_blank());
        assert!(!display_text("x").is_blank());
    }
}

#[cfg(test)]
mod escape_tests {
    use super::decode_escapes;

    #[test]
    fn mif_and_percent_codes_decode() {
        assert_eq!(decode_escapes(r"90\U+00B0"), "90\u{b0}");
        assert_eq!(decode_escapes("%%c45,6"), "\u{2205}45,6");
        assert_eq!(decode_escapes("%%d %%P"), "\u{b0} \u{b1}");
        assert_eq!(decode_escapes(r"\U+2205\U+0041"), "\u{2205}A");
    }

    #[test]
    fn a_doubled_backslash_and_a_literal_percent_are_left_alone() {
        assert_eq!(decode_escapes(r"\\U+0041"), r"\\U+0041");
        assert_eq!(decode_escapes("%%%c"), "%%%c");
    }

    #[test]
    fn what_cannot_be_decoded_is_left_for_the_constructor_to_refuse() {
        assert_eq!(decode_escapes(r"\U+12"), r"\U+12");
        assert_eq!(decode_escapes(r"\U+D800"), r"\U+D800");
        assert_eq!(decode_escapes("%%127"), "%%127");
        assert_eq!(decode_escapes("plain é text"), "plain é text");
    }
}
