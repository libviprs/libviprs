//! One import path for the plot files a server reads and writes: PC3
//! plot configurations and CTB/STB plot style tables (issue #1634).
//!
//! Both kinds load through [`load_pc3`] and [`load_plot_style`] (issue #1673), which bound what
//! they read and refuse with a [`PlotFileError`] whose [`code`](PlotFileError::code) is stable.

use std::fmt;

pub use super::pc3::{
    MAX_PC3_BYTES, MAX_PC3_DEPTH, Pc3, Pc3Binary, Pc3Device, Pc3Error, Pc3File, Pc3Media,
};
#[cfg(feature = "dwg-acadrust")]
pub use acadrust::plot_style::{PlotStyleEntry, PlotStyleTable};

/// The most bytes a plot file may have before anything reads it: 1 MiB, the PC3 limit.
pub const MAX_PLOT_FILE_BYTES: usize = MAX_PC3_BYTES;

/// The most a CTB/STB may inflate to: 8 MiB. A real table is under 100 KB of text.
pub const MAX_PLOT_STYLE_INFLATED_BYTES: usize = 8 * 1024 * 1024;

/// Why a plot file was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum PlotFileError {
    /// The file is over [`MAX_PLOT_FILE_BYTES`].
    TooLarge(usize),
    /// A plot style table that inflates past [`MAX_PLOT_STYLE_INFLATED_BYTES`], or announces it.
    InflatedTooLarge,
    /// A PC3 whose JSON nests deeper than [`MAX_PC3_DEPTH`].
    TooDeep,
    /// Not a plot file this reader knows.
    Unrecognised,
    /// A plot file of a known kind that cannot be read, and why.
    Unreadable(String),
    /// An image that declares more pixels than a plot image may have (#1738), or a set past the total.
    TooManyPixels(u64),
    /// A support file that leaves its directory, is not a regular file, or changed between the
    /// lookup and the read (#1746).
    Unsafe(String),
    /// A support directory with more entries than a lookup will list (#1746).
    DirTooLarge,
    /// More support files of one kind than a plot takes (#1746).
    TooMany(usize),
}

impl PlotFileError {
    /// A short code that stays the same from release to release, for a caller to match on.
    #[must_use]
    pub fn code(&self) -> &'static str {
        match self {
            PlotFileError::TooLarge(_) => "plot-file-too-large",
            PlotFileError::InflatedTooLarge => "plot-file-inflated-too-large",
            PlotFileError::TooDeep => "plot-file-too-deep",
            PlotFileError::Unrecognised => "plot-file-unrecognised",
            PlotFileError::Unreadable(_) => "plot-file-unreadable",
            PlotFileError::TooManyPixels(_) => "plot-file-too-many-pixels",
            PlotFileError::Unsafe(_) => "plot-file-unsafe",
            PlotFileError::DirTooLarge => "plot-file-dir-too-large",
            PlotFileError::TooMany(_) => "plot-file-too-many",
        }
    }
}

impl fmt::Display for PlotFileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PlotFileError::TooLarge(n) => {
                write!(
                    f,
                    "plot file is {n} bytes, over the {MAX_PLOT_FILE_BYTES}-byte limit"
                )
            }
            PlotFileError::InflatedTooLarge => write!(
                f,
                "plot style table inflates past the {MAX_PLOT_STYLE_INFLATED_BYTES}-byte limit"
            ),
            PlotFileError::TooDeep => write!(f, "PC3 nests deeper than {MAX_PC3_DEPTH} levels"),
            PlotFileError::Unrecognised => write!(f, "not a plot file"),
            PlotFileError::Unreadable(why) => write!(f, "plot file cannot be read: {why}"),
            PlotFileError::TooManyPixels(n) => write!(f, "image has {n} pixels, over the limit"),
            PlotFileError::Unsafe(why) => write!(f, "support file is not safe to read: {why}"),
            PlotFileError::DirTooLarge => write!(f, "support directory has too many entries"),
            PlotFileError::TooMany(n) => write!(f, "{n} support files, over the limit"),
        }
    }
}

impl std::error::Error for PlotFileError {}

impl From<Pc3Error> for PlotFileError {
    fn from(error: Pc3Error) -> Self {
        match error {
            Pc3Error::TooLarge(n) => PlotFileError::TooLarge(n),
            Pc3Error::TooDeep => PlotFileError::TooDeep,
            Pc3Error::Unrecognised => PlotFileError::Unrecognised,
            other => PlotFileError::Unreadable(other.to_string()),
        }
    }
}

/// The most bytes one plot image may have: 64 MiB.
pub const MAX_PLOT_IMAGE_BYTES: usize = 64 << 20;
/// The most bytes all the plot images of one run may have together: 256 MiB.
pub const MAX_PLOT_IMAGES_TOTAL_BYTES: usize = 256 << 20;
/// The most pixels one plot image may declare: 64 Mi, as a placed IMAGE.
pub const MAX_PLOT_IMAGE_PIXELS: u64 = 64 << 20;
/// The most pixels all the plot images of one run may declare together: 256 Mi.
pub const MAX_PLOT_IMAGES_TOTAL_PIXELS: u64 = 256 << 20;

/// What a run's image files have used of the byte and pixel budgets (#1738).
#[derive(Debug, Default)]
pub struct PlotImageBudget {
    bytes: usize,
    pixels: u64,
}

impl PlotImageBudget {
    /// A budget nothing has been charged to.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Checks one image file held in `bytes` and charges it: its size, its format and the pixels its
    /// header declares, and the totals. Returns the declared width and height.
    ///
    /// # Errors
    ///
    /// [`PlotFileError`] with `plot-file-too-large`, `plot-file-unrecognised` or
    /// `plot-file-too-many-pixels`; nothing is charged for an image that is refused.
    pub fn load(&mut self, bytes: &[u8]) -> Result<(u32, u32), PlotFileError> {
        if bytes.len() > MAX_PLOT_IMAGE_BYTES {
            return Err(PlotFileError::TooLarge(bytes.len()));
        }
        let total = self.bytes.saturating_add(bytes.len());
        if total > MAX_PLOT_IMAGES_TOTAL_BYTES {
            return Err(PlotFileError::TooLarge(total));
        }
        let decoder = image::ImageReader::new(std::io::Cursor::new(bytes))
            .with_guessed_format()
            .map_err(|_| PlotFileError::Unrecognised)?
            .into_decoder()
            .map_err(|_| PlotFileError::Unrecognised)?;
        let (w, h) = image::ImageDecoder::dimensions(&decoder);
        let pixels = u64::from(w) * u64::from(h);
        if w == 0 || h == 0 || pixels > MAX_PLOT_IMAGE_PIXELS {
            return Err(PlotFileError::TooManyPixels(pixels));
        }
        let all = self.pixels.saturating_add(pixels);
        if all > MAX_PLOT_IMAGES_TOTAL_PIXELS {
            return Err(PlotFileError::TooManyPixels(all));
        }
        self.bytes = total;
        self.pixels = all;
        Ok((w, h))
    }
}

/// A PC3 of either kind, read from bytes the caller holds. The library never opens a file by a
/// name stored in a drawing.
///
/// The size is checked first: a binary PC3 is kept verbatim, so `Pc3File::parse` alone would copy
/// a file of any size.
pub fn load_pc3(bytes: &[u8]) -> Result<Pc3File, PlotFileError> {
    if bytes.len() > MAX_PLOT_FILE_BYTES {
        return Err(PlotFileError::TooLarge(bytes.len()));
    }
    Ok(Pc3File::parse(bytes)?)
}

/// A CTB or STB read from bytes the caller holds. The file is held to [`MAX_PLOT_FILE_BYTES`], and
/// what it inflates to, or says it will, to [`MAX_PLOT_STYLE_INFLATED_BYTES`]. The reader's own
/// ceiling is 64 MiB, which is a lot of memory for a table of a few hundred lines.
#[cfg(feature = "dwg-acadrust")]
pub fn load_plot_style(name: &str, bytes: &[u8]) -> Result<PlotStyleTable, PlotFileError> {
    if bytes.len() > MAX_PLOT_FILE_BYTES {
        return Err(PlotFileError::TooLarge(bytes.len()));
    }
    if !bytes.starts_with(b"PIAFILEVERSION_2.0") {
        return Err(PlotFileError::Unrecognised);
    }
    inflation_within_bound(bytes)?;
    PlotStyleTable::from_bytes(name, bytes).map_err(|e| PlotFileError::Unreadable(e.to_string()))
}

/// Refuses a CTB/STB that announces or inflates past [`MAX_PLOT_STYLE_INFLATED_BYTES`], reading at
/// most one byte past it and keeping none. The reader falls back to raw deflate when a zlib
/// trailer is wrong, so both are counted.
#[cfg(feature = "dwg-acadrust")]
fn inflation_within_bound(bytes: &[u8]) -> Result<(), PlotFileError> {
    use flate2::read::{DeflateDecoder, ZlibDecoder};
    use std::io::{Read, copy, sink};
    const PREFIX: &[u8] = b"PIAFILEVERSION_2.0,CTBVER1,compress\r\npmzlibcodec";
    let bound = MAX_PLOT_STYLE_INFLATED_BYTES as u64;
    let past =
        |r: &mut dyn Read| copy(&mut r.take(bound + 1), &mut sink()).is_ok_and(|n| n > bound);
    let payload = if bytes.starts_with(PREFIX) {
        let word = |at: usize| {
            bytes
                .get(at..at + 4)
                .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        };
        let (Some(announced), Some(packed)) = (word(52), word(56)) else {
            return Ok(()); // a cut header: the reader says so
        };
        if u64::from(announced) > bound {
            return Err(PlotFileError::InflatedTooLarge);
        }
        let end = 60usize.saturating_add(packed as usize).min(bytes.len());
        bytes.get(60..end).unwrap_or_default()
    } else {
        let start = bytes.iter().position(|&b| b == b'\n').map_or(0, |p| p + 1);
        &bytes[start..]
    };
    let raw_after_header = payload.get(2..).unwrap_or_default();
    if past(&mut ZlibDecoder::new(payload))
        || past(&mut DeflateDecoder::new(raw_after_header))
        || past(&mut DeflateDecoder::new(payload))
    {
        return Err(PlotFileError::InflatedTooLarge);
    }
    Ok(())
}

/// The most bytes one font file may have: 16 MiB (#1744). A TrueType face is held to this. A compiled
/// SHX is held to the smaller [`MAX_PLOT_SHX_BYTES`], which is all the SHX reader takes.
pub const MAX_PLOT_FONT_BYTES: usize = 16 << 20;
/// The most bytes one compiled SHX may have, as a font or as a shape file (a SHAPE, or a shape element
/// of a complex linetype, #1751): 8 MiB, which is the SHX reader's own limit. A file over it is
/// `plot-file-too-large` either way, since one `.shx` is often both (#1793). The shape reader also
/// stops at 128 MiB of shape files in one conversion.
pub const MAX_PLOT_SHX_BYTES: usize = 8 << 20;
/// The most distinct font files a plot looks up, and the most shape files it reads: 64 each (#1744, #1793).
pub const MAX_PLOT_FONTS: usize = 64;

#[cfg(feature = "dwg-acadrust")]
const _: () = assert!(MAX_PLOT_SHX_BYTES == acadrust::shx::MAX_FILE_BYTES);

/// A compiled SHX font read from bytes the caller holds (#1744), bounded by [`MAX_PLOT_SHX_BYTES`]
/// and the reader's own glyph and stroke limits.
///
/// # Errors
///
/// `plot-file-too-large`, or `plot-file-unreadable` with the reader's reason.
#[cfg(feature = "dwg-acadrust")]
pub fn load_shx_font(bytes: &[u8]) -> Result<acadrust::shx::ShxFont, PlotFileError> {
    if bytes.len() > MAX_PLOT_SHX_BYTES {
        return Err(PlotFileError::TooLarge(bytes.len()));
    }
    acadrust::shx::ShxFont::parse(bytes).map_err(|e| PlotFileError::Unreadable(e.to_string()))
}

/// A TrueType face read from bytes the caller holds, with what a PDF font dictionary needs of it (#1744).
#[derive(Debug, Clone)]
pub struct TrueTypeFace {
    bytes: std::sync::Arc<Vec<u8>>,
    units_per_em: u16,
    /// Advance widths in 1/1000 em for the WinAnsi codes 32 to 255 (0 where the face has no glyph).
    widths: Vec<i64>,
    bbox: [i64; 4],
    ascent: i64,
    descent: i64,
    cap_height: i64,
}

impl TrueTypeFace {
    /// The file, to embed.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Advance widths in 1/1000 em for the WinAnsi codes 32 to 255.
    #[must_use]
    pub fn widths(&self) -> &[i64] {
        &self.widths
    }

    /// The height of a capital as a fraction of the em.
    #[must_use]
    pub fn cap_ratio(&self) -> f64 {
        self.cap_height as f64 / 1000.0
    }

    /// `[xmin, ymin, xmax, ymax]`, ascent, descent and cap height in 1/1000 em, for the descriptor.
    #[must_use]
    pub fn metrics(&self) -> ([i64; 4], i64, i64, i64) {
        (self.bbox, self.ascent, self.descent, self.cap_height)
    }

    /// The em, in font units.
    #[must_use]
    pub fn units_per_em(&self) -> u16 {
        self.units_per_em
    }
}

/// The Unicode value of each WinAnsi code from 0x80 to 0x9F (0 where there is none).
const CP1252_HIGH: [u32; 32] = [
    0x20AC, 0, 0x201A, 0x0192, 0x201E, 0x2026, 0x2020, 0x2021, 0x02C6, 0x2030, 0x0160, 0x2039,
    0x0152, 0, 0x017D, 0, 0, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2013, 0x2014, 0x02DC,
    0x2122, 0x0161, 0x203A, 0x0153, 0, 0x017E, 0x0178,
];

/// A TrueType face (`glyf` outlines, a Unicode `cmap` of format 4) read from bytes the caller
/// holds, bounded by [`MAX_PLOT_FONT_BYTES`] (#1744).
///
/// # Errors
///
/// `plot-file-too-large`, `plot-file-unrecognised` when the bytes are not a TrueType file and
/// `plot-file-unreadable` when a table is cut short or the face has no usable character map.
pub fn load_truetype(bytes: &[u8]) -> Result<TrueTypeFace, PlotFileError> {
    if bytes.len() > MAX_PLOT_FONT_BYTES {
        return Err(PlotFileError::TooLarge(bytes.len()));
    }
    if !(bytes.starts_with(&[0, 1, 0, 0]) || bytes.starts_with(b"true")) {
        return Err(PlotFileError::Unrecognised);
    }
    let bad = |why: &str| PlotFileError::Unreadable(format!("TrueType: {why}"));
    let u16_at = |at: usize| -> Option<u16> {
        bytes
            .get(at..at + 2)
            .map(|b| u16::from_be_bytes([b[0], b[1]]))
    };
    let i16_at = |at: usize| u16_at(at).map(|v| v as i16);
    let u32_at = |at: usize| -> Option<u32> {
        bytes
            .get(at..at + 4)
            .map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    };
    let count = usize::from(u16_at(4).ok_or_else(|| bad("no table directory"))?);
    if count > 256 {
        return Err(bad("too many tables"));
    }
    let table = |tag: &[u8; 4]| -> Option<usize> {
        (0..count).find_map(|i| {
            let at = 12 + 16 * i;
            (bytes.get(at..at + 4)? == tag).then(|| u32_at(at + 8).map(|o| o as usize))?
        })
    };
    let head = table(b"head").ok_or_else(|| bad("no head table"))?;
    let hhea = table(b"hhea").ok_or_else(|| bad("no hhea table"))?;
    let hmtx = table(b"hmtx").ok_or_else(|| bad("no hmtx table"))?;
    let cmap = table(b"cmap").ok_or_else(|| bad("no cmap table"))?;
    let em = u16_at(head + 18)
        .filter(|e| *e >= 16)
        .ok_or_else(|| bad("bad units per em"))?;
    let per = |v: i64| v * 1000 / i64::from(em);
    let bbox = [36, 38, 40, 42].map(|o| i16_at(head + o).map_or(0, |v| per(i64::from(v))));
    let ascent = per(i64::from(i16_at(hhea + 4).unwrap_or(0)));
    let descent = per(i64::from(i16_at(hhea + 6).unwrap_or(0)));
    let metrics = usize::from(u16_at(hhea + 34).ok_or_else(|| bad("no horizontal metrics"))?);
    if metrics == 0 {
        return Err(bad("no horizontal metrics"));
    }
    let cap_height = table(b"OS/2")
        .filter(|o| u16_at(*o).is_some_and(|v| v >= 2))
        .and_then(|o| i16_at(o + 88))
        .filter(|c| *c > 0)
        .map_or(700, |c| per(i64::from(c)));
    // The Unicode map: platform 3 encoding 1, or platform 0, in format 4.
    let n_sub = usize::from(u16_at(cmap + 2).ok_or_else(|| bad("no cmap"))?);
    let sub = (0..n_sub.min(64))
        .filter_map(|i| {
            let at = cmap + 4 + 8 * i;
            let (p, e) = (u16_at(at)?, u16_at(at + 2)?);
            let off = cmap + u32_at(at + 4)? as usize;
            ((p == 3 && e == 1) || p == 0).then_some(off)
        })
        .find(|o| u16_at(*o) == Some(4))
        .ok_or_else(|| bad("no Unicode character map of format 4"))?;
    let segs = usize::from(u16_at(sub + 6).ok_or_else(|| bad("cut cmap"))? / 2);
    let glyph_of = |c: u32| -> Option<u32> {
        let c = u16::try_from(c).ok()?;
        let (ends, starts, deltas, ranges) = (
            sub + 14,
            sub + 16 + 2 * segs,
            sub + 16 + 4 * segs,
            sub + 16 + 6 * segs,
        );
        for s in 0..segs {
            if c > u16_at(ends + 2 * s)? {
                continue;
            }
            let start = u16_at(starts + 2 * s)?;
            if c < start {
                return None;
            }
            let delta = u16_at(deltas + 2 * s)?;
            let range = u16_at(ranges + 2 * s)?;
            let g = if range == 0 {
                c.wrapping_add(delta)
            } else {
                let at = ranges + 2 * s + usize::from(range) + 2 * usize::from(c - start);
                let g = u16_at(at)?;
                if g == 0 { 0 } else { g.wrapping_add(delta) }
            };
            return (g != 0).then_some(u32::from(g));
        }
        None
    };
    let advance = |g: u32| -> Option<i64> {
        let i = (g as usize).min(metrics - 1);
        u16_at(hmtx + 4 * i).map(|a| per(i64::from(a)))
    };
    let widths = (32u32..256)
        .map(|code| {
            let uni = if (0x80..0xA0).contains(&code) {
                CP1252_HIGH[(code - 0x80) as usize]
            } else {
                code
            };
            if uni == 0 {
                return 0;
            }
            glyph_of(uni).and_then(advance).unwrap_or(0)
        })
        .collect();
    Ok(TrueTypeFace {
        bytes: std::sync::Arc::new(bytes.to_vec()),
        units_per_em: em,
        widths,
        bbox,
        ascent,
        descent,
        cap_height,
    })
}

/// The built-in monochrome plot style table: all 255 colours plot black at 100 percent screening and
/// lineweight 9 (0.25 mm), the table a plot with no table of its own is drawn with (issue #1670).
#[cfg(feature = "dwg-acadrust")]
#[must_use]
pub fn default_plot_style() -> PlotStyleTable {
    let mut table = PlotStyleTable::identity("libviprs-monochrome.ctb");
    for entry in table.aci_entries.iter_mut().skip(1) {
        entry.color = Some([0, 0, 0]);
        entry.lineweight = 9;
    }
    table
}

/// The built-in PDF PC3, the JSON kind: the PDF device, text kept as text, a raster limit of 400 dpi
/// and a full bleed ISO A3 page, which only fills a layout that has no paper of its own (issue #1670).
#[must_use]
pub fn default_pc3() -> Pc3 {
    Pc3::parse(include_bytes!("default-pdf.pc3")).expect("the built-in PC3 is a JSON PC3")
}

/// What a PC3 says about the device that plots: the paper, the area of it the device prints, and
/// two settings of its PDF driver. A conversion takes them as gap-fillers under the layout's own
/// page setup (issue #1673).
#[derive(Debug, Clone, PartialEq)]
pub struct PlotDevice {
    /// The paper's width and height in millimetres.
    pub paper_mm: [f64; 2],
    /// The printable rectangle in millimetres: lower left x and y, upper right x and y.
    pub printable_mm: [f64; 4],
    /// The highest resolution a raster is kept at, in dpi (`Raster_Limit`). `None` when the PC3
    /// does not say.
    pub raster_limit_dpi: Option<f64>,
    /// Text stays text rather than outlines (`Font_Capture`). `None` when the PC3 does not say.
    pub text_as_text: Option<bool>,
    /// The PMP the PC3 names (its file name), when it names one (#1744). It is not read.
    pub pmp: Option<String>,
    pub paper_name: Option<String>,
}

impl PlotDevice {
    /// The device facts of a JSON PC3.
    pub fn from_pc3(pc3: &Pc3) -> Result<Self, Pc3Error> {
        let media = pc3.media()?;
        Ok(PlotDevice {
            paper_mm: media.size_mm,
            printable_mm: media.printable_mm,
            raster_limit_dpi: pc3
                .custom("Raster_Limit")
                .and_then(|v| v.parse::<f64>().ok())
                .filter(|v| v.is_finite() && *v > 0.0),
            text_as_text: match pc3.custom("Font_Capture") {
                Some("true") => Some(true),
                Some("false") => Some(false),
                _ => None,
            },
            pmp: pc3.pmp_name(),
            paper_name: Some(media.paper_name),
        })
    }
}
