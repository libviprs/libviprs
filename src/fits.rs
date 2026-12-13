use std::path::Path;

use thiserror::Error;

use crate::codec::EncodeError;
use crate::conversion::Interpretation;
use crate::imageio::{MetadataValue, SaveError};
use crate::pixel::{PixelFormat, SampleKind};
use crate::raster::{Raster, RasterError};
use crate::source::{DecodeLimits, SourceError};

pub(crate) const MAGIC: &[u8] = b"SIMPLE  =";

const BLOCK: usize = 2880;

const CARD: usize = 80;

const CARDS_PER_BLOCK: usize = BLOCK / CARD;

const KEYWORD_LEN: usize = 8;

const VALUE_START: usize = 10;

const VALUE_WIDTH: usize = 20;

pub const MAX_DIMENSIONS: usize = 10;

pub const MAX_HEADER_BLOCKS: usize = 256;

pub const MAX_HEADER_UNITS: usize = 128;

const UNSIGNED_16_BZERO: f64 = 32768.0;

const UNSIGNED_32_BZERO: f64 = 2_147_483_648.0;

const SIMPLE_COMMENT: &str = "file does conform to FITS standard";

const BITPIX_COMMENT: &str = "number of bits per data pixel";

const NAXIS_COMMENT: &str = "number of data axes";

const EXTEND_COMMENT: &str = "FITS dataset may contain extensions";

const PROVENANCE_COMMENTS: [&str; 2] = [
    "COMMENT   FITS (Flexible Image Transport System) format is defined in 'Astronomy",
    "COMMENT   and Astrophysics', volume 376, page 359; bibcode: 2001A&A...376..359H",
];

const GENERATED_PREFIXES: [&str; 14] = [
    "SIMPLE ",
    "BITPIX ",
    "NAXIS ",
    "NAXIS1 ",
    "NAXIS2 ",
    "NAXIS3 ",
    "EXTEND ",
    "BZERO ",
    "BSCALE ",
    "COMMENT   FITS (Flexible Image Transport System) format",
    "COMMENT   and Astrophysics', volume 376, page 359; bibcode:",
    "XTENSION",
    "PCOUNT ",
    "GCOUNT ",
];

const REPEATABLE_KEYWORDS: [&str; 4] = ["        ", "COMMENT ", "HISTORY ", "CONTINUE"];

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum FitsError {
    #[error("fits: expected the first card to open with \"SIMPLE  =\", found {found:?}")]
    BadMagic { found: String },
    #[error("fits: the file ends inside a header unit, before {expected}")]
    TruncatedHeader { expected: &'static str },
    #[error("fits: a header unit runs past the {cap}-block cap without an END card")]
    HeaderTooLong { cap: usize },
    #[error("fits: no header unit with NAXIS > 0 found in the first {searched} units")]
    NoImageUnit { searched: usize },
    #[error("fits: header card {keyword} is missing or unparseable")]
    BadHeaderCard { keyword: &'static str },
    #[error("fits: bad number of axes {naxis}; FITS images carry 1 to {MAX_DIMENSIONS}")]
    BadAxisCount { naxis: i64 },
    #[error("fits: axis {axis} has extent {extent}; axes above 3 must be size 1")]
    HighDimensionNotEmpty { axis: usize, extent: u64 },
    #[error("fits: declared image size {width}x{height}x{bands} is out of bounds")]
    DimensionOutOfBounds { width: i64, height: i64, bands: i64 },
    #[error("fits: the data segment holds {found} bytes, {needed} are declared")]
    TruncatedData { found: usize, needed: u64 },
    #[error("fits: unsupported BITPIX {bitpix}")]
    UnsupportedBitpix { bitpix: i64 },
    #[error(
        "fits: BITPIX {bitpix} carries {sample} samples, which libviprs has no pixel \
         format for yet (issue #{issue})"
    )]
    UnsupportedCarrier {
        bitpix: i64,
        sample: &'static str,
        issue: u32,
    },
    #[error(
        "fits: BITPIX {bitpix} with BSCALE {bscale} / BZERO {bzero} rescales onto \
         another sample type, which libviprs does not follow"
    )]
    UnsupportedScaling {
        bitpix: i64,
        bscale: f64,
        bzero: f64,
    },
    #[error(transparent)]
    Raster(#[from] RasterError),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Carrier {
    U8,
    U16,
    U32,
    F32,
    I16,
    I32,
}

impl Carrier {
    const fn sample_bytes(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::U16 | Self::I16 => 2,
            Self::U32 | Self::F32 | Self::I32 => 4,
        }
    }

    const fn kind(self) -> SampleKind {
        match self {
            Self::U8 => SampleKind::U8,
            Self::U16 => SampleKind::U16,
            Self::U32 => SampleKind::U32,
            Self::F32 => SampleKind::F32,
            Self::I16 => SampleKind::I16,
            Self::I32 => SampleKind::I32,
        }
    }

    const fn bitpix(self) -> (i64, Option<(i64, &'static str)>) {
        match self {
            Self::U8 => (8, None),
            Self::U16 => (
                16,
                Some((32768, "offset data range to that of unsigned short")),
            ),
            Self::U32 => (
                32,
                Some((2_147_483_648, "offset data range to that of unsigned long")),
            ),
            Self::F32 => (-32, None),
            Self::I16 => (16, None),
            Self::I32 => (32, None),
        }
    }

    fn for_format(format: PixelFormat) -> Self {
        match format.kind() {
            SampleKind::U8 | SampleKind::I8 => Self::U8,
            SampleKind::U16 | SampleKind::I16 => Self::U16,
            SampleKind::U32 | SampleKind::I32 => Self::U32,
            SampleKind::F32 => Self::F32,
        }
    }

    fn interpretation(self, bands: usize) -> Interpretation {
        match (bands, self) {
            (1, Self::U16) => Interpretation::Grey16,
            (1, _) => Interpretation::Bw,
            (3, Self::U16) => Interpretation::Rgb16,
            (3, _) => Interpretation::Srgb,
            _ => Interpretation::Multiband,
        }
    }
}

fn resolve_carrier(bitpix: i64, bscale: f64, bzero: f64) -> Result<Carrier, FitsError> {
    let unscaled = bscale == 1.0 && bzero == 0.0;
    match bitpix {
        -32 => Ok(Carrier::F32),
        8 if unscaled => Ok(Carrier::U8),
        16 if bscale == 1.0 && bzero == UNSIGNED_16_BZERO => Ok(Carrier::U16),
        16 if unscaled => Ok(Carrier::I16),
        32 if bscale == 1.0 && bzero == UNSIGNED_32_BZERO => Ok(Carrier::U32),
        32 if unscaled => Ok(Carrier::I32),
        -64 => Err(FitsError::UnsupportedCarrier {
            bitpix,
            sample: "64-bit float",
            issue: 518,
        }),
        8 | 16 | 32 => Err(FitsError::UnsupportedScaling {
            bitpix,
            bscale,
            bzero,
        }),
        other => Err(FitsError::UnsupportedBitpix { bitpix: other }),
    }
}

#[derive(Debug)]
struct HeaderUnit {
    records: Vec<String>,
    len: usize,
    naxis: i64,
    naxes: Vec<i64>,
    bitpix: i64,
    bscale: f64,
    bzero: f64,
}

fn card_keyword(card: &[u8]) -> &str {
    let field = &card[..KEYWORD_LEN.min(card.len())];
    std::str::from_utf8(field)
        .unwrap_or("")
        .trim_end_matches(' ')
}

fn card_value(card: &[u8]) -> Option<&str> {
    if card.len() < VALUE_START || &card[KEYWORD_LEN..VALUE_START] != b"= " {
        return None;
    }
    let rest = std::str::from_utf8(&card[VALUE_START..]).ok()?;
    let bytes = rest.as_bytes();
    let mut quoted = false;
    let mut end = rest.len();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'\'' => quoted = !quoted,
            b'/' if !quoted => {
                end = i;
                break;
            }
            _ => {}
        }
        i += 1;
    }
    Some(rest[..end].trim())
}

fn parse_header_unit(bytes: &[u8], offset: usize) -> Result<HeaderUnit, FitsError> {
    let mut records: Vec<String> = Vec::new();
    let mut naxis: Option<i64> = None;
    let mut naxes_by_axis: Vec<Option<i64>> = Vec::new();
    let mut bitpix: Option<i64> = None;
    let mut bscale = 1.0f64;
    let mut bzero = 0.0f64;

    for block in 0..MAX_HEADER_BLOCKS {
        let start = offset + block * BLOCK;
        let end = start
            .checked_add(BLOCK)
            .filter(|&e| e <= bytes.len())
            .ok_or(FitsError::TruncatedHeader {
                expected: "the end of a 2880-byte header block",
            })?;
        let block_bytes = &bytes[start..end];
        for slot in 0..CARDS_PER_BLOCK {
            let card = &block_bytes[slot * CARD..(slot + 1) * CARD];
            let keyword = card_keyword(card);
            if keyword == "END" {
                let unit = HeaderUnit {
                    records,
                    len: (block + 1) * BLOCK,
                    naxis: naxis.ok_or(FitsError::BadHeaderCard { keyword: "NAXIS" })?,
                    naxes: Vec::new(),
                    bitpix: bitpix.ok_or(FitsError::BadHeaderCard { keyword: "BITPIX" })?,
                    bscale,
                    bzero,
                };
                return finish_unit(unit, &naxes_by_axis);
            }
            records.push(
                String::from_utf8_lossy(card)
                    .trim_end_matches(' ')
                    .to_string(),
            );
            let Some(value) = card_value(card) else {
                continue;
            };
            match keyword {
                "BITPIX" => bitpix = value.parse::<i64>().ok(),
                "NAXIS" => naxis = value.parse::<i64>().ok(),
                "BSCALE" => bscale = parse_real(value).unwrap_or(bscale),
                "BZERO" => bzero = parse_real(value).unwrap_or(bzero),
                _ => {
                    if let Some(axis) = keyword.strip_prefix("NAXIS")
                        && let Ok(axis) = axis.parse::<usize>()
                        && (1..=MAX_DIMENSIONS).contains(&axis)
                    {
                        if naxes_by_axis.len() < axis {
                            naxes_by_axis.resize(axis, None);
                        }
                        naxes_by_axis[axis - 1] = value.parse::<i64>().ok();
                    }
                }
            }
        }
    }
    Err(FitsError::HeaderTooLong {
        cap: MAX_HEADER_BLOCKS,
    })
}

fn finish_unit(
    mut unit: HeaderUnit,
    naxes_by_axis: &[Option<i64>],
) -> Result<HeaderUnit, FitsError> {
    if unit.naxis < 0 || unit.naxis > MAX_DIMENSIONS as i64 {
        return Err(FitsError::BadAxisCount { naxis: unit.naxis });
    }
    for axis in 0..unit.naxis as usize {
        let extent = naxes_by_axis
            .get(axis)
            .copied()
            .flatten()
            .ok_or(FitsError::BadHeaderCard { keyword: "NAXISn" })?;
        unit.naxes.push(extent);
    }
    Ok(unit)
}

fn parse_real(value: &str) -> Option<f64> {
    value
        .parse::<f64>()
        .ok()
        .or_else(|| value.replace(['D', 'd'], "E").parse::<f64>().ok())
        .filter(|v| v.is_finite())
}

fn fixed_card(keyword: &str, value: &str, comment: &str) -> Vec<u8> {
    pad_card(&format!(
        "{keyword:<KEYWORD_LEN$}= {value:>VALUE_WIDTH$} / {comment}"
    ))
}

fn pad_card(text: &str) -> Vec<u8> {
    let mut card = Vec::with_capacity(CARD);
    for &byte in text.as_bytes() {
        if card.len() == CARD {
            break;
        }
        card.push(if (0x20..=0x7e).contains(&byte) {
            byte
        } else {
            b' '
        });
    }
    card.resize(CARD, b' ');
    card
}

pub fn decode_fits(bytes: &[u8], limits: DecodeLimits) -> Result<Raster, SourceError> {
    if !bytes.starts_with(MAGIC) {
        let head = &bytes[..bytes.len().min(MAGIC.len())];
        return Err(FitsError::BadMagic {
            found: String::from_utf8_lossy(head).into_owned(),
        }
        .into());
    }

    let mut offset = 0usize;
    let mut unit = parse_header_unit(bytes, offset)?;
    let mut searched = 1usize;
    while unit.naxis == 0 {
        if searched >= MAX_HEADER_UNITS {
            return Err(FitsError::NoImageUnit { searched }.into());
        }
        offset += unit.len;
        unit = parse_header_unit(bytes, offset)?;
        searched += 1;
    }

    let naxis =
        usize::try_from(unit.naxis).map_err(|_| FitsError::BadAxisCount { naxis: unit.naxis })?;
    if naxis == 0 || naxis > MAX_DIMENSIONS {
        return Err(FitsError::BadAxisCount { naxis: unit.naxis }.into());
    }
    for (axis, &extent) in unit.naxes.iter().enumerate().take(naxis).skip(3) {
        if extent != 1 {
            return Err(FitsError::HighDimensionNotEmpty {
                axis: axis + 1,
                extent: extent.unsigned_abs(),
            }
            .into());
        }
    }

    let declared_width = unit.naxes[0];
    let declared_height = if naxis >= 2 { unit.naxes[1] } else { 1 };
    let declared_bands = if naxis >= 3 { unit.naxes[2] } else { 1 };
    let out_of_bounds = || FitsError::DimensionOutOfBounds {
        width: declared_width,
        height: declared_height,
        bands: declared_bands,
    };
    let width = u32::try_from(declared_width)
        .ok()
        .filter(|&w| w > 0)
        .ok_or_else(out_of_bounds)?;
    let height = u32::try_from(declared_height)
        .ok()
        .filter(|&h| h > 0)
        .ok_or_else(out_of_bounds)?;
    let bands = u16::try_from(declared_bands)
        .ok()
        .filter(|&b| b > 0)
        .ok_or_else(out_of_bounds)?;

    let carrier = resolve_carrier(unit.bitpix, unit.bscale, unit.bzero)?;

    limits.check_coord(width, height)?;
    limits.check_pixels(width, height)?;
    let needed = limits.check_image_alloc(
        "FITS pixel buffer",
        width,
        height,
        u64::from(bands),
        carrier.sample_bytes() as u64,
    )?;

    let data_start = offset + unit.len;
    let available = bytes.len().saturating_sub(data_start);
    if (available as u64) < needed {
        return Err(FitsError::TruncatedData {
            found: available,
            needed,
        }
        .into());
    }
    let payload = &bytes[data_start..data_start + needed as usize];

    let format =
        PixelFormat::with_kind(usize::from(bands), carrier.kind()).ok_or_else(out_of_bounds)?;
    let out = deplanarise(
        payload,
        width,
        height,
        bands,
        carrier,
        unit.bscale,
        unit.bzero,
    );

    let mut raster = Raster::new_with_budget(width, height, format, out, limits.max_alloc_bytes)
        .map_err(FitsError::Raster)?;
    raster.meta.interpretation = Some(carrier.interpretation(usize::from(bands)));
    for (index, record) in unit.records.iter().enumerate() {
        raster
            .fields
            .set(&format!("fits-{index}"), record.clone().into());
    }
    Ok(raster)
}

fn deplanarise(
    payload: &[u8],
    width: u32,
    height: u32,
    bands: u16,
    carrier: Carrier,
    bscale: f64,
    bzero: f64,
) -> Vec<u8> {
    let (w, h, b) = (width as usize, height as usize, usize::from(bands));
    let sample = carrier.sample_bytes();
    let mut out = vec![0u8; w * h * b * sample];
    let scaled = carrier == Carrier::F32 && !(bscale == 1.0 && bzero == 0.0);
    for band in 0..b {
        for row in 0..h {
            let src_row = (band * h + row) * w * sample;
            let dst_row = (h - 1 - row) * w * b * sample;
            for x in 0..w {
                let src = src_row + x * sample;
                let dst = dst_row + (x * b + band) * sample;
                match carrier {
                    Carrier::U8 => out[dst] = payload[src],
                    Carrier::U16 => {
                        let raw = i16::from_be_bytes([payload[src], payload[src + 1]]);
                        let value = (i32::from(raw) + 32768) as u16;
                        out[dst..dst + 2].copy_from_slice(&value.to_ne_bytes());
                    }
                    Carrier::U32 => {
                        let mut raw = [0u8; 4];
                        raw.copy_from_slice(&payload[src..src + 4]);
                        let stored = i32::from_be_bytes(raw);
                        let value = (i64::from(stored) + 2_147_483_648) as u32;
                        out[dst..dst + 4].copy_from_slice(&value.to_ne_bytes());
                    }
                    Carrier::F32 => {
                        let mut raw = [0u8; 4];
                        raw.copy_from_slice(&payload[src..src + 4]);
                        let mut value = f32::from_be_bytes(raw);
                        if scaled {
                            value = (f64::from(value) * bscale + bzero) as f32;
                        }
                        out[dst..dst + 4].copy_from_slice(&value.to_ne_bytes());
                    }
                    Carrier::I16 => {
                        let value = i16::from_be_bytes([payload[src], payload[src + 1]]);
                        out[dst..dst + 2].copy_from_slice(&value.to_ne_bytes());
                    }
                    Carrier::I32 => {
                        let mut raw = [0u8; 4];
                        raw.copy_from_slice(&payload[src..src + 4]);
                        let value = i32::from_be_bytes(raw);
                        out[dst..dst + 4].copy_from_slice(&value.to_ne_bytes());
                    }
                }
            }
        }
    }
    out
}

impl Raster {
    pub fn encode_fits(&self) -> Result<Vec<u8>, EncodeError> {
        let format = self.format();
        let carrier = Carrier::for_format(format);
        let (width, height) = (self.width(), self.height());
        let bands = format.channels();
        let mut out = self.fits_header(carrier, width, height, bands);
        self.write_planes(&mut out, carrier);
        pad_to_block(&mut out, 0);
        Ok(out)
    }

    pub fn save_fits(&self, path: &Path) -> Result<(), SaveError> {
        let bytes = self.encode_fits().map_err(|e| match e {
            EncodeError::Io(io) => SaveError::Io(io),
            other => SaveError::Encode(crate::sink::SinkError::EncodeMsg(other.to_string())),
        })?;
        std::fs::write(path, bytes)?;
        Ok(())
    }

    fn fits_header(&self, carrier: Carrier, width: u32, height: u32, bands: usize) -> Vec<u8> {
        let (bitpix, bzero) = carrier.bitpix();
        let naxis = if bands == 1 { 2 } else { 3 };
        let mut cards = vec![
            fixed_card("SIMPLE", "T", SIMPLE_COMMENT),
            fixed_card("BITPIX", &bitpix.to_string(), BITPIX_COMMENT),
            fixed_card("NAXIS", &naxis.to_string(), NAXIS_COMMENT),
            fixed_card("NAXIS1", &width.to_string(), "length of data axis 1"),
            fixed_card("NAXIS2", &height.to_string(), "length of data axis 2"),
        ];
        if naxis == 3 {
            cards.push(fixed_card(
                "NAXIS3",
                &bands.to_string(),
                "length of data axis 3",
            ));
        }
        cards.push(fixed_card("EXTEND", "T", EXTEND_COMMENT));
        for comment in PROVENANCE_COMMENTS {
            cards.push(pad_card(comment));
        }
        if let Some((bzero, comment)) = bzero {
            cards.push(fixed_card("BZERO", &bzero.to_string(), comment));
            cards.push(fixed_card("BSCALE", "1", "default scaling factor"));
        }
        for record in self.fits_records() {
            cards.push(pad_card(&record));
        }
        cards.push(pad_card("END"));

        let mut bytes = Vec::with_capacity(cards.len() * CARD + BLOCK);
        for card in &cards {
            bytes.extend_from_slice(card);
        }
        pad_to_block(&mut bytes, b' ');
        bytes
    }

    fn fits_records(&self) -> Vec<String> {
        let names: Vec<String> = self
            .fields
            .names()
            .filter(|n| n.starts_with("fits-"))
            .map(str::to_string)
            .collect();
        let mut written: Vec<String> = Vec::new();
        let mut out: Vec<String> = Vec::new();
        for name in names {
            let Some(MetadataValue::Str(record)) = self.fields.get(&name) else {
                continue;
            };
            if GENERATED_PREFIXES
                .iter()
                .any(|prefix| record.starts_with(prefix))
            {
                continue;
            }
            let keyword: String = record.chars().take(KEYWORD_LEN).collect();
            if written.contains(&keyword) {
                continue;
            }
            out.push(record.clone());
            if !record.is_empty()
                && !REPEATABLE_KEYWORDS
                    .iter()
                    .any(|dupe| keyword.starts_with(dupe))
            {
                written.push(keyword);
            }
        }
        out
    }

    fn write_planes(&self, out: &mut Vec<u8>, carrier: Carrier) {
        let format = self.format();
        let kind = format.kind();
        let bands = format.channels();
        let sample = carrier.sample_bytes();
        let (w, h) = (self.width() as usize, self.height() as usize);
        let stride = self.stride();
        let data = self.data();
        out.reserve(w * h * bands * sample);
        for band in 0..bands {
            for row in (0..h).rev() {
                let base = row * stride;
                for x in 0..w {
                    let src = base + (x * bands + band) * sample;
                    match carrier {
                        Carrier::F32 => {
                            let mut raw = [0u8; 4];
                            raw.copy_from_slice(&data[src..src + 4]);
                            out.extend_from_slice(&f32::from_ne_bytes(raw).to_be_bytes());
                        }
                        Carrier::U8 => {
                            out.push(unsigned_sample(data, src, kind) as u8);
                        }
                        Carrier::U16 => {
                            let value = unsigned_sample(data, src, kind) as u16;
                            let stored = (i32::from(value) - 32768) as i16;
                            out.extend_from_slice(&stored.to_be_bytes());
                        }
                        Carrier::U32 => {
                            let value = unsigned_sample(data, src, kind) as u32;
                            let stored = (i64::from(value) - 2_147_483_648) as i32;
                            out.extend_from_slice(&stored.to_be_bytes());
                        }
                        Carrier::I16 => {
                            let mut raw = [0u8; 2];
                            raw.copy_from_slice(&data[src..src + 2]);
                            out.extend_from_slice(&i16::from_ne_bytes(raw).to_be_bytes());
                        }
                        Carrier::I32 => {
                            let mut raw = [0u8; 4];
                            raw.copy_from_slice(&data[src..src + 4]);
                            out.extend_from_slice(&i32::from_ne_bytes(raw).to_be_bytes());
                        }
                    }
                }
            }
        }
    }
}

fn unsigned_sample(data: &[u8], src: usize, kind: SampleKind) -> u64 {
    match kind {
        SampleKind::U8 => u64::from(data[src]),
        SampleKind::I8 => u64::from((data[src] as i8).max(0) as u8),
        SampleKind::U16 => u64::from(u16::from_ne_bytes([data[src], data[src + 1]])),
        SampleKind::I16 => {
            let raw = i16::from_ne_bytes([data[src], data[src + 1]]);
            u64::from(raw.max(0) as u16)
        }
        SampleKind::U32 => u64::from(u32::from_ne_bytes([
            data[src],
            data[src + 1],
            data[src + 2],
            data[src + 3],
        ])),
        SampleKind::I32 => {
            let raw = i32::from_ne_bytes([data[src], data[src + 1], data[src + 2], data[src + 3]]);
            u64::from(raw.max(0) as u32)
        }
        SampleKind::F32 => unreachable!(
            "write_planes routes Carrier::F32 through its own branch, which never calls this"
        ),
    }
}

fn pad_to_block(bytes: &mut Vec<u8>, fill: u8) {
    let remainder = bytes.len() % BLOCK;
    if remainder != 0 {
        bytes.resize(bytes.len() + (BLOCK - remainder), fill);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::DeclaredGeometry;

    fn header(cards: &[&str]) -> Vec<u8> {
        let mut bytes = Vec::new();
        for card in cards {
            bytes.extend_from_slice(&pad_card(card));
        }
        bytes.extend_from_slice(&pad_card("END"));
        pad_to_block(&mut bytes, b' ');
        bytes
    }

    fn mono_u8() -> Vec<u8> {
        let mut file = header(&[
            "SIMPLE  =                    T",
            "BITPIX  =                    8",
            "NAXIS   =                    2",
            "NAXIS1  =                    4",
            "NAXIS2  =                    3",
        ]);
        for row in (0..3u8).rev() {
            for x in 0..4u8 {
                file.push(row * 4 + x);
            }
        }
        pad_to_block(&mut file, 0);
        file
    }

    #[test]
    fn load_flips_the_scan_order() {
        let raster = decode_fits(&mono_u8(), DecodeLimits::default()).unwrap();
        assert_eq!(raster.width(), 4);
        assert_eq!(raster.height(), 3);
        assert_eq!(raster.format(), PixelFormat::Gray8);
        assert_eq!(
            raster.data(),
            &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
            "the first row in the file is the bottom row of the image"
        );
    }

    #[test]
    fn load_deplanarises_bands() {
        let mut file = header(&[
            "SIMPLE  =                    T",
            "BITPIX  =                    8",
            "NAXIS   =                    3",
            "NAXIS1  =                    2",
            "NAXIS2  =                    2",
            "NAXIS3  =                    3",
        ]);
        for band in 0..3u8 {
            for _ in 0..4 {
                file.push(band);
            }
        }
        pad_to_block(&mut file, 0);
        let raster = decode_fits(&file, DecodeLimits::default()).unwrap();
        assert_eq!(raster.format(), PixelFormat::Rgb8);
        assert_eq!(raster.data(), &[0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2]);
        assert_eq!(raster.interpretation(), Interpretation::Srgb);
    }

    #[test]
    fn load_reads_the_unsigned_16_convention() {
        let mut file = header(&[
            "SIMPLE  =                    T",
            "BITPIX  =                   16",
            "NAXIS   =                    2",
            "NAXIS1  =                    4",
            "NAXIS2  =                    1",
            "BZERO   =                32768",
            "BSCALE  =                    1",
        ]);
        for i in 0..4i32 {
            let stored = (i * 4097 - 32768) as i16;
            file.extend_from_slice(&stored.to_be_bytes());
        }
        pad_to_block(&mut file, 0);
        let raster = decode_fits(&file, DecodeLimits::default()).unwrap();
        assert_eq!(raster.format(), PixelFormat::Gray16);
        assert_eq!(raster.interpretation(), Interpretation::Grey16);
        let samples: Vec<u16> = raster
            .data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_ne_bytes(*c))
            .collect();
        assert_eq!(samples, vec![0, 4097, 8194, 12291]);
    }

    #[test]
    fn load_reads_the_unsigned_32_convention() {
        let mut file = header(&[
            "SIMPLE  =                    T",
            "BITPIX  =                   32",
            "NAXIS   =                    2",
            "NAXIS1  =                    4",
            "NAXIS2  =                    1",
            "BZERO   =           2147483648",
            "BSCALE  =                    1",
        ]);
        for i in [0u32, 5, 70000, u32::MAX] {
            let stored = (i64::from(i) - 2_147_483_648) as i32;
            file.extend_from_slice(&stored.to_be_bytes());
        }
        pad_to_block(&mut file, 0);
        let raster = decode_fits(&file, DecodeLimits::default()).unwrap();
        assert_eq!(
            raster.format(),
            PixelFormat::with_kind(1, SampleKind::U32).unwrap()
        );
        assert_eq!(raster.interpretation(), Interpretation::Bw);
        let samples: Vec<u32> = raster
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_ne_bytes(*c))
            .collect();
        assert_eq!(samples, vec![0, 5, 70000, u32::MAX]);
    }

    #[test]
    fn load_reads_native_signed_16() {
        let mut file = header(&[
            "SIMPLE  =                    T",
            "BITPIX  =                   16",
            "NAXIS   =                    2",
            "NAXIS1  =                    4",
            "NAXIS2  =                    3",
        ]);
        let values: [i16; 12] = [
            -32768, -32767, -1, 0, 1, 2, 100, -100, 12345, -12345, 32766, 32767,
        ];
        for v in values {
            file.extend_from_slice(&v.to_be_bytes());
        }
        pad_to_block(&mut file, 0);
        let raster = decode_fits(&file, DecodeLimits::default()).unwrap();
        assert_eq!(
            raster.format(),
            PixelFormat::with_kind(1, SampleKind::I16).unwrap()
        );
        assert_eq!(raster.interpretation(), Interpretation::Bw);
        let samples: Vec<i16> = raster
            .data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_ne_bytes(*c))
            .collect();
        assert_eq!(
            samples,
            vec![
                12345, -12345, 32766, 32767, 1, 2, 100, -100, -32768, -32767, -1, 0
            ]
        );
    }

    #[test]
    fn load_reads_native_signed_32() {
        let mut file = header(&[
            "SIMPLE  =                    T",
            "BITPIX  =                   32",
            "NAXIS   =                    2",
            "NAXIS1  =                    4",
            "NAXIS2  =                    3",
        ]);
        let values: [i32; 12] = [
            i32::MIN,
            i32::MIN + 1,
            -1,
            0,
            1,
            2,
            1_000_000,
            -1_000_000,
            123_456_789,
            -123_456_789,
            i32::MAX - 1,
            i32::MAX,
        ];
        for v in values {
            file.extend_from_slice(&v.to_be_bytes());
        }
        pad_to_block(&mut file, 0);
        let raster = decode_fits(&file, DecodeLimits::default()).unwrap();
        assert_eq!(
            raster.format(),
            PixelFormat::with_kind(1, SampleKind::I32).unwrap()
        );
        assert_eq!(raster.interpretation(), Interpretation::Bw);
        let samples: Vec<i32> = raster
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_ne_bytes(*c))
            .collect();
        assert_eq!(
            samples,
            vec![
                123_456_789,
                -123_456_789,
                i32::MAX - 1,
                i32::MAX,
                1,
                2,
                1_000_000,
                -1_000_000,
                i32::MIN,
                i32::MIN + 1,
                -1,
                0,
            ]
        );
    }

    #[test]
    fn load_applies_float_scaling() {
        let mut file = header(&[
            "SIMPLE  =                    T",
            "BITPIX  =                  -32",
            "NAXIS   =                    2",
            "NAXIS1  =                    4",
            "NAXIS2  =                    1",
            "BSCALE  =                    2",
            "BZERO   =                   10",
        ]);
        for raw in [-3.0f32, -2.0, -1.0, 0.0] {
            file.extend_from_slice(&raw.to_be_bytes());
        }
        pad_to_block(&mut file, 0);
        let raster = decode_fits(&file, DecodeLimits::default()).unwrap();
        assert_eq!(raster.format().channels(), 1);
        assert!(raster.format().is_float());
        let samples: Vec<f32> = raster
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_ne_bytes(*c))
            .collect();
        for (got, want) in samples.iter().zip([4.0f32, 6.0, 8.0, 10.0]) {
            assert!(
                (got - want).abs() < 1e-6,
                "scaled sample {got} should be {want} within 1e-6"
            );
        }
    }

    #[test]
    fn load_walks_past_an_empty_header_unit() {
        let mut file = header(&[
            "SIMPLE  =                    T",
            "BITPIX  =                    8",
            "NAXIS   =                    0",
            "EXTEND  =                    T",
        ]);
        file.extend_from_slice(&header(&[
            "XTENSION= 'IMAGE   '",
            "BITPIX  =                    8",
            "NAXIS   =                    2",
            "NAXIS1  =                    4",
            "NAXIS2  =                    1",
        ]));
        file.extend_from_slice(&[9, 8, 7, 6]);
        pad_to_block(&mut file, 0);
        let raster = decode_fits(&file, DecodeLimits::default()).unwrap();
        assert_eq!(raster.data(), &[9, 8, 7, 6]);
        assert_eq!(
            raster.get_field("fits-0").unwrap().as_str(),
            "XTENSION= 'IMAGE   '",
            "the records come from the unit that was loaded, not the primary"
        );
    }

    #[test]
    fn unreachable_carriers_name_the_issue_that_unblocks_them() {
        let cases: [(i64, f64, f64, u32); 1] = [(-64, 1.0, 0.0, 518)];
        for (bitpix, bscale, bzero, issue) in cases {
            match resolve_carrier(bitpix, bscale, bzero) {
                Err(FitsError::UnsupportedCarrier {
                    bitpix: got,
                    issue: cited,
                    ..
                }) => {
                    assert_eq!(got, bitpix);
                    assert_eq!(cited, issue, "BITPIX {bitpix} should cite issue #{issue}");
                }
                other => panic!("BITPIX {bitpix} should be refused by carrier, got {other:?}"),
            }
        }
    }

    #[test]
    fn undefined_bitpix_values_are_refused() {
        for bitpix in [64i64, 7] {
            assert!(matches!(
                resolve_carrier(bitpix, 1.0, 0.0),
                Err(FitsError::UnsupportedBitpix { .. })
            ));
        }
    }

    #[test]
    fn rescaled_integer_arrays_are_refused() {
        for (bitpix, bscale, bzero) in [(8i64, 2.0, 10.0), (8, 1.0, -128.0), (16, 1.0, 1.0)] {
            assert!(
                matches!(
                    resolve_carrier(bitpix, bscale, bzero),
                    Err(FitsError::UnsupportedScaling { .. })
                ),
                "BITPIX {bitpix} with BSCALE {bscale} / BZERO {bzero} should be refused"
            );
        }
    }

    #[test]
    fn axis_rules_match_the_reference() {
        let build = |naxis: usize, extents: &[u32]| {
            let mut cards = vec![
                "SIMPLE  =                    T".to_string(),
                "BITPIX  =                    8".to_string(),
                format!("NAXIS   = {naxis:>20}"),
            ];
            for (i, extent) in extents.iter().enumerate() {
                cards.push(format!("NAXIS{:<3}= {extent:>20}", i + 1));
            }
            let refs: Vec<&str> = cards.iter().map(String::as_str).collect();
            let mut file = header(&refs);
            file.extend_from_slice(&[0u8; 4 * 3]);
            pad_to_block(&mut file, 0);
            file
        };

        assert!(matches!(
            decode_fits(
                &build(11, &[4, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1]),
                DecodeLimits::default()
            ),
            Err(SourceError::Fits(FitsError::BadAxisCount { naxis: 11 }))
        ));
        assert!(matches!(
            decode_fits(&build(4, &[4, 3, 1, 2]), DecodeLimits::default()),
            Err(SourceError::Fits(FitsError::HighDimensionNotEmpty {
                axis: 4,
                extent: 2
            }))
        ));
        let ok = decode_fits(&build(4, &[4, 3, 1, 1]), DecodeLimits::default()).unwrap();
        assert_eq!((ok.width(), ok.height()), (4, 3));
    }

    #[test]
    fn the_parser_bounds_are_enforced() {
        let mut endless = Vec::new();
        for _ in 0..MAX_HEADER_BLOCKS + 1 {
            endless.extend_from_slice(&pad_card("SIMPLE  =                    T"));
            endless.resize(endless.len() + BLOCK - CARD, b' ');
        }
        assert!(matches!(
            decode_fits(&endless, DecodeLimits::default()),
            Err(SourceError::Fits(FitsError::HeaderTooLong { .. }))
        ));

        let short = pad_card("SIMPLE  =                    T");
        assert!(matches!(
            decode_fits(&short, DecodeLimits::default()),
            Err(SourceError::Fits(FitsError::TruncatedHeader { .. }))
        ));

        let empty_unit = header(&[
            "SIMPLE  =                    T",
            "BITPIX  =                    8",
            "NAXIS   =                    0",
        ]);
        let mut chain = Vec::new();
        for _ in 0..MAX_HEADER_UNITS + 1 {
            chain.extend_from_slice(&empty_unit);
        }
        assert!(matches!(
            decode_fits(&chain, DecodeLimits::default()),
            Err(SourceError::Fits(FitsError::NoImageUnit { .. }))
        ));
    }

    #[test]
    fn declared_geometry_is_bounded_before_allocation() {
        let bomb = |w: u32, h: u32| {
            header(&[
                "SIMPLE  =                    T",
                "BITPIX  =                    8",
                "NAXIS   =                    2",
                &format!("NAXIS1  = {w:>20}"),
                &format!("NAXIS2  = {h:>20}"),
            ])
        };
        assert!(matches!(
            decode_fits(
                &bomb(100_000, 4),
                DecodeLimits::default().with_max_coord(1024)
            ),
            Err(SourceError::CoordLimitExceeded { .. })
        ));
        assert!(matches!(
            decode_fits(
                &bomb(60_000, 60_000),
                DecodeLimits::default().with_max_pixels(1_000)
            ),
            Err(SourceError::DimensionLimitExceeded { .. })
        ));
        assert!(matches!(
            decode_fits(
                &bomb(30_000, 30_000),
                DecodeLimits::default().with_max_alloc_bytes(1_000)
            ),
            Err(SourceError::AllocLimitExceeded { .. })
        ));
    }

    #[test]
    fn the_allocation_budget_bites_at_exactly_the_declared_price() {
        let mut file = header(&[
            "SIMPLE  =                    T",
            "BITPIX  =                   16",
            "NAXIS   =                    3",
            "NAXIS1  =                    2",
            "NAXIS2  =                    2",
            "NAXIS3  =                    3",
            "BZERO   =                32768",
            "BSCALE  =                    1",
        ]);
        for sample in 0..12i32 {
            file.extend_from_slice(&((sample - 32768) as i16).to_be_bytes());
        }
        pad_to_block(&mut file, 0);

        let exact = DecodeLimits::default().with_max_alloc_bytes(24);
        let raster = decode_fits(&file, exact).expect("24 bytes is exactly a 2x2x3 ushort raster");
        assert_eq!((raster.width(), raster.height()), (2, 2));
        assert_eq!(raster.format(), PixelFormat::Rgb16);

        let short = DecodeLimits::default().with_max_alloc_bytes(23);
        let err = decode_fits(&file, short).expect_err("23 bytes is one short of the raster");
        assert!(
            matches!(
                err,
                SourceError::AllocLimitExceeded {
                    what: "FITS pixel buffer",
                    geometry: Some(DeclaredGeometry {
                        width: 2,
                        height: 2,
                        bands: 3,
                    }),
                    needed_bytes: 24,
                    max_alloc_bytes: 23,
                }
            ),
            "{err:?}"
        );
    }

    #[test]
    fn a_byte_count_past_u64_cannot_wrap_past_the_budget() {
        let file = header(&[
            "SIMPLE  =                    T",
            "BITPIX  =                  -32",
            "NAXIS   =                    3",
            &format!("NAXIS1  = {:>20}", u32::MAX),
            &format!("NAXIS2  = {:>20}", u32::MAX),
            &format!("NAXIS3  = {:>20}", u16::MAX),
        ]);
        let unbounded = DecodeLimits::default()
            .with_max_coord(u32::MAX)
            .with_max_width(u32::MAX)
            .with_max_height(u32::MAX)
            .with_max_pixels(u64::MAX)
            .with_max_alloc_bytes(u64::MAX);
        let err = decode_fits(&file, unbounded);
        assert!(
            matches!(
                err,
                Err(SourceError::AllocLimitExceeded {
                    needed_bytes: u64::MAX,
                    max_alloc_bytes: u64::MAX,
                    ..
                })
            ),
            "{err:?}"
        );
    }

    #[test]
    fn a_byte_count_of_exactly_two_to_the_64_saturates_rather_than_wrapping() {
        let file = header(&[
            "SIMPLE  =                    T",
            "BITPIX  =                  -32",
            "NAXIS   =                    3",
            &format!("NAXIS1  = {:>20}", 1u64 << 24),
            &format!("NAXIS2  = {:>20}", 1u64 << 24),
            &format!("NAXIS3  = {:>20}", 1u64 << 14),
        ]);
        let unbounded = DecodeLimits::default()
            .with_max_coord(u32::MAX)
            .with_max_width(u32::MAX)
            .with_max_height(u32::MAX)
            .with_max_pixels(u64::MAX)
            .with_max_alloc_bytes(u64::MAX);
        let err = decode_fits(&file, unbounded);
        assert!(
            matches!(
                err,
                Err(SourceError::AllocLimitExceeded {
                    needed_bytes: u64::MAX,
                    max_alloc_bytes: u64::MAX,
                    ..
                })
            ),
            "{err:?}"
        );
    }

    #[test]
    fn a_short_data_segment_is_refused() {
        let mut file = header(&[
            "SIMPLE  =                    T",
            "BITPIX  =                    8",
            "NAXIS   =                    2",
            "NAXIS1  =                    4",
            "NAXIS2  =                    3",
        ]);
        file.extend_from_slice(&[1, 2, 3, 4]);
        assert!(matches!(
            decode_fits(&file, DecodeLimits::default()),
            Err(SourceError::Fits(FitsError::TruncatedData {
                found: 4,
                needed: 12
            }))
        ));
    }

    #[test]
    fn the_truncation_check_sits_on_the_exact_declared_byte_count() {
        let head = header(&[
            "SIMPLE  =                    T",
            "BITPIX  =                    8",
            "NAXIS   =                    2",
            "NAXIS1  =                    4",
            "NAXIS2  =                    3",
        ]);

        let mut exact = head.clone();
        exact.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
        let raster = decode_fits(&exact, DecodeLimits::default())
            .expect("a payload of exactly the declared length decodes");
        assert_eq!(raster.width(), 4);
        assert_eq!(raster.height(), 3);
        assert_eq!(
            raster.data(),
            &[9, 10, 11, 12, 5, 6, 7, 8, 1, 2, 3, 4],
            "the last row in the file is the top row of the image"
        );

        let mut short = head;
        short.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
        assert!(matches!(
            decode_fits(&short, DecodeLimits::default()),
            Err(SourceError::Fits(FitsError::TruncatedData {
                found: 11,
                needed: 12
            }))
        ));
    }

    #[test]
    fn bytes_without_the_magic_are_refused() {
        match decode_fits(b"SIMPLE=T", DecodeLimits::default()) {
            Err(SourceError::Fits(FitsError::BadMagic { found })) => {
                assert_eq!(found, "SIMPLE=T");
            }
            other => panic!("expected BadMagic, got {other:?}"),
        }
    }

    #[test]
    fn encode_matches_the_reference_header_bytes() {
        let raster = Raster::new(4, 3, PixelFormat::Gray8, vec![0u8; 12]).unwrap();
        let encoded = raster.encode_fits().unwrap();
        let expected = [
            "SIMPLE  =                    T / file does conform to FITS standard",
            "BITPIX  =                    8 / number of bits per data pixel",
            "NAXIS   =                    2 / number of data axes",
            "NAXIS1  =                    4 / length of data axis 1",
            "NAXIS2  =                    3 / length of data axis 2",
            "EXTEND  =                    T / FITS dataset may contain extensions",
            "COMMENT   FITS (Flexible Image Transport System) format is defined in 'Astronomy",
            "COMMENT   and Astrophysics', volume 376, page 359; bibcode: 2001A&A...376..359H",
            "END",
        ];
        for (i, card) in expected.iter().enumerate() {
            assert_eq!(
                &encoded[i * CARD..(i + 1) * CARD],
                pad_card(card).as_slice(),
                "card {i} should match the cfitsio-generated header"
            );
        }
        assert_eq!(encoded.len(), BLOCK * 2, "one header block, one data block");
        assert!(
            encoded[expected.len() * CARD..BLOCK]
                .iter()
                .all(|&b| b == b' '),
            "the header block is space-filled after END"
        );
    }

    #[test]
    fn encode_declares_the_unsigned_16_convention() {
        let samples: Vec<u16> = vec![0, 4097, 8194, 12291];
        let mut data = Vec::new();
        for s in &samples {
            data.extend_from_slice(&s.to_ne_bytes());
        }
        let raster = Raster::new(4, 1, PixelFormat::Gray16, data).unwrap();
        let encoded = raster.encode_fits().unwrap();
        let text = String::from_utf8(encoded[..BLOCK].to_vec()).unwrap();
        assert!(text.contains("BITPIX  =                   16 / number of bits per data pixel"));
        assert!(text.contains(
            "BZERO   =                32768 / offset data range to that of unsigned short"
        ));
        assert!(text.contains("BSCALE  =                    1 / default scaling factor"));
        let stored: Vec<i16> = encoded[BLOCK..BLOCK + 8]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_be_bytes(*c))
            .collect();
        assert_eq!(stored, vec![-32768, -28671, -24574, -20477]);
    }

    #[test]
    fn encode_promotes_signed_and_32_bit_carriers_like_vips() {
        struct Case {
            kind: SampleKind,
            pixels: [i64; 4],
            bitpix_card: &'static str,
            bzero_card: Option<&'static str>,
            data: &'static [u8],
        }
        let cases = [
            Case {
                kind: SampleKind::I8,
                pixels: [-5, 0, 5, 127],
                bitpix_card: "BITPIX  =                    8 / number of bits per data pixel",
                bzero_card: None,
                data: &[5, 127, 0, 0],
            },
            Case {
                kind: SampleKind::I16,
                pixels: [-5, 0, 5, 300],
                bitpix_card: "BITPIX  =                   16 / number of bits per data pixel",
                bzero_card: Some(
                    "BZERO   =                32768 / offset data range to that of unsigned short",
                ),
                data: &[128, 5, 129, 44, 128, 0, 128, 0],
            },
            Case {
                kind: SampleKind::I32,
                pixels: [-5, 0, 5, 70000],
                bitpix_card: "BITPIX  =                   32 / number of bits per data pixel",
                bzero_card: Some(
                    "BZERO   =           2147483648 / offset data range to that of unsigned long",
                ),
                data: &[128, 0, 0, 5, 128, 1, 17, 112, 128, 0, 0, 0, 128, 0, 0, 0],
            },
            Case {
                kind: SampleKind::U32,
                pixels: [1, 0, 5, 70000],
                bitpix_card: "BITPIX  =                   32 / number of bits per data pixel",
                bzero_card: Some(
                    "BZERO   =           2147483648 / offset data range to that of unsigned long",
                ),
                data: &[128, 0, 0, 5, 128, 1, 17, 112, 128, 0, 0, 1, 128, 0, 0, 0],
            },
        ];

        for case in cases {
            let format = PixelFormat::with_kind(1, case.kind).unwrap();
            let mut data = Vec::new();
            for &p in &case.pixels {
                match case.kind {
                    SampleKind::I8 => data.push(p as i8 as u8),
                    SampleKind::I16 => data.extend_from_slice(&(p as i16).to_ne_bytes()),
                    SampleKind::I32 => data.extend_from_slice(&(p as i32).to_ne_bytes()),
                    SampleKind::U32 => data.extend_from_slice(&(p as u32).to_ne_bytes()),
                    other => unreachable!("cases cover only the four measured carriers: {other:?}"),
                }
            }
            let raster = Raster::new(2, 2, format, data).unwrap();
            let encoded = raster.encode_fits().unwrap();
            let header = String::from_utf8(encoded[..BLOCK].to_vec()).unwrap();
            assert!(
                header.contains(case.bitpix_card),
                "{:?}: expected {:?} in header:\n{header}",
                case.kind,
                case.bitpix_card
            );
            match case.bzero_card {
                Some(card) => assert!(
                    header.contains(card),
                    "{:?}: expected {:?} in header:\n{header}",
                    case.kind,
                    card
                ),
                None => assert!(
                    !header.contains("BZERO"),
                    "{:?}: expected no BZERO card in header:\n{header}",
                    case.kind
                ),
            }
            assert_eq!(
                &encoded[BLOCK..BLOCK + case.data.len()],
                case.data,
                "{:?}: data bytes should match vips fitssave",
                case.kind
            );
        }
    }

    #[test]
    fn encode_writes_planes_bottom_row_first() {
        let format = PixelFormat::with_channels(2, 1).unwrap();
        let data: Vec<u8> = (0..8u8).collect();
        let raster = Raster::new(2, 2, format, data).unwrap();
        let encoded = raster.encode_fits().unwrap();
        assert_eq!(&encoded[BLOCK..BLOCK + 8], &[4, 6, 0, 2, 5, 7, 1, 3]);
    }

    #[test]
    fn bitpix_answers_for_the_load_only_signed_carriers_too() {
        assert_eq!(Carrier::I16.bitpix(), (16, None));
        assert_eq!(Carrier::I32.bitpix(), (32, None));
    }

    #[test]
    fn write_planes_writes_the_signed_carriers_unshifted() {
        let format16 = PixelFormat::with_kind(1, SampleKind::I16).unwrap();
        let values16: [i16; 4] = [-3, 2, 100, -100];
        let mut data16 = Vec::new();
        for v in values16 {
            data16.extend_from_slice(&v.to_ne_bytes());
        }
        let raster16 = Raster::new(2, 2, format16, data16).unwrap();
        let mut out16 = Vec::new();
        raster16.write_planes(&mut out16, Carrier::I16);
        let mut want16 = Vec::new();
        for v in [values16[2], values16[3], values16[0], values16[1]] {
            want16.extend_from_slice(&v.to_be_bytes());
        }
        assert_eq!(out16, want16);

        let format32 = PixelFormat::with_kind(1, SampleKind::I32).unwrap();
        let values32: [i32; 4] = [-3, 2, 1_000_000, -1_000_000];
        let mut data32 = Vec::new();
        for v in values32 {
            data32.extend_from_slice(&v.to_ne_bytes());
        }
        let raster32 = Raster::new(2, 2, format32, data32).unwrap();
        let mut out32 = Vec::new();
        raster32.write_planes(&mut out32, Carrier::I32);
        let mut want32 = Vec::new();
        for v in [values32[2], values32[3], values32[0], values32[1]] {
            want32.extend_from_slice(&v.to_be_bytes());
        }
        assert_eq!(out32, want32);
    }

    #[test]
    fn a_generated_header_round_trips() {
        let raster = Raster::new(4, 3, PixelFormat::Gray8, (0..12u8).collect()).unwrap();
        let encoded = raster.encode_fits().unwrap();
        let back = decode_fits(&encoded, DecodeLimits::default()).unwrap();
        assert_eq!(back.data(), raster.data());
        assert_eq!(back.encode_fits().unwrap(), encoded);
    }

    #[test]
    fn attached_records_follow_the_reference_filter() {
        let mut raster = Raster::new(2, 1, PixelFormat::Gray8, vec![0, 1]).unwrap();
        for (i, record) in [
            "BITPIX  =                   99 / cfitsio writes this one",
            "OBJECT  = 'M31     '",
            "OBJECT  = 'M32     '",
            "HISTORY   first",
            "HISTORY   second",
        ]
        .iter()
        .enumerate()
        {
            raster.set_field(&format!("fits-{i}"), (*record).to_string().into());
        }
        let encoded = raster.encode_fits().unwrap();
        let text = String::from_utf8(encoded[..BLOCK].to_vec()).unwrap();
        assert!(
            !text.contains("BITPIX  =                   99"),
            "cfitsio generates BITPIX itself, so vips never writes it again"
        );
        assert!(text.contains("OBJECT  = 'M31     '"));
        assert!(
            !text.contains("OBJECT  = 'M32     '"),
            "a non-repeatable keyword is written once"
        );
        assert!(text.contains("HISTORY   first"));
        assert!(
            text.contains("HISTORY   second"),
            "HISTORY is on the repeatable list"
        );
    }

    #[test]
    fn a_quoted_value_may_contain_a_slash() {
        let card = pad_card("OBJECT  = 'a/b'      / and a comment");
        assert_eq!(card_value(&card), Some("'a/b'"));
        assert_eq!(card_keyword(&card), "OBJECT");
    }

    #[test]
    fn a_comment_card_carries_no_value() {
        assert_eq!(card_value(&pad_card("COMMENT   free text")), None);
        assert_eq!(card_value(&pad_card("")), None);
    }

    #[test]
    fn fits_reals_accept_a_fortran_exponent() {
        for spelling in ["1.0D+02", "1.0E+02", "100"] {
            let got = parse_real(spelling).unwrap();
            assert!(
                (got - 100.0).abs() < 1e-9,
                "{spelling} should parse as 100.0, got {got}"
            );
        }
        assert_eq!(parse_real("not a number"), None);
    }

    #[test]
    fn the_fuzz_corpus_decodes_or_fails_exactly_as_named() {
        let limits = DecodeLimits::default().with_max_alloc_bytes(4 * 1024 * 1024);

        let mut seen = 0usize;
        for (name, bytes) in CORPUS.iter().copied() {
            let result = decode_fits(bytes, limits);
            seen += 1;

            let ok = match name {
                "empty" | "wrong-magic" => {
                    matches!(result, Err(SourceError::Fits(FitsError::BadMagic { .. })))
                }
                "magic-only"
                | "truncated-header-block"
                | "header-without-end"
                | "header-without-end-multiblock"
                | "empty-unit-chain" => matches!(
                    result,
                    Err(SourceError::Fits(FitsError::TruncatedHeader { .. }))
                ),
                "naxis-11" => matches!(
                    result,
                    Err(SourceError::Fits(FitsError::BadAxisCount { naxis: 11 }))
                ),
                "naxis-4-higher-axis-of-2" => matches!(
                    result,
                    Err(SourceError::Fits(FitsError::HighDimensionNotEmpty {
                        axis: 4,
                        ..
                    }))
                ),
                "naxis-declared-but-absent" | "naxis1-not-a-number" | "bitpix-missing" => {
                    matches!(
                        result,
                        Err(SourceError::Fits(FitsError::BadHeaderCard { .. }))
                    )
                }
                "naxis-zero-extent" | "naxis-negative-extent" | "bands-past-u16" => matches!(
                    result,
                    Err(SourceError::Fits(FitsError::DimensionOutOfBounds { .. }))
                ),
                "bitpix-64" => matches!(
                    result,
                    Err(SourceError::Fits(FitsError::UnsupportedBitpix {
                        bitpix: 64
                    }))
                ),
                "bitpix-8-rescaled" => matches!(
                    result,
                    Err(SourceError::Fits(FitsError::UnsupportedScaling { .. }))
                ),
                "truncated-data" => matches!(
                    result,
                    Err(SourceError::Fits(FitsError::TruncatedData { .. }))
                ),
                "geometry-bomb-coord" => {
                    matches!(result, Err(SourceError::CoordLimitExceeded { .. }))
                }
                "geometry-bomb-pixels" => {
                    matches!(result, Err(SourceError::DimensionLimitExceeded { .. }))
                }
                "geometry-bomb-alloc" => {
                    matches!(result, Err(SourceError::AllocLimitExceeded { .. }))
                }
                "non-ascii-card" => result.is_ok(),
                other => {
                    assert!(
                        other.starts_with("valid-"),
                        "corpus seed {other:?} has no asserted outcome; name it \
                         after the malformation it carries or prefix it valid-"
                    );
                    result.is_ok()
                }
            };
            assert!(ok, "corpus seed {name:?} gave {result:?}");
        }
        assert!(seen >= 25, "the seeded corpus should still be in the tree");
    }

    const CORPUS: &[(&str, &[u8])] = &[
        (
            "bands-past-u16",
            include_bytes!("../fuzz/corpus/fuzz_fits/bands-past-u16"),
        ),
        (
            "bitpix-64",
            include_bytes!("../fuzz/corpus/fuzz_fits/bitpix-64"),
        ),
        (
            "bitpix-8-rescaled",
            include_bytes!("../fuzz/corpus/fuzz_fits/bitpix-8-rescaled"),
        ),
        (
            "bitpix-missing",
            include_bytes!("../fuzz/corpus/fuzz_fits/bitpix-missing"),
        ),
        ("empty", include_bytes!("../fuzz/corpus/fuzz_fits/empty")),
        (
            "empty-unit-chain",
            include_bytes!("../fuzz/corpus/fuzz_fits/empty-unit-chain"),
        ),
        (
            "geometry-bomb-alloc",
            include_bytes!("../fuzz/corpus/fuzz_fits/geometry-bomb-alloc"),
        ),
        (
            "geometry-bomb-coord",
            include_bytes!("../fuzz/corpus/fuzz_fits/geometry-bomb-coord"),
        ),
        (
            "geometry-bomb-pixels",
            include_bytes!("../fuzz/corpus/fuzz_fits/geometry-bomb-pixels"),
        ),
        (
            "header-without-end",
            include_bytes!("../fuzz/corpus/fuzz_fits/header-without-end"),
        ),
        (
            "header-without-end-multiblock",
            include_bytes!("../fuzz/corpus/fuzz_fits/header-without-end-multiblock"),
        ),
        (
            "magic-only",
            include_bytes!("../fuzz/corpus/fuzz_fits/magic-only"),
        ),
        (
            "naxis-11",
            include_bytes!("../fuzz/corpus/fuzz_fits/naxis-11"),
        ),
        (
            "naxis-4-higher-axis-of-2",
            include_bytes!("../fuzz/corpus/fuzz_fits/naxis-4-higher-axis-of-2"),
        ),
        (
            "naxis-declared-but-absent",
            include_bytes!("../fuzz/corpus/fuzz_fits/naxis-declared-but-absent"),
        ),
        (
            "naxis-negative-extent",
            include_bytes!("../fuzz/corpus/fuzz_fits/naxis-negative-extent"),
        ),
        (
            "naxis-zero-extent",
            include_bytes!("../fuzz/corpus/fuzz_fits/naxis-zero-extent"),
        ),
        (
            "naxis1-not-a-number",
            include_bytes!("../fuzz/corpus/fuzz_fits/naxis1-not-a-number"),
        ),
        (
            "non-ascii-card",
            include_bytes!("../fuzz/corpus/fuzz_fits/non-ascii-card"),
        ),
        (
            "truncated-data",
            include_bytes!("../fuzz/corpus/fuzz_fits/truncated-data"),
        ),
        (
            "truncated-header-block",
            include_bytes!("../fuzz/corpus/fuzz_fits/truncated-header-block"),
        ),
        (
            "valid-bitpix-16-signed",
            include_bytes!("../fuzz/corpus/fuzz_fits/valid-bitpix-16-signed"),
        ),
        (
            "valid-bitpix-32-signed",
            include_bytes!("../fuzz/corpus/fuzz_fits/valid-bitpix-32-signed"),
        ),
        (
            "valid-empty-primary",
            include_bytes!("../fuzz/corpus/fuzz_fits/valid-empty-primary"),
        ),
        (
            "valid-float-scaled",
            include_bytes!("../fuzz/corpus/fuzz_fits/valid-float-scaled"),
        ),
        (
            "valid-mono-uchar",
            include_bytes!("../fuzz/corpus/fuzz_fits/valid-mono-uchar"),
        ),
        (
            "valid-three-band",
            include_bytes!("../fuzz/corpus/fuzz_fits/valid-three-band"),
        ),
        (
            "valid-unsigned-16",
            include_bytes!("../fuzz/corpus/fuzz_fits/valid-unsigned-16"),
        ),
        (
            "wrong-magic",
            include_bytes!("../fuzz/corpus/fuzz_fits/wrong-magic"),
        ),
    ];

    #[test]
    #[cfg_attr(miri, ignore)]
    fn the_embedded_corpus_lists_every_seed_file() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("fuzz")
            .join("corpus")
            .join("fuzz_fits");
        let on_disk = std::fs::read_dir(&dir)
            .expect("the seeded corpus is in the tree")
            .count();
        assert_eq!(CORPUS.len(), on_disk);
    }

    #[test]
    fn every_carrier_round_trips() {
        let cases = [
            (PixelFormat::Gray8, 12usize),
            (PixelFormat::Rgb8, 36),
            (PixelFormat::Rgba8, 48),
            (PixelFormat::Gray16, 24),
            (PixelFormat::Rgb16, 72),
            (PixelFormat::Rgba16, 96),
            (PixelFormat::RgbaF32, 192),
            (PixelFormat::with_channels(5, 1).unwrap(), 60),
            (PixelFormat::with_channels(2, 4).unwrap(), 96),
            (PixelFormat::with_kind(2, SampleKind::U32).unwrap(), 96),
        ];
        for (format, len) in cases {
            let data: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
            let raster = Raster::new(4, 3, format, data).unwrap();
            let encoded = raster.encode_fits().unwrap();
            assert_eq!(encoded.len() % BLOCK, 0, "{format:?} pads to whole blocks");
            let back = decode_fits(&encoded, DecodeLimits::default()).unwrap();
            assert_eq!(back.format(), format, "{format:?} round-trips its carrier");
            assert_eq!(back.data(), raster.data(), "{format:?} round-trips pixels");
        }
    }
}
