use std::path::Path;

use thiserror::Error;

use crate::codec::EncodeError;
use crate::conversion::Interpretation;
use crate::imageio::{MetadataValue, SaveError};
use crate::pixel::PixelFormat;
use crate::raster::{Raster, RasterError, buffer_len};
use crate::source::{DecodeLimits, SourceError};

pub(crate) const MAGIC: &[u8] = b"#?RADIANCE";

const FORMAT_RGBE: &str = "32-bit_rle_rgbe";

const FORMAT_XYZE: &str = "32-bit_rle_xyze";

const COLXS: i32 = 128;

const EXP_BIAS: i32 = COLXS + 8;

const MINELEN: u32 = 8;

const MAXELEN: u32 = 0x7fff;

const MINRUN: usize = 4;

const ZERO_FLOOR: f64 = 1e-32;

const MANTISSA_SCALE: f64 = 255.9999;

const BANDS: usize = 3;

const MAX_HEADER_LINE: usize = 4096;

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum RadianceError {
    #[error("radiance: expected the magic line \"#?RADIANCE\", found {found:?}")]
    BadMagic { found: String },
    #[error("radiance: the file ends inside the header, before {expected}")]
    TruncatedHeader { expected: &'static str },
    #[error("radiance: unparseable resolution line {line:?}")]
    BadResolution { line: String },
    #[error("radiance: declared image size {width}x{height} is out of bounds")]
    DimensionOutOfBounds { width: i64, height: i64 },
    #[error("radiance: scanline {row} declares length {declared} but the image is {width} wide")]
    ScanlineLengthMismatch { row: u32, declared: u32, width: u32 },
    #[error("radiance: an encoded run overruns scanline {row}")]
    ScanlineOverrun { row: u32 },
    #[error("radiance: scanline {row} chains more than four consecutive old-style repeat markers")]
    RunawayRepeat { row: u32 },
    #[error("radiance: scanline {row} opens with a repeat marker, which has no pixel to repeat")]
    RepeatWithoutPixel { row: u32 },
    #[error("radiance: the file ends inside scanline {row}")]
    TruncatedScanline { row: u32 },
    #[error("radiance: a header line runs past the {cap}-byte cap without a newline")]
    HeaderLineTooLong { cap: usize },
    #[error("radiance: malformed header line {line:?}")]
    BadHeaderLine { line: String },
    #[error(transparent)]
    Raster(#[from] RasterError),
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct SaveOptions {
    pub exposure: Option<f64>,
    pub aspect: Option<f64>,
}

impl SaveOptions {
    #[must_use]
    pub fn with_exposure(mut self, exposure: Option<f64>) -> Self {
        self.exposure = exposure;
        self
    }

    #[must_use]
    pub fn with_aspect(mut self, aspect: Option<f64>) -> Self {
        self.aspect = aspect;
        self
    }
}

pub fn decode_radiance(bytes: &[u8], limits: DecodeLimits) -> Result<Raster, SourceError> {
    let mut cursor = Cursor::new(bytes);
    let header = read_header(&mut cursor)?;
    let (width, height) = (header.width, header.height);

    limits.check_coord(width, height)?;
    limits.check_pixels(width, height)?;
    limits.check_image_alloc(
        "Radiance pixel buffer",
        width,
        height,
        BANDS as u64,
        SAMPLE_BYTES as u64,
    )?;

    let mut data =
        vec![0u8; buffer_len(width, height, BANDS * SAMPLE_BYTES).map_err(RadianceError::Raster)?];
    let row_samples = width as usize * BANDS;
    let mut scanline = vec![[0u8; 4]; width as usize];
    for row in 0..height {
        read_scanline(&mut cursor, &mut scanline, row)?;
        let base = row as usize * row_samples * SAMPLE_BYTES;
        for (x, quad) in scanline.iter().enumerate() {
            let rgb = rgbe_to_float(*quad);
            for (band, sample) in rgb.iter().enumerate() {
                let off = base + (x * BANDS + band) * SAMPLE_BYTES;
                data[off..off + SAMPLE_BYTES].copy_from_slice(&sample.to_ne_bytes());
            }
        }
    }

    let mut raster =
        Raster::new(width, height, float_rgb(), data).map_err(RadianceError::Raster)?;
    raster.meta.interpretation = Some(Interpretation::ScRgb);
    header.attach_fields(&mut raster);
    Ok(raster)
}

impl Raster {
    pub fn encode_radiance(&self, options: SaveOptions) -> Result<Vec<u8>, EncodeError> {
        let format = self.format();
        if format != float_rgb() {
            return Err(EncodeError::encode(format!(
                "radiance carries three float bands; {format:?} has no RGBE spelling, \
                 cast to FloatF32(3) first; vips converts the colourspace to suit \
                 the container and libviprs does not"
            )));
        }
        let (width, height) = (self.width(), self.height());
        if width > i32::MAX as u32 || height > i32::MAX as u32 {
            return Err(EncodeError::encode(format!(
                "radiance cannot spell a {width}x{height} resolution line;                  both axes must fit a signed 32-bit integer"
            )));
        }

        let header = Header::for_save(self, options);
        let mut out = header.write(width, height);

        let mut scanline = vec![[0u8; 4]; width as usize];
        let data = self.data();
        let stride = self.stride();
        for row in 0..height as usize {
            let base = row * stride;
            for (x, quad) in scanline.iter_mut().enumerate() {
                let mut rgb = [0.0f64; BANDS];
                for (band, sample) in rgb.iter_mut().enumerate() {
                    let off = base + (x * BANDS + band) * SAMPLE_BYTES;
                    let mut raw = [0u8; SAMPLE_BYTES];
                    raw.copy_from_slice(&data[off..off + SAMPLE_BYTES]);
                    *sample = f64::from(f32::from_ne_bytes(raw));
                }
                *quad = float_to_rgbe(rgb);
            }
            write_scanline(&mut out, &scanline);
        }
        Ok(out)
    }

    pub fn save_radiance(&self, path: &Path, options: SaveOptions) -> Result<(), SaveError> {
        let bytes = self.encode_radiance(options).map_err(|e| match e {
            EncodeError::Io(io) => SaveError::Io(io),
            other => SaveError::Encode(crate::sink::SinkError::EncodeMsg(other.to_string())),
        })?;
        std::fs::write(path, bytes)?;
        Ok(())
    }
}

const SAMPLE_BYTES: usize = 4;

fn float_rgb() -> PixelFormat {
    PixelFormat::FloatF32(
        std::num::NonZeroU16::new(BANDS as u16).expect("the band count is non-zero"),
    )
}

pub(crate) fn encode_radiance_for_save(raster: &Raster) -> Result<Vec<u8>, SaveError> {
    raster
        .encode_radiance(SaveOptions::default())
        .map_err(encode_to_save)
}

fn encode_to_save(err: EncodeError) -> SaveError {
    match err {
        EncodeError::Io(io) => SaveError::Io(io),
        other => SaveError::Encode(crate::sink::SinkError::EncodeMsg(other.to_string())),
    }
}

fn uses_run_length(width: u32) -> bool {
    (MINELEN..=MAXELEN).contains(&width)
}

fn exp2(n: i32) -> f64 {
    debug_assert!(
        (-1022..=1023).contains(&n),
        "exp2 is only exact for normals"
    );
    f64::from_bits(((n + 1023) as u64) << 52)
}

fn frexp(x: f64) -> (f64, i32) {
    if x == 0.0 || !x.is_finite() {
        return (x, 0);
    }
    const EXP_MASK: u64 = 0x7ff << 52;
    let (bits, offset) = {
        let raw = x.to_bits();
        if raw & EXP_MASK == 0 {
            ((x * exp2(64)).to_bits(), -64)
        } else {
            (raw, 0)
        }
    };
    let raw_exp = ((bits >> 52) & 0x7ff) as i32;
    let significand = f64::from_bits((bits & !EXP_MASK) | (1022 << 52));
    (significand, raw_exp - 1022 + offset)
}

fn rgbe_to_float(quad: [u8; 4]) -> [f32; BANDS] {
    if quad[3] == 0 {
        return [0.0; BANDS];
    }
    let scale = exp2(i32::from(quad[3]) - EXP_BIAS);
    [
        ((f64::from(quad[0]) + 0.5) * scale) as f32,
        ((f64::from(quad[1]) + 0.5) * scale) as f32,
        ((f64::from(quad[2]) + 0.5) * scale) as f32,
    ]
}

fn float_to_rgbe(rgb: [f64; BANDS]) -> [u8; 4] {
    let mut d = if rgb[0] > rgb[1] { rgb[0] } else { rgb[1] };
    if rgb[2] > d {
        d = rgb[2];
    }
    if d <= ZERO_FLOOR {
        return [0; 4];
    }
    let (significand, exponent) = frexp(d);
    let scale = significand * MANTISSA_SCALE / d;
    let sample = |v: f64| if v > 0.0 { (v * scale) as u8 } else { 0 };
    [
        sample(rgb[0]),
        sample(rgb[1]),
        sample(rgb[2]),
        (exponent + COLXS) as u8,
    ]
}

const DEFAULT_PRIMS: [[f32; 2]; 4] = [
    [0.640, 0.330],
    [0.290, 0.600],
    [0.150, 0.060],
    [1.0 / 3.0, 1.0 / 3.0],
];

const PRIMS_NAMES: [[&str; 2]; 4] = [
    ["rad-prims-rx", "rad-prims-ry"],
    ["rad-prims-gx", "rad-prims-gy"],
    ["rad-prims-bx", "rad-prims-by"],
    ["rad-prims-wx", "rad-prims-wy"],
];

const COLCOR_NAMES: [&str; BANDS] = ["rad-colcor-r", "rad-colcor-g", "rad-colcor-b"];

struct Header {
    format: String,
    expos: f64,
    colcor: [f32; BANDS],
    aspect: f64,
    prims: [[f32; 2]; 4],
    width: u32,
    height: u32,
}

impl Header {
    fn defaults() -> Self {
        Self {
            format: FORMAT_RGBE.to_string(),
            expos: 1.0,
            colcor: [1.0; BANDS],
            aspect: 1.0,
            prims: DEFAULT_PRIMS,
            width: 0,
            height: 0,
        }
    }

    fn attach_fields(&self, raster: &mut Raster) {
        raster.fields.set("rad-format", self.format.clone().into());
        raster.fields.set("rad-expos", self.expos.into());
        for (name, value) in COLCOR_NAMES.iter().zip(self.colcor) {
            raster.fields.set(name, f64::from(value).into());
        }
        raster.fields.set("rad-aspect", self.aspect.into());
        for (names, values) in PRIMS_NAMES.iter().zip(self.prims) {
            for (name, value) in names.iter().zip(values) {
                raster.fields.set(name, f64::from(value).into());
            }
        }
    }

    fn for_save(raster: &Raster, options: SaveOptions) -> Self {
        let mut header = Self::defaults();
        let double = |name: &str| match raster.get_field(name) {
            Some(MetadataValue::Double(v)) => Some(v),
            Some(MetadataValue::Int(v)) => Some(v as f64),
            _ => None,
        };

        if let Some(MetadataValue::Str(value)) = raster.get_field("rad-format") {
            let value = sanitise_header_value(&value);
            if !value.is_empty() {
                header.format = value;
            }
        }
        header.expos = options
            .exposure
            .or_else(|| double("rad-expos"))
            .unwrap_or(1.0);
        header.aspect = options
            .aspect
            .or_else(|| double("rad-aspect"))
            .unwrap_or(1.0);
        for (slot, name) in header.colcor.iter_mut().zip(COLCOR_NAMES) {
            if let Some(v) = double(name) {
                *slot = v as f32;
            }
        }
        for (slots, names) in header.prims.iter_mut().zip(PRIMS_NAMES) {
            for (slot, name) in slots.iter_mut().zip(names) {
                if let Some(v) = double(name) {
                    *slot = v as f32;
                }
            }
        }
        match raster.interpretation() {
            Interpretation::ScRgb => header.format = FORMAT_RGBE.to_string(),
            Interpretation::Xyz => header.format = FORMAT_XYZE.to_string(),
            _ => {}
        }
        header
    }

    fn write(&self, width: u32, height: u32) -> Vec<u8> {
        let mut out = String::new();
        out.push_str("#?RADIANCE\n");
        out.push_str(&format!("FORMAT={}\n", self.format));
        out.push_str(&format!("EXPOSURE={}\n", c_exponential(self.expos)));
        out.push_str(&format!(
            "COLORCORR= {:.6} {:.6} {:.6}\n",
            self.colcor[0], self.colcor[1], self.colcor[2]
        ));
        out.push_str(&format!(
            "SOFTWARE=libviprs {}\n",
            env!("CARGO_PKG_VERSION")
        ));
        out.push_str(&format!("PIXASPECT={:.6}\n", self.aspect));
        out.push_str("PRIMARIES=");
        for pair in self.prims {
            for value in pair {
                out.push_str(&format!(" {value:.4}"));
            }
        }
        out.push('\n');
        out.push('\n');
        out.push_str(&format!("-Y {height:>8} +X {width:>8}\n"));
        out.into_bytes()
    }
}

fn sanitise_header_value(value: &str) -> String {
    value
        .chars()
        .filter(|c| !c.is_control())
        .collect::<String>()
        .trim()
        .to_string()
}

fn c_exponential(value: f64) -> String {
    let formatted = format!("{value:.6e}");
    let (mantissa, exponent) = formatted
        .split_once('e')
        .expect("Rust's LowerExp always emits an 'e'");
    let exponent: i32 = exponent.parse().expect("LowerExp emits a decimal exponent");
    let sign = if exponent < 0 { '-' } else { '+' };
    format!("{mantissa}e{sign}{:02}", exponent.abs())
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }

    fn line(&mut self) -> Result<Option<&'a [u8]>, RadianceError> {
        if self.pos >= self.data.len() {
            return Ok(None);
        }
        let rest = &self.data[self.pos..];
        let window = rest.len().min(MAX_HEADER_LINE);
        match rest[..window].iter().position(|&b| b == b'\n') {
            Some(end) => {
                self.pos += end + 1;
                Ok(Some(strip_cr(&rest[..end])))
            }
            None if rest.len() <= MAX_HEADER_LINE => {
                self.pos = self.data.len();
                Ok(Some(strip_cr(rest)))
            }
            None => Err(RadianceError::HeaderLineTooLong {
                cap: MAX_HEADER_LINE,
            }),
        }
    }

    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        let slice = self.data.get(self.pos..end)?;
        self.pos = end;
        Some(slice)
    }

    fn quad(&mut self) -> Option<[u8; 4]> {
        let bytes = self.take(4)?;
        Some([bytes[0], bytes[1], bytes[2], bytes[3]])
    }

    fn peek(&self) -> Option<u8> {
        self.data.get(self.pos).copied()
    }

    fn byte(&mut self) -> Option<u8> {
        let value = self.peek()?;
        self.pos += 1;
        Some(value)
    }
}

fn strip_cr(line: &[u8]) -> &[u8] {
    match line.split_last() {
        Some((b'\r', head)) => head,
        _ => line,
    }
}

fn atof(text: &[u8]) -> f64 {
    let mut i = 0;
    while i < text.len() && text[i].is_ascii_whitespace() {
        i += 1;
    }
    let start = i;
    if i < text.len() && (text[i] == b'+' || text[i] == b'-') {
        i += 1;
    }
    while i < text.len() && text[i].is_ascii_digit() {
        i += 1;
    }
    if i < text.len() && text[i] == b'.' {
        i += 1;
        while i < text.len() && text[i].is_ascii_digit() {
            i += 1;
        }
    }
    if i < text.len() && text[i] | 0x20 == b'e' {
        let mut j = i + 1;
        if j < text.len() && (text[j] == b'+' || text[j] == b'-') {
            j += 1;
        }
        if j < text.len() && text[j].is_ascii_digit() {
            while j < text.len() && text[j].is_ascii_digit() {
                j += 1;
            }
            i = j;
        }
    }
    std::str::from_utf8(&text[start..i])
        .ok()
        .and_then(|t| t.parse::<f64>().ok())
        .unwrap_or(0.0)
}

fn scan_floats<const N: usize>(text: &[u8]) -> Option<[f32; N]> {
    let mut out = [0.0f32; N];
    let mut tokens = text
        .split(|b| b.is_ascii_whitespace())
        .filter(|t| !t.is_empty());
    for slot in &mut out {
        let token = std::str::from_utf8(tokens.next()?).ok()?;
        *slot = token.parse::<f32>().ok()?;
    }
    Some(out)
}

fn read_header(cursor: &mut Cursor<'_>) -> Result<Header, RadianceError> {
    let first = cursor.line()?.unwrap_or_default();
    if first != MAGIC {
        return Err(RadianceError::BadMagic {
            found: String::from_utf8_lossy(&first[..first.len().min(32)]).into_owned(),
        });
    }

    let mut header = Header::defaults();
    loop {
        let Some(line) = cursor.line()? else {
            return Err(RadianceError::TruncatedHeader {
                expected: "the blank line that ends the header",
            });
        };
        if line.is_empty() {
            break;
        }
        process_header_line(line, &mut header)?;
    }

    let Some(resolution) = cursor.line()? else {
        return Err(RadianceError::TruncatedHeader {
            expected: "the resolution line",
        });
    };
    let (width, height) = parse_resolution(resolution)?;
    let max = i64::from(crate::imageio::DEFAULT_MAX_COORD);
    if width <= 0 || height <= 0 || width >= max || height >= max {
        return Err(RadianceError::DimensionOutOfBounds { width, height });
    }
    header.width = width as u32;
    header.height = height as u32;
    Ok(header)
}

fn process_header_line(line: &[u8], header: &mut Header) -> Result<(), RadianceError> {
    let malformed = || RadianceError::BadHeaderLine {
        line: String::from_utf8_lossy(&line[..line.len().min(80)]).into_owned(),
    };
    if line.starts_with(b"FORMAT=".as_slice()) {
    } else if let Some(rest) = line.strip_prefix(b"EXPOSURE=".as_slice()) {
        header.expos *= atof(rest);
    } else if let Some(rest) = line.strip_prefix(b"COLORCORR=".as_slice()) {
        let values = scan_floats::<BANDS>(rest).ok_or_else(malformed)?;
        for (slot, value) in header.colcor.iter_mut().zip(values) {
            *slot *= value;
        }
    } else if let Some(rest) = line.strip_prefix(b"PIXASPECT=".as_slice()) {
        header.aspect *= atof(rest);
    } else if let Some(rest) = line.strip_prefix(b"PRIMARIES=".as_slice()) {
        let values = scan_floats::<8>(rest).ok_or_else(malformed)?;
        for (index, slot) in header.prims.iter_mut().flatten().enumerate() {
            *slot = values[index];
        }
    }
    Ok(())
}

fn parse_resolution(line: &[u8]) -> Result<(i64, i64), RadianceError> {
    let malformed = || RadianceError::BadResolution {
        line: String::from_utf8_lossy(&line[..line.len().min(80)]).into_owned(),
    };
    let last = |needle: u8| line.iter().rposition(|&b| b == needle);
    let (x_at, y_at) = match (last(b'X'), last(b'Y')) {
        (Some(x), Some(y)) => (x, y),
        _ => return Err(malformed()),
    };
    let x_extent = c_atoi(&line[x_at + 1..]);
    let y_extent = c_atoi(&line[y_at + 1..]);
    if x_extent <= 0 || y_extent <= 0 {
        return Err(malformed());
    }
    if x_at > y_at {
        Ok((x_extent, y_extent))
    } else {
        Ok((y_extent, x_extent))
    }
}

fn c_atoi(text: &[u8]) -> i64 {
    let mut i = 0;
    while i < text.len() && text[i].is_ascii_whitespace() {
        i += 1;
    }
    let negative = match text.get(i) {
        Some(b'-') => {
            i += 1;
            true
        }
        Some(b'+') => {
            i += 1;
            false
        }
        _ => false,
    };
    let mut value: i64 = 0;
    while i < text.len() && text[i].is_ascii_digit() {
        value = value
            .saturating_mul(10)
            .saturating_add(i64::from(text[i] - b'0'));
        i += 1;
    }
    if negative { -value } else { value }
}

fn read_scanline(
    cursor: &mut Cursor<'_>,
    scanline: &mut [[u8; 4]],
    row: u32,
) -> Result<(), RadianceError> {
    let width = scanline.len();
    let declared_width = width as u32;
    if !uses_run_length(declared_width) || cursor.peek() != Some(2) {
        return read_scanline_old(cursor, scanline, 0, row);
    }
    if cursor.remaining() < 4 {
        return Err(RadianceError::TruncatedScanline { row });
    }
    let head = cursor
        .quad()
        .ok_or(RadianceError::TruncatedScanline { row })?;
    scanline[0] = head;
    if head[1] != 2 || head[2] & 128 != 0 {
        return read_scanline_old(cursor, scanline, 1, row);
    }
    let declared = (u32::from(head[2]) << 8) | u32::from(head[3]);
    if declared != declared_width {
        return Err(RadianceError::ScanlineLengthMismatch {
            row,
            declared,
            width: declared_width,
        });
    }

    for plane in 0..4 {
        let mut written = 0usize;
        while written < width {
            if cursor.remaining() < 2 {
                return Err(RadianceError::TruncatedScanline { row });
            }
            let code = cursor
                .byte()
                .ok_or(RadianceError::TruncatedScanline { row })?;
            let is_run = code > 128;
            let len = usize::from(if is_run { code & 127 } else { code });
            if written + len > width {
                return Err(RadianceError::ScanlineOverrun { row });
            }
            if is_run {
                let value = cursor
                    .byte()
                    .ok_or(RadianceError::TruncatedScanline { row })?;
                for slot in &mut scanline[written..written + len] {
                    slot[plane] = value;
                }
            } else {
                let bytes = cursor
                    .take(len)
                    .ok_or(RadianceError::TruncatedScanline { row })?;
                for (slot, value) in scanline[written..written + len].iter_mut().zip(bytes) {
                    slot[plane] = *value;
                }
            }
            written += len;
        }
    }
    Ok(())
}

fn read_scanline_old(
    cursor: &mut Cursor<'_>,
    scanline: &mut [[u8; 4]],
    start: usize,
    row: u32,
) -> Result<(), RadianceError> {
    let mut at = start;
    let mut shift = 0u32;
    while at < scanline.len() {
        let quad = cursor
            .quad()
            .ok_or(RadianceError::TruncatedScanline { row })?;
        if quad[0] == 1 && quad[1] == 1 && quad[2] == 1 {
            let Some(previous) = at.checked_sub(1).map(|i| scanline[i]) else {
                return Err(RadianceError::RepeatWithoutPixel { row });
            };
            let repeats = u32::from(quad[3]) << shift;
            for _ in 0..repeats {
                if at >= scanline.len() {
                    break;
                }
                scanline[at] = previous;
                at += 1;
            }
            shift += 8;
            if shift > 24 {
                return Err(RadianceError::RunawayRepeat { row });
            }
        } else {
            scanline[at] = quad;
            at += 1;
            shift = 0;
        }
    }
    Ok(())
}

fn write_scanline(out: &mut Vec<u8>, scanline: &[[u8; 4]]) {
    let width = scanline.len();
    if !uses_run_length(width as u32) {
        for quad in scanline {
            out.extend_from_slice(quad);
        }
        return;
    }
    out.extend_from_slice(&[2, 2, (width >> 8) as u8, (width & 255) as u8]);
    for plane in 0..4 {
        let mut at = 0usize;
        while at < width {
            let mut run_at = at;
            let mut run_len = 1usize;
            while run_at < width {
                run_len = 1;
                while run_len < 127
                    && run_at + run_len < width
                    && scanline[run_at + run_len][plane] == scanline[run_at][plane]
                {
                    run_len += 1;
                }
                if run_len >= MINRUN {
                    break;
                }
                run_at += run_len;
            }
            while at < run_at {
                let len = 128.min(run_at - at);
                out.push(len as u8);
                for quad in &scanline[at..at + len] {
                    out.push(quad[plane]);
                }
                at += len;
            }
            if run_len >= MINRUN {
                out.push(128 + run_len as u8);
                out.push(scanline[at][plane]);
                at += run_len;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::DeclaredGeometry;
    use std::num::NonZeroU16;

    fn float3() -> PixelFormat {
        PixelFormat::FloatF32(NonZeroU16::new(3).expect("3 is non-zero"))
    }

    fn hdr_file(header: &[&str], resolu: &str, payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"#?RADIANCE\n");
        for line in header {
            out.extend_from_slice(line.as_bytes());
            out.push(b'\n');
        }
        out.push(b'\n');
        out.extend_from_slice(resolu.as_bytes());
        out.push(b'\n');
        out.extend_from_slice(payload);
        out
    }

    fn flat_file(w: u32, h: u32, rgbe: &[[u8; 4]]) -> Vec<u8> {
        assert_eq!(rgbe.len(), (w * h) as usize, "pixel count must match wxh");
        let payload: Vec<u8> = rgbe.iter().flatten().copied().collect();
        hdr_file(
            &[&format!("FORMAT={FORMAT_RGBE}")],
            &format!("-Y {h} +X {w}"),
            &payload,
        )
    }

    fn payload_of(file: &[u8]) -> &[u8] {
        let blank = file
            .windows(2)
            .position(|w| w == b"\n\n")
            .expect("header must end with a blank line");
        let after_header = &file[blank + 2..];
        let nl = after_header
            .iter()
            .position(|&b| b == b'\n')
            .expect("resolution line must end with a newline");
        &after_header[nl + 1..]
    }

    fn float_raster(w: u32, h: u32, px: &[[f32; 3]]) -> Raster {
        assert_eq!(px.len(), (w * h) as usize, "pixel count must match wxh");
        let mut data = Vec::with_capacity(px.len() * 12);
        for p in px {
            for c in p {
                data.extend_from_slice(&c.to_ne_bytes());
            }
        }
        Raster::new(w, h, float3(), data).expect("raster")
    }

    fn radiance_error(e: SourceError) -> RadianceError {
        match e {
            SourceError::Radiance(r) => r,
            other => panic!("expected SourceError::Radiance, got {other:?}"),
        }
    }

    #[test]
    fn decode_flat_scanline_matches_the_vips_half_bit_constant() {
        let px = [
            [255, 255, 255, 128],
            [128, 128, 128, 128],
            [64, 32, 16, 129],
            [255, 0, 0, 140],
            [0, 0, 0, 0],
            [1, 2, 3, 0],
        ];
        let raster = decode_radiance(&flat_file(6, 1, &px), DecodeLimits::default())
            .expect("the 6x1 oracle file decodes");

        assert_eq!(raster.width(), 6);
        assert_eq!(raster.height(), 1);
        assert_eq!(raster.format(), float3());
        assert_eq!(raster.interpretation(), Interpretation::ScRgb);

        let expected: [[f64; 3]; 6] = [
            [0.998046875, 0.998046875, 0.998046875],
            [0.501953125, 0.501953125, 0.501953125],
            [0.50390625, 0.25390625, 0.12890625],
            [4088.0, 8.0, 8.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ];
        for (x, want) in expected.iter().enumerate() {
            let got = raster.getpoint(x as u32, 0);
            assert_eq!(got.len(), 3, "a decoded .hdr pixel has three bands");
            for (band, (g, w)) in got.iter().zip(want).enumerate() {
                let tol = w.abs().max(1.0) * 1e-6;
                assert!(
                    (g - w).abs() <= tol,
                    "pixel {x} band {band}: got {g}, vips 8.18.4 printed {w}"
                );
            }
        }
    }

    #[test]
    fn magic_line_must_be_exactly_radiance() {
        let good = flat_file(2, 1, &[[1, 2, 3, 128], [4, 5, 6, 128]]);

        let mut rgbe = good.clone();
        rgbe.splice(0..MAGIC.len(), b"#?RGBE\0\0\0\0".iter().copied());
        rgbe.splice(0..10, b"#?RGBE\n".iter().copied());
        assert!(
            matches!(
                radiance_error(decode_radiance(&rgbe, DecodeLimits::default()).unwrap_err()),
                RadianceError::BadMagic { .. }
            ),
            "#?RGBE is not a Radiance magic; vips routes such a file elsewhere"
        );

        let mut long = good.clone();
        long.splice(0..0, b"#?RADIANCEX\n".iter().copied());
        assert!(matches!(
            radiance_error(decode_radiance(&long, DecodeLimits::default()).unwrap_err()),
            RadianceError::BadMagic { .. }
        ));

        assert!(decode_radiance(&[], DecodeLimits::default()).is_err());
    }

    #[test]
    fn resolution_line_orientation_matches_vips() {
        let payload: Vec<u8> = (0..6u8)
            .flat_map(|i| [i + 10, i + 20, i + 30, 128])
            .collect();
        for (resolu, want_w, want_h) in [
            ("-Y 1 +X 6", 6, 1),
            ("+X 6 +Y 1", 1, 6),
            ("-Y 1 -X 6", 6, 1),
        ] {
            let file = hdr_file(&[&format!("FORMAT={FORMAT_RGBE}")], resolu, &payload);
            let raster = decode_radiance(&file, DecodeLimits::default())
                .unwrap_or_else(|e| panic!("{resolu:?} should decode: {e}"));
            assert_eq!(
                (raster.width(), raster.height()),
                (want_w, want_h),
                "{resolu:?} geometry"
            );
        }
    }

    #[test]
    fn decode_rle_scanline_matches_the_vips_encoder_output() {
        let payload: [u8; 23] = [
            2, 2, 0, 16, 144, 127, 134, 63, 10, 7, 15, 23, 31, 39, 47, 55, 63, 71, 79, 144, 31,
            144, 129,
        ];
        let file = hdr_file(&[&format!("FORMAT={FORMAT_RGBE}")], "-Y 1 +X 16", &payload);
        let raster = decode_radiance(&file, DecodeLimits::default()).expect("vips's own RLE bytes");
        assert_eq!((raster.width(), raster.height()), (16, 1));

        let greens = [
            63u8, 63, 63, 63, 63, 63, 7, 15, 23, 31, 39, 47, 55, 63, 71, 79,
        ];
        for (x, want_g) in greens.iter().enumerate() {
            let got = raster.getpoint(x as u32, 0);
            let scale = f64::from(2.0f32).powi(129 - EXP_BIAS);
            let mantissa = |v: f64| (v / scale - 0.5).round() as u8;
            assert_eq!(mantissa(got[0]), 127, "pixel {x} red");
            assert_eq!(mantissa(got[1]), *want_g, "pixel {x} green");
            assert_eq!(mantissa(got[2]), 31, "pixel {x} blue");
        }
    }

    #[test]
    fn rle_scanline_length_marker_must_match_the_declared_width() {
        let mut payload: Vec<u8> = vec![
            2, 2, 0, 15, 144, 127, 134, 63, 10, 7, 15, 23, 31, 39, 47, 55, 63, 71, 79, 144, 31,
            144, 129,
        ];
        payload.push(0);
        let file = hdr_file(&[&format!("FORMAT={FORMAT_RGBE}")], "-Y 1 +X 16", &payload);
        let err = radiance_error(decode_radiance(&file, DecodeLimits::default()).unwrap_err());
        assert!(
            matches!(
                err,
                RadianceError::ScanlineLengthMismatch {
                    row: 0,
                    declared: 15,
                    width: 16
                }
            ),
            "got {err:?}"
        );
    }

    #[test]
    fn rle_run_may_not_overrun_the_scanline() {
        let payload: Vec<u8> = vec![2, 2, 0, 16, 228, 127, 144, 63, 144, 31, 144, 129];
        let file = hdr_file(&[&format!("FORMAT={FORMAT_RGBE}")], "-Y 1 +X 16", &payload);
        let err = radiance_error(decode_radiance(&file, DecodeLimits::default()).unwrap_err());
        assert!(
            matches!(err, RadianceError::ScanlineOverrun { row: 0 }),
            "got {err:?}"
        );
    }

    #[test]
    fn chained_old_style_repeat_markers_are_rejected() {
        let mut payload = vec![0u8, 0, 0, 0];
        for _ in 0..8 {
            payload.extend_from_slice(&[1, 1, 1, 0]);
        }
        let file = hdr_file(&[&format!("FORMAT={FORMAT_RGBE}")], "-Y 1 +X 4", &payload);
        assert_eq!(file.len(), 81, "the #539 reproducer is 81 bytes");

        let err = radiance_error(decode_radiance(&file, DecodeLimits::default()).unwrap_err());
        assert!(
            matches!(err, RadianceError::RunawayRepeat { row: 0 }),
            "got {err:?}"
        );

        let mut ok_payload = vec![9u8, 9, 9, 128];
        for _ in 0..3 {
            ok_payload.extend_from_slice(&[1, 1, 1, 0]);
        }
        ok_payload.extend_from_slice(&[7, 7, 7, 128]);
        ok_payload.extend_from_slice(&[8, 8, 8, 128]);
        ok_payload.extend_from_slice(&[6, 6, 6, 128]);
        ok_payload.extend_from_slice(&[5, 5, 5, 128]);
        let ok = hdr_file(
            &[&format!("FORMAT={FORMAT_RGBE}")],
            "-Y 1 +X 5",
            &ok_payload,
        );
        assert!(
            decode_radiance(&ok, DecodeLimits::default()).is_ok(),
            "three chained zero-count markers are accepted by vips"
        );
    }

    #[test]
    fn old_style_repeat_marker_needs_a_preceding_pixel() {
        let payload = vec![1u8, 1, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let file = hdr_file(&[&format!("FORMAT={FORMAT_RGBE}")], "-Y 1 +X 4", &payload);
        let err = radiance_error(decode_radiance(&file, DecodeLimits::default()).unwrap_err());
        assert!(
            matches!(err, RadianceError::RepeatWithoutPixel { row: 0 }),
            "got {err:?}"
        );
    }

    #[test]
    fn truncated_pixel_data_is_rejected() {
        let short_flat = hdr_file(
            &[&format!("FORMAT={FORMAT_RGBE}")],
            "-Y 1 +X 4",
            &[1, 2, 3, 128, 4, 5, 6, 128, 7, 8, 9, 128],
        );
        let err =
            radiance_error(decode_radiance(&short_flat, DecodeLimits::default()).unwrap_err());
        assert!(
            matches!(err, RadianceError::TruncatedScanline { row: 0 }),
            "got {err:?}"
        );

        let short_rle = hdr_file(
            &[&format!("FORMAT={FORMAT_RGBE}")],
            "-Y 1 +X 16",
            &[2, 2, 0, 16, 144, 127, 134],
        );
        let err = radiance_error(decode_radiance(&short_rle, DecodeLimits::default()).unwrap_err());
        assert!(
            matches!(err, RadianceError::TruncatedScanline { row: 0 }),
            "got {err:?}"
        );
    }

    #[test]
    fn header_scalars_land_under_the_vips_field_names() {
        let file = hdr_file(
            &[
                &format!("FORMAT={FORMAT_RGBE}"),
                "EXPOSURE=2.5",
                "COLORCORR= 1.5 2.5 3.5",
                "PIXASPECT=1.25",
                "PRIMARIES= 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8",
                "VIEW= -vp 0 0 0",
            ],
            "-Y 1 +X 2",
            &[1, 2, 3, 128, 4, 5, 6, 128],
        );
        let raster = decode_radiance(&file, DecodeLimits::default()).expect("decodes");

        let double = |name: &str| {
            raster
                .get_field(name)
                .unwrap_or_else(|| panic!("{name} should be set"))
                .as_f64()
        };
        let cases: [(&str, f64); 13] = [
            ("rad-expos", 2.5),
            ("rad-colcor-r", 1.5),
            ("rad-colcor-g", 2.5),
            ("rad-colcor-b", 3.5),
            ("rad-aspect", 1.25),
            ("rad-prims-rx", 0.1),
            ("rad-prims-ry", 0.2),
            ("rad-prims-gx", 0.3),
            ("rad-prims-gy", 0.4),
            ("rad-prims-bx", 0.5),
            ("rad-prims-by", 0.6),
            ("rad-prims-wx", 0.7),
            ("rad-prims-wy", 0.8),
        ];
        for (name, want) in cases {
            let got = double(name);
            let tolerance = if name == "rad-expos" || name == "rad-aspect" {
                1e-12
            } else {
                f64::from(f32::EPSILON) * want.abs()
            };
            assert!(
                (got - want).abs() <= tolerance,
                "{name}: got {got}, expected {want} within {tolerance}"
            );
        }
        assert_eq!(
            raster
                .get_field("rad-format")
                .expect("rad-format")
                .as_str()
                .to_string(),
            FORMAT_RGBE
        );
    }

    #[test]
    fn the_format_line_is_ignored_exactly_as_vips_ignores_it() {
        let mut headers: Vec<Vec<String>> = vec![
            vec![format!("FORMAT={FORMAT_RGBE}")],
            vec![format!("FORMAT={FORMAT_XYZE}")],
            vec!["FORMAT=something_else".to_string()],
            vec![],
        ];
        for header in &mut headers {
            let lines: Vec<&str> = header.iter().map(String::as_str).collect();
            let file = hdr_file(&lines, "-Y 1 +X 2", &[1, 2, 3, 128, 4, 5, 6, 128]);
            let raster = decode_radiance(&file, DecodeLimits::default()).expect("decodes");
            assert_eq!(
                raster.interpretation(),
                Interpretation::ScRgb,
                "vips tags every .hdr scRGB, whatever {lines:?} declares"
            );
            assert_eq!(
                raster.get_field("rad-format").expect("rad-format").as_str(),
                FORMAT_RGBE,
                "the COLRFMT default is what vips publishes, for {lines:?}"
            );
        }
    }

    #[test]
    fn save_writes_the_xyze_format_line_for_an_xyz_raster() {
        let px: Vec<[f32; 3]> = (0..6).map(|i| [1.0, i as f32 / 8.0, 0.25]).collect();
        let mut raster = float_raster(6, 1, &px);
        raster.meta.interpretation = Some(Interpretation::Xyz);
        let file = raster
            .encode_radiance(SaveOptions::default())
            .expect("encodes");
        let text = String::from_utf8_lossy(&file[..file.len().min(256)]).to_string();
        assert!(
            text.contains(&format!("FORMAT={FORMAT_XYZE}\n")),
            "an Xyz raster writes the CIE format line: {text:?}"
        );
        assert_eq!(
            decode_radiance(&file, DecodeLimits::default())
                .expect("decodes")
                .interpretation(),
            Interpretation::ScRgb,
            "and reading it back gives scRGB, because the load side cannot see it"
        );
    }

    #[test]
    fn decode_enforces_the_decode_budget() {
        let px = [[1u8, 2, 3, 128]; 6];
        let file = flat_file(6, 1, &px);

        let err = decode_radiance(&file, DecodeLimits::default().with_max_coord(4)).unwrap_err();
        assert!(
            matches!(err, SourceError::CoordLimitExceeded { width: 6, .. }),
            "got {err:?}"
        );

        let err = decode_radiance(&file, DecodeLimits::default().with_max_pixels(3)).unwrap_err();
        assert!(
            matches!(err, SourceError::DimensionLimitExceeded { width: 6, .. }),
            "got {err:?}"
        );

        let err =
            decode_radiance(&file, DecodeLimits::default().with_max_alloc_bytes(8)).unwrap_err();
        assert!(
            matches!(
                err,
                SourceError::AllocLimitExceeded {
                    needed_bytes: 72,
                    max_alloc_bytes: 8,
                    ..
                }
            ),
            "got {err:?}"
        );
    }

    #[test]
    fn the_decode_budget_bites_at_exactly_the_declared_price() {
        let px = [[1u8, 2, 3, 128]; 6];
        let file = flat_file(6, 1, &px);

        let exact = DecodeLimits::default().with_max_alloc_bytes(72);
        let raster = decode_radiance(&file, exact).expect("72 bytes is exactly a 6x1 RGB float");
        assert_eq!((raster.width(), raster.height()), (6, 1));

        let short = DecodeLimits::default().with_max_alloc_bytes(71);
        let err = decode_radiance(&file, short).unwrap_err();
        assert!(
            matches!(
                err,
                SourceError::AllocLimitExceeded {
                    what: "Radiance pixel buffer",
                    geometry: Some(DeclaredGeometry {
                        width: 6,
                        height: 1,
                        bands: 3,
                    }),
                    needed_bytes: 72,
                    max_alloc_bytes: 71,
                }
            ),
            "got {err:?}"
        );
    }

    #[allow(clippy::excessive_precision)]
    #[test]
    fn encode_matches_vips_float2rad_setcolr() {
        let px: [[f32; 3]; 12] = [
            [1.0, 0.5, 0.25],
            [0.0, 0.0, 0.0],
            [1e-33, 1e-33, 1e-33],
            [1e-31, 0.0, 0.0],
            [4088.0, 8.0, 8.0],
            [-1.0, 2.0, -3.0],
            [65504.0, 1.0, 0.001],
            [0.998046875, 0.501953125, 0.12890625],
            [f32::INFINITY, 1.0, 1.0],
            [2.0, 2.0, 2.0],
            [0.998046875, 0.998046875, 0.998046875],
            [3.0517578125e-05, 1.0, 1.0],
        ];
        let want: [u8; 48] = [
            127, 63, 31, 129, 0, 0, 0, 0, 0, 0, 0, 0, 129, 0, 0, 26, 255, 0, 0, 140, 0, 127, 0,
            130, 255, 0, 0, 144, 255, 128, 32, 128, 0, 0, 0, 128, 127, 127, 127, 130, 255, 255,
            255, 128, 0, 127, 127, 129,
        ];

        let raster = float_raster(6, 2, &px);
        let file = raster
            .encode_radiance(SaveOptions::default())
            .expect("a FloatF32(3) raster encodes");
        assert_eq!(
            payload_of(&file),
            &want[..],
            "the RGBE payload must match vips float2rad byte for byte"
        );
    }

    #[test]
    fn encode_run_length_encodes_inside_the_vips_size_range() {
        let mut px = Vec::new();
        for i in 0..16u32 {
            let g = if i < 6 { 0.5 } else { (i - 5) as f32 / 16.0 };
            px.push([1.0f32, g, 0.25]);
        }
        let want: [u8; 23] = [
            2, 2, 0, 16, 144, 127, 134, 63, 10, 7, 15, 23, 31, 39, 47, 55, 63, 71, 79, 144, 31,
            144, 129,
        ];
        let file = float_raster(16, 1, &px)
            .encode_radiance(SaveOptions::default())
            .expect("encodes");
        assert_eq!(payload_of(&file), &want[..]);
    }

    #[test]
    fn encode_writes_flat_scanlines_below_the_size_range() {
        let px: Vec<[f32; 3]> = (0..8).map(|i| [1.0, i as f32 / 8.0, 0.25]).collect();
        let raster = float_raster(4, 2, &px);
        let file = raster
            .encode_radiance(SaveOptions::default())
            .expect("encodes");
        assert_eq!(
            payload_of(&file).len(),
            4 * 4 * 2,
            "below MINELEN vips writes flat scanlines, four bytes per pixel"
        );
        let back = decode_radiance(&file, DecodeLimits::default()).expect("round trip");
        assert_eq!((back.width(), back.height()), (4, 2));
    }

    #[test]
    fn the_encode_decode_pair_is_the_identity_on_normalised_quadruples() {
        let mut quads: Vec<[u8; 4]> = Vec::new();
        for e in [23u8, 24, 40, 64, 100, 128, 136, 180, 200, 254, 255] {
            for mx in [128u8, 129, 170, 200, 254, 255] {
                for other in [0u8, 1, mx / 3, mx / 2, mx - 1, mx] {
                    quads.push([mx, other, (other / 2).min(mx), e]);
                    quads.push([other, mx, (other / 3).min(mx), e]);
                }
            }
        }
        while !quads.len().is_multiple_of(6) {
            quads.push([255, 128, 128, 128]);
        }
        let h = (quads.len() / 6) as u32;
        let file = flat_file(6, h, &quads);
        let raster = decode_radiance(&file, DecodeLimits::default()).expect("decodes");
        let again = raster
            .encode_radiance(SaveOptions::default())
            .expect("re-encodes");
        assert_eq!(
            payload_of(&again),
            payload_of(&file),
            "float2rad after rad2float must be the identity on normalised RGBE"
        );
    }

    #[test]
    fn encode_rejects_anything_but_three_band_float() {
        let rgb8 = Raster::new(4, 1, PixelFormat::Rgb8, vec![9u8; 12]).unwrap();
        let mono = Raster::new(
            4,
            1,
            PixelFormat::FloatF32(NonZeroU16::new(1).unwrap()),
            vec![0u8; 16],
        )
        .unwrap();
        let rgba = Raster::new(4, 1, PixelFormat::RgbaF32, vec![0u8; 64]).unwrap();
        for raster in [rgb8, mono, rgba] {
            let fmt = raster.format();
            match raster.encode_radiance(SaveOptions::default()) {
                Err(EncodeError::Encode(_)) => {}
                other => panic!("{fmt:?} should be rejected, got {other:?}"),
            }
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn save_radiance_writes_a_file_decode_radiance_reads_back() {
        let px: Vec<[f32; 3]> = (0..6).map(|i| [1.0, i as f32 / 8.0, 0.25]).collect();
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("out.hdr");
        float_raster(6, 1, &px)
            .save_radiance(
                &path,
                SaveOptions {
                    exposure: Some(4.0),
                    ..Default::default()
                },
            )
            .expect("saves");

        let bytes = std::fs::read(&path).expect("reads back");
        let text = String::from_utf8_lossy(&bytes[..bytes.len().min(256)]).to_string();
        assert!(text.starts_with("#?RADIANCE\n"), "header: {text:?}");
        assert!(
            text.contains(&format!("FORMAT={FORMAT_RGBE}\n")),
            "{text:?}"
        );
        assert!(text.contains("-Y        1 +X        6\n"), "{text:?}");

        let back = decode_radiance(&bytes, DecodeLimits::default()).expect("decodes");
        assert_eq!((back.width(), back.height()), (6, 1));
        assert_eq!(back.interpretation(), Interpretation::ScRgb);
        let expos = back.get_field("rad-expos").expect("rad-expos").as_f64();
        assert!((expos - 4.0).abs() <= 1e-9, "got {expos}");
    }

    #[test]
    fn hostile_header_fields_cannot_corrupt_a_save() {
        let px: Vec<[f32; 3]> = (0..6).map(|i| [1.0, i as f32 / 8.0, 0.25]).collect();
        let mut raster = float_raster(6, 1, &px);
        raster.set_field("rad-expos", "not a number".into());
        raster.set_field("rad-aspect", MetadataValue::Blob(vec![1, 2, 3]));
        raster.meta.interpretation = Some(Interpretation::Multiband);
        raster.set_field("rad-format", "x\n\n-Y 9 +X 9".into());

        let file = raster
            .encode_radiance(SaveOptions::default())
            .expect("a hostile field is a fallback, not a failure");
        assert_eq!(
            file.windows(2).filter(|w| *w == b"\n\n").count(),
            1,
            "exactly one blank line, the one that ends the header"
        );
        let back = decode_radiance(&file, DecodeLimits::default()).expect("decodes");
        assert_eq!(
            (back.width(), back.height()),
            (6, 1),
            "the injected `-Y 9 +X 9` must not have become the resolution line"
        );
        let first = back.getpoint(0, 0);
        assert!(
            (first[0] - 0.99609375).abs() <= 1e-9,
            "red should quantise to 127.5/128, got {}",
            first[0]
        );
    }

    #[test]
    fn the_fuzz_corpus_decodes_or_fails_exactly_as_named() {
        let limits = DecodeLimits::default().with_max_alloc_bytes(4 * 1024 * 1024);

        let mut seen = 0usize;
        for (name, bytes) in CORPUS.iter().copied() {
            let result = decode_radiance(bytes, limits);
            seen += 1;

            let ok = match name {
                "issue-539-chained-old-rle-markers" => {
                    assert_eq!(bytes.len(), 81, "the #539 reproducer is 81 bytes");
                    matches!(
                        result,
                        Err(SourceError::Radiance(RadianceError::RunawayRepeat { .. }))
                    )
                }
                "rle-length-marker-mismatch" => matches!(
                    result,
                    Err(SourceError::Radiance(
                        RadianceError::ScanlineLengthMismatch { .. }
                    ))
                ),
                "rle-run-overruns-scanline" => matches!(
                    result,
                    Err(SourceError::Radiance(RadianceError::ScanlineOverrun { .. }))
                ),
                "old-rle-marker-without-pixel" => matches!(
                    result,
                    Err(SourceError::Radiance(
                        RadianceError::RepeatWithoutPixel { .. }
                    ))
                ),
                "truncated-pixel-data" => matches!(
                    result,
                    Err(SourceError::Radiance(
                        RadianceError::TruncatedScanline { .. }
                    ))
                ),
                "header-without-blank-line" | "magic-only" => matches!(
                    result,
                    Err(SourceError::Radiance(RadianceError::TruncatedHeader { .. }))
                ),
                "unparseable-resolution" => matches!(
                    result,
                    Err(SourceError::Radiance(RadianceError::BadResolution { .. }))
                ),
                "resolution-out-of-bounds" => matches!(
                    result,
                    Err(SourceError::Radiance(
                        RadianceError::DimensionOutOfBounds { .. }
                    ))
                ),
                "rle-bomb" => matches!(result, Err(SourceError::AllocLimitExceeded { .. })),
                "empty" => matches!(
                    result,
                    Err(SourceError::Radiance(RadianceError::BadMagic { .. }))
                ),
                _ => {
                    assert!(
                        name.starts_with("valid-")
                            || name == "dos-line-endings"
                            || name == "x-major-resolution",
                        "unclassified corpus entry {name}"
                    );
                    result.is_ok()
                }
            };
            assert!(ok, "corpus entry {name}: got {result:?}");
        }
        assert_eq!(seen, 16, "the corpus should still hold sixteen seeds");
    }

    const CORPUS: &[(&str, &[u8])] = &[
        (
            "dos-line-endings",
            include_bytes!("../fuzz/corpus/fuzz_radiance/dos-line-endings"),
        ),
        (
            "empty",
            include_bytes!("../fuzz/corpus/fuzz_radiance/empty"),
        ),
        (
            "header-without-blank-line",
            include_bytes!("../fuzz/corpus/fuzz_radiance/header-without-blank-line"),
        ),
        (
            "issue-539-chained-old-rle-markers",
            include_bytes!("../fuzz/corpus/fuzz_radiance/issue-539-chained-old-rle-markers"),
        ),
        (
            "magic-only",
            include_bytes!("../fuzz/corpus/fuzz_radiance/magic-only"),
        ),
        (
            "old-rle-marker-without-pixel",
            include_bytes!("../fuzz/corpus/fuzz_radiance/old-rle-marker-without-pixel"),
        ),
        (
            "resolution-out-of-bounds",
            include_bytes!("../fuzz/corpus/fuzz_radiance/resolution-out-of-bounds"),
        ),
        (
            "rle-bomb",
            include_bytes!("../fuzz/corpus/fuzz_radiance/rle-bomb"),
        ),
        (
            "rle-length-marker-mismatch",
            include_bytes!("../fuzz/corpus/fuzz_radiance/rle-length-marker-mismatch"),
        ),
        (
            "rle-run-overruns-scanline",
            include_bytes!("../fuzz/corpus/fuzz_radiance/rle-run-overruns-scanline"),
        ),
        (
            "truncated-pixel-data",
            include_bytes!("../fuzz/corpus/fuzz_radiance/truncated-pixel-data"),
        ),
        (
            "unparseable-resolution",
            include_bytes!("../fuzz/corpus/fuzz_radiance/unparseable-resolution"),
        ),
        (
            "valid-flat",
            include_bytes!("../fuzz/corpus/fuzz_radiance/valid-flat"),
        ),
        (
            "valid-rle",
            include_bytes!("../fuzz/corpus/fuzz_radiance/valid-rle"),
        ),
        (
            "valid-xyze",
            include_bytes!("../fuzz/corpus/fuzz_radiance/valid-xyze"),
        ),
        (
            "x-major-resolution",
            include_bytes!("../fuzz/corpus/fuzz_radiance/x-major-resolution"),
        ),
    ];

    #[test]
    #[cfg_attr(miri, ignore)]
    fn the_embedded_corpus_lists_every_seed_file() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("fuzz")
            .join("corpus")
            .join("fuzz_radiance");
        let on_disk = std::fs::read_dir(&dir)
            .expect("the seeded corpus is in the tree")
            .count();
        assert_eq!(CORPUS.len(), on_disk);
    }

    #[test]
    fn save_options_default_to_the_rasters_own_header_scalars() {
        let explicit = SaveOptions {
            exposure: None,
            aspect: None,
        };
        let updated = SaveOptions {
            ..Default::default()
        };
        assert_eq!(SaveOptions::default(), explicit);
        assert_eq!(updated, explicit);
    }
}
