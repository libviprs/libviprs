use std::num::NonZeroU16;

use thiserror::Error;

use crate::conversion::Interpretation;
use crate::pixel::PixelFormat;
use crate::raster::{Raster, RasterError};
use crate::source::{DecodeLimits, SourceError};

pub const HEADER_1_BYTES: usize = 348;

pub const HEADER_2_BYTES: usize = 540;

pub const DEFAULT_DATA_OFFSET_1: u64 = 352;

pub const DEFAULT_DATA_OFFSET_2: u64 = 544;

pub const MAX_RANK: usize = 7;

pub(crate) const MAGIC_1_SINGLE: &[u8; 4] = b"n+1\0";

pub(crate) const MAGIC_1_PAIR: &[u8; 4] = b"ni1\0";

pub(crate) const MAGIC_2_SINGLE: &[u8; 8] = b"n+2\0\r\n\x1a\n";

pub(crate) const MAGIC_2_PAIR: &[u8; 8] = b"ni2\0\r\n\x1a\n";

pub(crate) const SIZEOF_HDR_1_LE: &[u8; 4] = &[0x5c, 0x01, 0x00, 0x00];

pub(crate) const SIZEOF_HDR_1_BE: &[u8; 4] = &[0x00, 0x00, 0x01, 0x5c];

pub(crate) const SIZEOF_HDR_2_LE: &[u8; 4] = &[0x1c, 0x02, 0x00, 0x00];

pub(crate) const SIZEOF_HDR_2_BE: &[u8; 4] = &[0x00, 0x00, 0x02, 0x1c];

pub(crate) const MAGIC_1_AT: usize = 344;

pub(crate) const MAGIC_2_AT: usize = 4;

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum NiftiError {
    #[error("nifti: need at least {needed} bytes to read a header, found {found}")]
    ShortHeader { found: usize, needed: usize },
    #[error("nifti: sizeof_hdr is {found}, which is neither 348 nor 540 in either byte order")]
    BadSizeofHdr { found: i32 },
    #[error(
        "nifti: a {header_bytes}-byte header carries magic {magic:?}, which declares \
         version {declared}"
    )]
    VersionMismatch {
        header_bytes: usize,
        magic: String,
        declared: u8,
    },
    #[error(
        "nifti: this 348-byte header carries magic {magic:?} rather than a NIfTI one, \
         so it is the Analyze 7.5 dialect, whose container is decided by the filename \
         a buffer decode does not have"
    )]
    AnalyzeDialect { magic: String },
    #[error(
        "nifti: magic {magic:?} is the two-file form, so the voxels are in a sibling \
         .img rather than in these bytes"
    )]
    PairedHeader { magic: String },
    #[error("nifti: dim[0] is {found}, which is outside the 0..={max} a rank may take")]
    BadRank { found: i64, max: usize },
    #[error("nifti: dim[1] is {found}, and the first axis has to be positive")]
    BadExtent { found: i64 },
    #[error(
        "nifti: dim[1..={rank}] multiply out past the largest raster coordinate, so the \
         geometry cannot be represented at all"
    )]
    DimensionOverflow { rank: usize },
    #[error("nifti: datatype {datatype} is not a datatype this format defines")]
    UnknownDatatype { datatype: i16 },
    #[error(
        "nifti: datatype {datatype} ({name}) carries {sample} samples, which libviprs \
         has no pixel format for yet"
    )]
    UnsupportedCarrier {
        datatype: i16,
        name: &'static str,
        sample: &'static str,
    },
    #[error("nifti: datatype {datatype} ({name}) carries no voxel data")]
    EmptyDatatype { datatype: i16, name: &'static str },
    #[error("nifti: the voxel array needs {needed} bytes from offset {offset}, found {found}")]
    TruncatedData {
        offset: u64,
        found: u64,
        needed: u64,
    },
    #[error(transparent)]
    Raster(#[from] RasterError),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Version {
    One,
    Two,
}

impl Version {
    const fn header_bytes(self) -> usize {
        match self {
            Self::One => HEADER_1_BYTES,
            Self::Two => HEADER_2_BYTES,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Endian {
    Little,
    Big,
}

impl Endian {
    fn i16(self, b: [u8; 2]) -> i16 {
        match self {
            Self::Little => i16::from_le_bytes(b),
            Self::Big => i16::from_be_bytes(b),
        }
    }

    fn i32(self, b: [u8; 4]) -> i32 {
        match self {
            Self::Little => i32::from_le_bytes(b),
            Self::Big => i32::from_be_bytes(b),
        }
    }

    fn i64(self, b: [u8; 8]) -> i64 {
        match self {
            Self::Little => i64::from_le_bytes(b),
            Self::Big => i64::from_be_bytes(b),
        }
    }

    fn f32(self, b: [u8; 4]) -> f32 {
        match self {
            Self::Little => f32::from_le_bytes(b),
            Self::Big => f32::from_be_bytes(b),
        }
    }

    fn f64(self, b: [u8; 8]) -> f64 {
        match self {
            Self::Little => f64::from_le_bytes(b),
            Self::Big => f64::from_be_bytes(b),
        }
    }

    fn u16(self, b: [u8; 2]) -> u16 {
        match self {
            Self::Little => u16::from_le_bytes(b),
            Self::Big => u16::from_be_bytes(b),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Carrier {
    U8,
    U16,
    F32,
    Rgb24,
    Rgba32,
}

impl Carrier {
    const fn bands(self) -> u64 {
        match self {
            Self::U8 | Self::U16 | Self::F32 => 1,
            Self::Rgb24 => 3,
            Self::Rgba32 => 4,
        }
    }

    const fn sample_bytes(self) -> u64 {
        match self {
            Self::U8 | Self::Rgb24 | Self::Rgba32 => 1,
            Self::U16 => 2,
            Self::F32 => 4,
        }
    }

    const fn pixel_format(self) -> PixelFormat {
        match self {
            Self::U8 => PixelFormat::Gray8,
            Self::U16 => PixelFormat::Gray16,
            Self::F32 => PixelFormat::FloatF32(NonZeroU16::MIN),
            Self::Rgb24 => PixelFormat::Rgb8,
            Self::Rgba32 => PixelFormat::Rgba8,
        }
    }

    #[cfg(test)]
    const ALL: [Self; 5] = [Self::U8, Self::U16, Self::F32, Self::Rgb24, Self::Rgba32];

    const fn interpretation(self) -> Interpretation {
        match self {
            Self::U8 | Self::U16 | Self::F32 => Interpretation::Bw,
            Self::Rgb24 | Self::Rgba32 => Interpretation::Srgb,
        }
    }
}

fn carrier_for(datatype: i16) -> Result<Carrier, NiftiError> {
    let unsupported = |name, sample| {
        Err(NiftiError::UnsupportedCarrier {
            datatype,
            name,
            sample,
        })
    };
    match datatype {
        2 => Ok(Carrier::U8),
        512 => Ok(Carrier::U16),
        16 => Ok(Carrier::F32),
        128 => Ok(Carrier::Rgb24),
        2304 => Ok(Carrier::Rgba32),
        0 => Err(NiftiError::EmptyDatatype {
            datatype,
            name: "DT_NONE",
        }),
        1 => Err(NiftiError::EmptyDatatype {
            datatype,
            name: "DT_BINARY",
        }),
        255 => Err(NiftiError::EmptyDatatype {
            datatype,
            name: "DT_ALL",
        }),
        256 => unsupported("INT8", "signed 8-bit"),
        4 => unsupported("INT16", "signed 16-bit"),
        8 => unsupported("INT32", "signed 32-bit"),
        768 => unsupported("UINT32", "unsigned 32-bit"),
        64 => unsupported("FLOAT64", "64-bit float"),
        1024 => unsupported("INT64", "signed 64-bit"),
        1280 => unsupported("UINT64", "unsigned 64-bit"),
        1536 => unsupported("FLOAT128", "128-bit float"),
        32 => unsupported("COMPLEX64", "64-bit complex"),
        1792 => unsupported("COMPLEX128", "128-bit complex"),
        2048 => unsupported("COMPLEX256", "256-bit complex"),
        _ => Err(NiftiError::UnknownDatatype { datatype }),
    }
}

fn magic_version(magic: [u8; 4]) -> u8 {
    if magic[0] == b'n'
        && (magic[1] == b'i' || magic[1] == b'+')
        && magic[2].is_ascii_digit()
        && magic[2] != b'0'
        && magic[3] == 0
    {
        magic[2] - b'0'
    } else {
        0
    }
}

const fn magic_is_single_file(magic: [u8; 4]) -> bool {
    magic[1] == b'+'
}

fn show_magic(magic: &[u8]) -> String {
    magic
        .iter()
        .map(|&b| {
            if b.is_ascii_graphic() {
                char::from(b).to_string()
            } else {
                format!("\\x{b:02x}")
            }
        })
        .collect()
}

fn header_version(bytes: &[u8]) -> Result<(Version, Endian), NiftiError> {
    if bytes.len() < HEADER_1_BYTES {
        return Err(NiftiError::ShortHeader {
            found: bytes.len(),
            needed: HEADER_1_BYTES,
        });
    }
    let raw: [u8; 4] = bytes[..4]
        .try_into()
        .expect("four bytes of a 348-byte head");
    for endian in [Endian::Little, Endian::Big] {
        let sizeof_hdr = endian.i32(raw);
        let (version, at, width) = match sizeof_hdr {
            348 => (Version::One, MAGIC_1_AT, 4),
            540 => (Version::Two, MAGIC_2_AT, 8),
            _ => continue,
        };
        let magic: [u8; 4] = bytes[at..at + 4]
            .try_into()
            .expect("four magic bytes inside a 348-byte head");
        let declared = magic_version(magic);
        let wanted = match version {
            Version::One => 1,
            Version::Two => 2,
        };
        if declared == wanted {
            return Ok((version, endian));
        }
        if declared == 0 && version == Version::One {
            return Err(NiftiError::AnalyzeDialect {
                magic: show_magic(&magic),
            });
        }
        return Err(NiftiError::VersionMismatch {
            header_bytes: version.header_bytes(),
            magic: show_magic(&bytes[at..at + width]),
            declared,
        });
    }
    Err(NiftiError::BadSizeofHdr {
        found: i32::from_le_bytes(raw),
    })
}

fn field_endian(bytes: &[u8], version: Version, sentinel: Endian) -> Endian {
    match version {
        Version::Two => sentinel,
        Version::One => {
            let raw: [u8; 2] = take(bytes, 40);
            if (1..=MAX_RANK as i16).contains(&i16::from_le_bytes(raw)) {
                Endian::Little
            } else if (1..=MAX_RANK as i16).contains(&i16::from_be_bytes(raw)) {
                Endian::Big
            } else {
                sentinel
            }
        }
    }
}

struct Header {
    version: Version,
    endian: Endian,
    magic: Vec<u8>,
    single_file: bool,
    datatype: i16,
    bitpix: i16,
    dim: [i64; 8],
    pixdim: [f64; 8],
    vox_offset: f64,
    scl_slope: f64,
    scl_inter: f64,
    descrip: String,
    intent_name: String,
}

fn take<const N: usize>(bytes: &[u8], at: usize) -> [u8; N] {
    bytes[at..at + N]
        .try_into()
        .expect("caller checked the header length")
}

fn text(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

impl Header {
    fn parse(bytes: &[u8], version: Version, endian: Endian) -> Result<Self, NiftiError> {
        let need = version.header_bytes();
        if bytes.len() < need {
            return Err(NiftiError::ShortHeader {
                found: bytes.len(),
                needed: need,
            });
        }
        let mut dim = [0i64; 8];
        let mut pixdim = [0f64; 8];
        let header = match version {
            Version::One => {
                for (i, slot) in dim.iter_mut().enumerate() {
                    *slot = i64::from(endian.i16(take(bytes, 40 + i * 2)));
                }
                for (i, slot) in pixdim.iter_mut().enumerate() {
                    *slot = f64::from(endian.f32(take(bytes, 76 + i * 4)));
                }
                Self {
                    version,
                    endian,
                    magic: bytes[MAGIC_1_AT..MAGIC_1_AT + 4].to_vec(),
                    single_file: magic_is_single_file(take(bytes, MAGIC_1_AT)),
                    datatype: endian.i16(take(bytes, 70)),
                    bitpix: endian.i16(take(bytes, 72)),
                    dim,
                    pixdim,
                    vox_offset: f64::from(endian.f32(take(bytes, 108))),
                    scl_slope: f64::from(endian.f32(take(bytes, 112))),
                    scl_inter: f64::from(endian.f32(take(bytes, 116))),
                    descrip: text(&bytes[148..228]),
                    intent_name: text(&bytes[328..344]),
                }
            }
            Version::Two => {
                for (i, slot) in dim.iter_mut().enumerate() {
                    *slot = endian.i64(take(bytes, 16 + i * 8));
                }
                for (i, slot) in pixdim.iter_mut().enumerate() {
                    *slot = endian.f64(take(bytes, 104 + i * 8));
                }
                Self {
                    version,
                    endian,
                    magic: bytes[MAGIC_2_AT..MAGIC_2_AT + 8].to_vec(),
                    single_file: magic_is_single_file(take(bytes, MAGIC_2_AT)),
                    datatype: endian.i16(take(bytes, 12)),
                    bitpix: endian.i16(take(bytes, 14)),
                    dim,
                    pixdim,
                    vox_offset: endian.i64(take(bytes, 168)) as f64,
                    scl_slope: endian.f64(take(bytes, 176)),
                    scl_inter: endian.f64(take(bytes, 184)),
                    descrip: text(&bytes[240..320]),
                    intent_name: text(&bytes[508..524]),
                }
            }
        };
        Ok(header)
    }

    fn geometry(&self) -> Result<(u32, u32), NiftiError> {
        let rank = self.dim[0];
        if !(0..=MAX_RANK as i64).contains(&rank) {
            return Err(NiftiError::BadRank {
                found: rank,
                max: MAX_RANK,
            });
        }
        if rank == 0 {
            return Ok((1, 1));
        }
        let rank = rank as usize;
        if self.dim[1] <= 0 {
            return Err(NiftiError::BadExtent { found: self.dim[1] });
        }
        let mut height: i64 = 1;
        for &dim in self.dim.iter().take(rank + 1).skip(2) {
            let extent = dim.max(1);
            height = height
                .checked_mul(extent)
                .ok_or(NiftiError::DimensionOverflow { rank })?;
        }
        let width =
            u32::try_from(self.dim[1]).map_err(|_| NiftiError::DimensionOverflow { rank })?;
        let height = u32::try_from(height).map_err(|_| NiftiError::DimensionOverflow { rank })?;
        Ok((width, height))
    }

    fn data_offset(&self) -> u64 {
        let declared = if self.vox_offset.is_finite() {
            self.vox_offset.trunc()
        } else {
            0.0
        };
        let floor = self.version.header_bytes() as u64;
        if declared <= 0.0 {
            return floor;
        }
        let declared = declared as u64;
        declared.max(floor)
    }
}

pub fn decode_nifti(bytes: &[u8], limits: DecodeLimits) -> Result<Raster, SourceError> {
    let (version, sentinel) = header_version(bytes)?;
    let endian = field_endian(bytes, version, sentinel);
    let header = Header::parse(bytes, version, endian)?;
    if !header.single_file {
        return Err(NiftiError::PairedHeader {
            magic: show_magic(&header.magic),
        }
        .into());
    }
    let carrier = carrier_for(header.datatype)?;
    let (width, height) = header.geometry()?;

    limits.check_coord(width, height)?;
    limits.check_pixels(width, height)?;
    let needed = limits.check_image_alloc(
        "NIfTI voxel buffer",
        width,
        height,
        carrier.bands(),
        carrier.sample_bytes(),
    )?;

    let offset = header.data_offset();
    let available = (bytes.len() as u64).saturating_sub(offset);
    if available < needed {
        return Err(NiftiError::TruncatedData {
            offset,
            found: available,
            needed,
        }
        .into());
    }
    let start = offset as usize;
    let payload = &bytes[start..start + needed as usize];

    let data = to_native(payload, carrier, endian);

    let mut raster = Raster::new_with_budget(
        width,
        height,
        carrier.pixel_format(),
        data,
        limits.max_alloc_bytes,
    )
    .map_err(NiftiError::Raster)?;
    raster.meta.interpretation = Some(carrier.interpretation());
    header.attach(&mut raster);
    Ok(raster)
}

fn to_native(payload: &[u8], carrier: Carrier, endian: Endian) -> Vec<u8> {
    match carrier {
        Carrier::U8 | Carrier::Rgb24 | Carrier::Rgba32 => payload.to_vec(),
        Carrier::U16 => payload
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|c| endian.u16(*c).to_ne_bytes())
            .collect(),
        Carrier::F32 => payload
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|c| {
                let value = endian.f32(*c);
                let value = if value.is_finite() { value } else { 0.0 };
                value.to_ne_bytes()
            })
            .collect(),
    }
}

impl Header {
    fn attach(&self, raster: &mut Raster) {
        let version = match self.version {
            Version::One => 1i64,
            Version::Two => 2,
        };
        let endian = match self.endian {
            Endian::Little => "LSB_FIRST",
            Endian::Big => "MSB_FIRST",
        };
        raster.fields.set("nifti-version", version.into());
        raster.fields.set("nifti-byte-order", endian.into());
        raster
            .fields
            .set("nifti-magic", show_magic(&self.magic).into());
        raster
            .fields
            .set("nifti-datatype", i64::from(self.datatype).into());
        raster
            .fields
            .set("nifti-bitpix", i64::from(self.bitpix).into());
        raster
            .fields
            .set("nifti-vox_offset", self.vox_offset.into());
        raster.fields.set("nifti-scl_slope", self.scl_slope.into());
        raster.fields.set("nifti-scl_inter", self.scl_inter.into());
        raster
            .fields
            .set("nifti-descrip", self.descrip.clone().into());
        raster
            .fields
            .set("nifti-intent_name", self.intent_name.clone().into());
        for (i, value) in self.dim.iter().enumerate() {
            raster
                .fields
                .set(&format!("nifti-dim[{i}]"), (*value).into());
        }
        for (i, value) in self.pixdim.iter().enumerate() {
            raster
                .fields
                .set(&format!("nifti-pixdim[{i}]"), (*value).into());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(name: &str) -> Vec<u8> {
        match name {
            "bad_dt1.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/bad_dt1.nii"
            ))
            .to_vec(),
            "bad_dt3.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/bad_dt3.nii"
            ))
            .to_vec(),
            "bad_dt9999.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/bad_dt9999.nii"
            ))
            .to_vec(),
            "bad_empty.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/bad_empty.nii"
            ))
            .to_vec(),
            "bad_magic_n2_in_n1.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/bad_magic_n2_in_n1.nii"
            ))
            .to_vec(),
            "bad_magic_nonul.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/bad_magic_nonul.nii"
            ))
            .to_vec(),
            "bad_magic.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/bad_magic.nii"
            ))
            .to_vec(),
            "bad_onebyte.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/bad_onebyte.nii"
            ))
            .to_vec(),
            "bad_sizeof_swapped.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/bad_sizeof_swapped.nii"
            ))
            .to_vec(),
            "bad_sizeof0.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/bad_sizeof0.nii"
            ))
            .to_vec(),
            "bad_sizeof349.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/bad_sizeof349.nii"
            ))
            .to_vec(),
            "bad_sizeof540.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/bad_sizeof540.nii"
            ))
            .to_vec(),
            "bad_trunc100.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/bad_trunc100.nii"
            ))
            .to_vec(),
            "bad_trunc347.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/bad_trunc347.nii"
            ))
            .to_vec(),
            "bad_trunc348.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/bad_trunc348.nii"
            ))
            .to_vec(),
            "bad_voxoff_eof.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/bad_voxoff_eof.nii"
            ))
            .to_vec(),
            "bad_voxoff_frac.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/bad_voxoff_frac.nii"
            ))
            .to_vec(),
            "bad_voxoff_neg.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/bad_voxoff_neg.nii"
            ))
            .to_vec(),
            "bad_voxoff_small.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/bad_voxoff_small.nii"
            ))
            .to_vec(),
            "dim_rank1_6.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/dim_rank1_6.nii"
            ))
            .to_vec(),
            "dim_rank2_2x3.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/dim_rank2_2x3.nii"
            ))
            .to_vec(),
            "dim_rank3_2x3x2.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/dim_rank3_2x3x2.nii"
            ))
            .to_vec(),
            "dim_rank4_2x3x2x2.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/dim_rank4_2x3x2x2.nii"
            ))
            .to_vec(),
            "dim_rank5_2x2x2x2x2.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/dim_rank5_2x2x2x2x2.nii"
            ))
            .to_vec(),
            "dim_rank7_all2.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/dim_rank7_all2.nii"
            ))
            .to_vec(),
            "dimedge_dim_all_32767.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/dimedge_dim_all_32767.nii"
            ))
            .to_vec(),
            "dimedge_dim0_eight.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/dimedge_dim0_eight.nii"
            ))
            .to_vec(),
            "dimedge_dim0_negative.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/dimedge_dim0_negative.nii"
            ))
            .to_vec(),
            "dimedge_dim0_zero.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/dimedge_dim0_zero.nii"
            ))
            .to_vec(),
            "dimedge_dim1_negative.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/dimedge_dim1_negative.nii"
            ))
            .to_vec(),
            "dimedge_dim1_zero.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/dimedge_dim1_zero.nii"
            ))
            .to_vec(),
            "dimedge_dim2_zero_mid_array.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/dimedge_dim2_zero_mid_array.nii"
            ))
            .to_vec(),
            "dt1024_int64.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/dt1024_int64.nii"
            ))
            .to_vec(),
            "dt128_rgb24.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/dt128_rgb24.nii"
            ))
            .to_vec(),
            "dt1280_uint64.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/dt1280_uint64.nii"
            ))
            .to_vec(),
            "dt1536_float128.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/dt1536_float128.nii"
            ))
            .to_vec(),
            "dt16_float32.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/dt16_float32.nii"
            ))
            .to_vec(),
            "dt1792_complex128.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/dt1792_complex128.nii"
            ))
            .to_vec(),
            "dt2_uint8.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/dt2_uint8.nii"
            ))
            .to_vec(),
            "dt2048_complex256.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/dt2048_complex256.nii"
            ))
            .to_vec(),
            "dt2304_rgba32.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/dt2304_rgba32.nii"
            ))
            .to_vec(),
            "dt256_int8.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/dt256_int8.nii"
            ))
            .to_vec(),
            "dt32_complex64.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/dt32_complex64.nii"
            ))
            .to_vec(),
            "dt4_int16.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/dt4_int16.nii"
            ))
            .to_vec(),
            "dt512_uint16.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/dt512_uint16.nii"
            ))
            .to_vec(),
            "dt64_float64.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/dt64_float64.nii"
            ))
            .to_vec(),
            "dt768_uint32.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/dt768_uint32.nii"
            ))
            .to_vec(),
            "dt8_int32.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/dt8_int32.nii"
            ))
            .to_vec(),
            "endian_nifti1_int16_be.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/endian_nifti1_int16_be.nii"
            ))
            .to_vec(),
            "endian_nifti2_int16_be.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/endian_nifti2_int16_be.nii"
            ))
            .to_vec(),
            "endian_nifti2_int16_le.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/endian_nifti2_int16_le.nii"
            ))
            .to_vec(),
            "float_float32_be.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/float_float32_be.nii"
            ))
            .to_vec(),
            "float_float32.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/float_float32.nii"
            ))
            .to_vec(),
            "magic_zero_analyze.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/magic_zero_analyze.nii"
            ))
            .to_vec(),
            "n2_magic_tail_mangled.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/n2_magic_tail_mangled.nii"
            ))
            .to_vec(),
            "n2_magic_tail_partial.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/n2_magic_tail_partial.nii"
            ))
            .to_vec(),
            "nii_with_ni1_magic.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/nii_with_ni1_magic.nii"
            ))
            .to_vec(),
            "pair_n1.hdr" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/pair_n1.hdr"
            ))
            .to_vec(),
            "pair_n2.hdr" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/pair_n2.hdr"
            ))
            .to_vec(),
            "ver_n2_single.nii" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-nifti/fixtures/ver_n2_single.nii"
            ))
            .to_vec(),
            other => panic!("fixture {other} is not embedded"),
        }
    }

    const BYTE_ORDER_FIXTURES: [&str; 4] = [
        "bad_sizeof_swapped.nii",
        "dimedge_dim0_eight.nii",
        "dimedge_dim0_zero.nii",
        "endian_nifti1_int16_be.nii",
    ];

    fn decoded(name: &str) -> Raster {
        decode_nifti(&fixture(name), DecodeLimits::default())
            .unwrap_or_else(|e| panic!("{name} should decode: {e}"))
    }

    fn refused(name: &str) -> SourceError {
        decode_nifti(&fixture(name), DecodeLimits::default())
            .expect_err(&format!("{name} should be refused"))
    }

    fn u16_samples(raster: &Raster) -> Vec<u16> {
        raster
            .data()
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(u16::from_ne_bytes)
            .collect()
    }

    fn f32_samples(raster: &Raster) -> Vec<f32> {
        raster
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_ne_bytes)
            .collect()
    }

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    fn poke_i16(bytes: &mut [u8], at: usize, value: i16) {
        bytes[at..at + 2].copy_from_slice(&value.to_le_bytes());
    }

    fn poke_f32(bytes: &mut [u8], at: usize, value: f32) {
        bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }

    #[test]
    fn the_carrier_table_agrees_with_pixel_format() {
        for carrier in Carrier::ALL {
            let from_price = PixelFormat::with_channels(
                carrier.bands() as usize,
                carrier.sample_bytes() as usize,
            )
            .unwrap_or_else(|| panic!("{carrier:?} prices a shape no PixelFormat holds"));
            assert_eq!(
                carrier.pixel_format(),
                from_price,
                "{carrier:?} names one format and prices another"
            );
        }
    }

    #[test]
    fn a_uint8_ramp_loads_the_reference_voxels() {
        let raster = decoded("dt2_uint8.nii");
        assert_eq!((raster.width(), raster.height()), (2, 3));
        assert_eq!(raster.format(), PixelFormat::Gray8);
        assert_eq!(raster.meta.interpretation, Some(Interpretation::Bw));
        assert_eq!(raster.data(), &[128, 129, 130, 131, 132, 133]);
    }

    #[test]
    fn a_uint16_ramp_is_reassembled_in_the_files_byte_order() {
        let raster = decoded("dt512_uint16.nii");
        assert_eq!((raster.width(), raster.height()), (2, 3));
        assert_eq!(raster.format(), PixelFormat::Gray16);
        assert_eq!(
            u16_samples(&raster),
            vec![33152, 33666, 34180, 34694, 35208, 35722]
        );
    }

    #[test]
    fn a_big_endian_uint16_array_is_swapped_into_host_order() {
        let mut be = fixture("endian_nifti1_int16_be.nii");
        assert_eq!(
            &be[352..364],
            &[
                0x81, 0x80, 0x83, 0x82, 0x85, 0x84, 0x87, 0x86, 0x89, 0x88, 0x8b, 0x8a
            ],
            "the fixture has to be the byte-swapped one, or this proves nothing"
        );
        be[70..72].copy_from_slice(&512i16.to_be_bytes());
        let raster = decode_nifti(&be, DecodeLimits::default()).expect("uint16, big-endian");
        assert_eq!((raster.width(), raster.height()), (2, 3));
        assert_eq!(raster.format(), PixelFormat::Gray16);
        assert_eq!(
            u16_samples(&raster),
            vec![33152, 33666, 34180, 34694, 35208, 35722],
            "the same six values the little-endian file gives"
        );
        assert_eq!(
            raster.data(),
            decoded("dt512_uint16.nii").data(),
            "and byte for byte the same buffer"
        );
    }

    #[test]
    fn rgb24_and_rgba32_carry_interleaved_bands() {
        let rgb = decoded("dt128_rgb24.nii");
        assert_eq!((rgb.width(), rgb.height()), (2, 3));
        assert_eq!(rgb.format(), PixelFormat::Rgb8);
        assert_eq!(rgb.meta.interpretation, Some(Interpretation::Srgb));
        assert_eq!(rgb.data(), &(128u8..=145).collect::<Vec<_>>()[..]);

        let rgba = decoded("dt2304_rgba32.nii");
        assert_eq!((rgba.width(), rgba.height()), (2, 3));
        assert_eq!(rgba.format(), PixelFormat::Rgba8);
        assert_eq!(rgba.data(), &(128u8..=151).collect::<Vec<_>>()[..]);
    }

    #[test]
    fn non_finite_float_samples_are_rewritten_to_zero() {
        let raster = decoded("float_float32.nii");
        assert_eq!((raster.width(), raster.height()), (4, 2));
        assert_eq!(
            raster.format(),
            PixelFormat::with_channels(1, 4).expect("one float band")
        );
        assert_eq!(
            hex(raster.data()),
            "000000000000803f000080bf0000003fc2160100000000000000000000000000",
            "the loaded buffer is the oracle's data_hex_after_load, not its payload_hex"
        );

        let samples = f32_samples(&raster);
        assert_eq!(samples[..4], [0.0, 1.0, -1.0, 0.5]);
        assert!(
            samples[4] > 0.0 && samples[4] < 1e-39,
            "the denormal 1e-40 survives, so this is a finiteness test and not a \
             plausibility one; got {}",
            samples[4]
        );
        assert_eq!(
            samples[5..],
            [0.0, 0.0, 0.0],
            "inf, -inf and NaN all arrive as plain zeros"
        );
    }

    #[test]
    fn the_two_byte_orders_load_to_identical_memory() {
        let le = decoded("float_float32.nii");
        let be = decoded("float_float32_be.nii");
        assert_eq!((le.width(), le.height()), (be.width(), be.height()));
        assert_eq!(le.format(), be.format());
        assert_eq!(hex(le.data()), hex(be.data()));
        assert_eq!(
            hex(be.data()),
            "000000000000803f000080bf0000003fc2160100000000000000000000000000"
        );
    }

    #[test]
    fn every_axis_above_the_second_folds_into_the_height() {
        let cases = [
            ("dim_rank1_6.nii", 6, 1),
            ("dim_rank2_2x3.nii", 2, 3),
            ("dim_rank3_2x3x2.nii", 2, 6),
            ("dim_rank4_2x3x2x2.nii", 2, 12),
            ("dim_rank5_2x2x2x2x2.nii", 2, 16),
            ("dim_rank7_all2.nii", 2, 64),
        ];
        for (name, width, height) in cases {
            let bytes = fixture(name);
            let raster = decoded(name);
            assert_eq!(
                (raster.width(), raster.height()),
                (width, height),
                "{name} folds to the wrong geometry"
            );
            assert_eq!(
                bytes.len(),
                DEFAULT_DATA_OFFSET_1 as usize + (width * height) as usize,
                "{name}'s own length disagrees with the fold, so the fold is wrong"
            );
        }
    }

    #[test]
    fn the_version_check_needs_348_bytes_and_not_one_fewer() {
        for name in [
            "bad_empty.nii",
            "bad_onebyte.nii",
            "bad_trunc100.nii",
            "bad_trunc347.nii",
        ] {
            assert!(
                matches!(
                    refused(name),
                    SourceError::Nifti(NiftiError::ShortHeader { needed: 348, .. })
                ),
                "{name} should be short of the 348-byte version floor"
            );
        }
        let mut n2 = fixture("ver_n2_single.nii");
        n2.truncate(347);
        assert!(matches!(
            decode_nifti(&n2, DecodeLimits::default()).unwrap_err(),
            SourceError::Nifti(NiftiError::ShortHeader { .. })
        ));

        assert!(
            !matches!(
                refused("bad_trunc348.nii"),
                SourceError::Nifti(NiftiError::ShortHeader { .. })
            ),
            "348 bytes is past the version floor, so the refusal must be a later one"
        );
    }

    #[test]
    fn the_sentinel_and_the_magic_have_to_agree_about_the_version() {
        for name in ["bad_sizeof0.nii", "bad_sizeof349.nii"] {
            assert!(
                matches!(
                    refused(name),
                    SourceError::Nifti(NiftiError::BadSizeofHdr { .. })
                ),
                "{name} declares a header length that is neither 348 nor 540"
            );
        }
        for (name, header_bytes) in [("bad_sizeof540.nii", 540), ("bad_magic_n2_in_n1.nii", 348)] {
            match refused(name) {
                SourceError::Nifti(NiftiError::VersionMismatch {
                    header_bytes: got, ..
                }) => {
                    assert_eq!(got, header_bytes, "{name} names the wrong header length");
                }
                other => panic!("{name} should be a version mismatch, got {other}"),
            }
        }
    }

    #[test]
    fn dim0_decides_the_byte_order_and_the_sentinel_is_only_a_fallback() {
        let cases = [
            ("bad_sizeof_swapped.nii", Endian::Little),
            ("endian_nifti1_int16_be.nii", Endian::Big),
            ("dimedge_dim0_zero.nii", Endian::Little),
            ("dimedge_dim0_eight.nii", Endian::Little),
        ];
        let mut swept: Vec<&str> = cases.iter().map(|(name, _)| *name).collect();
        swept.sort_unstable();
        assert_eq!(
            swept,
            BYTE_ORDER_FIXTURES.to_vec(),
            "the sweep and the capture check have to name the same four files"
        );
        for (name, want) in cases {
            let bytes = fixture(name);
            let (version, sentinel) = header_version(&bytes).expect("version");
            assert_eq!(version, Version::One, "{name} is a NIfTI-1 file");
            assert_eq!(
                field_endian(&bytes, version, sentinel),
                want,
                "{name} loads {want:?} in the oracle"
            );
        }

        let swapped = fixture("bad_sizeof_swapped.nii");
        assert_eq!(
            header_version(&swapped).expect("version").1,
            Endian::Big,
            "bad_sizeof_swapped's sentinel matches big-endian, which is the whole point"
        );
        assert!(
            matches!(
                refused("bad_sizeof_swapped.nii"),
                SourceError::Nifti(NiftiError::UnsupportedCarrier { datatype: 4, .. })
            ),
            "the whole header follows dim[0], not just the geometry"
        );
    }

    #[test]
    fn the_capture_states_the_byte_order_rule_this_module_implements() {
        const CAPTURE: &str = include_str!("../oracle-captures/foreign-nifti/oracle.json");
        let doc: serde_json::Value = serde_json::from_str(CAPTURE).expect("the capture must parse");
        let record = &doc["records"]["byte_order"]["which_byte_order_actually_wins"];
        assert!(
            !record.is_null(),
            "the capture does not record which byte order actually wins (issue #752)"
        );

        let mut named: Vec<&str> = record["the_four_fixtures_that_force_it"]
            .as_object()
            .expect("the record lists the fixtures it rests on")
            .keys()
            .map(String::as_str)
            .collect();
        named.sort_unstable();
        assert_eq!(
            named,
            BYTE_ORDER_FIXTURES.to_vec(),
            "the capture and dim0_decides_the_byte_order_and_the_sentinel_is_only_a_fallback \
             must rest on the same fixtures"
        );
        assert_eq!(
            record["rule"]
                .as_array()
                .expect("the record spells the rule out")
                .len(),
            4,
            "the rule is dim[0] both ways, then sizeof_hdr both ways"
        );
    }

    #[test]
    fn both_orders_cannot_match_at_once() {
        let rank = 1..=MAX_RANK as i16;
        let mut ambiguous = 0;
        for raw in i16::MIN..=i16::MAX {
            let bytes = raw.to_le_bytes();
            if rank.contains(&i16::from_le_bytes(bytes))
                && rank.contains(&i16::from_be_bytes(bytes))
            {
                ambiguous += 1;
            }
        }
        assert_eq!(
            ambiguous, 0,
            "a dim[0] that is a valid rank both ways round"
        );
        let found = (i16::MIN..=i16::MAX)
            .filter(|raw| rank.contains(&i16::from_le_bytes(raw.to_le_bytes())))
            .count();
        assert_eq!(found, MAX_RANK, "the sweep does reach the ranks 1..=7");

        let sentinel = HEADER_1_BYTES as i32;
        assert_ne!(
            i32::from_be_bytes(sentinel.to_le_bytes()),
            sentinel,
            "348 is not a palindrome, so the sentinel fallback is unambiguous too"
        );
    }

    #[test]
    fn a_magic_that_is_not_niftis_is_the_analyze_dialect() {
        for name in [
            "bad_magic.nii",
            "bad_magic_nonul.nii",
            "magic_zero_analyze.nii",
        ] {
            assert!(
                matches!(
                    refused(name),
                    SourceError::Nifti(NiftiError::AnalyzeDialect { .. })
                ),
                "{name} carries no NIfTI magic, so it is the Analyze dialect"
            );
        }
        let mut fixed = fixture("bad_magic.nii");
        fixed[MAGIC_1_AT..MAGIC_1_AT + 4].copy_from_slice(MAGIC_1_SINGLE);
        assert!(!matches!(
            decode_nifti(&fixed, DecodeLimits::default()).unwrap_err(),
            SourceError::Nifti(NiftiError::AnalyzeDialect { .. })
        ));
    }

    #[test]
    fn the_nifti2_magic_tail_is_never_checked() {
        for name in ["n2_magic_tail_mangled.nii", "n2_magic_tail_partial.nii"] {
            let bytes = fixture(name);
            assert_ne!(
                &bytes[MAGIC_2_AT..MAGIC_2_AT + 8],
                &MAGIC_2_SINGLE[..],
                "{name} must actually have a damaged magic, or it proves nothing"
            );
            assert_eq!(
                header_version(&bytes).expect("version").0,
                Version::Two,
                "{name} is still a NIfTI-2 file"
            );
        }
        let mut head_mangled = fixture("n2_magic_tail_mangled.nii");
        head_mangled[MAGIC_2_AT + 2] = b'9';
        assert!(
            header_version(&head_mangled).is_err(),
            "the first four bytes are read, so damaging them does change the answer"
        );
    }

    #[test]
    fn a_two_file_header_says_where_its_voxels_are() {
        for name in ["pair_n1.hdr", "pair_n2.hdr", "nii_with_ni1_magic.nii"] {
            assert!(
                matches!(
                    refused(name),
                    SourceError::Nifti(NiftiError::PairedHeader { .. })
                ),
                "{name} is the header half of a pair"
            );
        }
        assert!(!matches!(
            refused("ver_n2_single.nii"),
            SourceError::Nifti(NiftiError::PairedHeader { .. })
        ));
    }

    #[test]
    fn the_rank_and_extent_repairs_are_not_uniform() {
        let rank0 = decoded("dimedge_dim0_zero.nii");
        assert_eq!(
            (rank0.width(), rank0.height()),
            (1, 1),
            "rank 0 discards every extent and gives one voxel"
        );

        for name in ["dimedge_dim0_eight.nii", "dimedge_dim0_negative.nii"] {
            assert!(
                matches!(
                    refused(name),
                    SourceError::Nifti(NiftiError::BadRank { .. })
                ),
                "{name} declares a rank outside 0..=7"
            );
        }
        for name in ["dimedge_dim1_zero.nii", "dimedge_dim1_negative.nii"] {
            assert!(
                matches!(
                    refused(name),
                    SourceError::Nifti(NiftiError::BadExtent { .. })
                ),
                "{name} declares a non-positive first axis, which is the one that is refused"
            );
        }

        let clamped = decoded("dimedge_dim2_zero_mid_array.nii");
        assert_eq!(
            (clamped.width(), clamped.height()),
            (2, 2),
            "a zero extent above the first axis is clamped to 1, not refused"
        );
        assert_eq!(
            clamped.data().len(),
            4,
            "the oracle's nvox for this file is 4, down from the 12 dim[3] would give"
        );
    }

    #[test]
    fn a_teravoxel_volume_is_refused_before_anything_is_allocated() {
        match refused("dimedge_dim_all_32767.nii") {
            SourceError::CoordLimitExceeded {
                width,
                height,
                max_coord,
            } => {
                assert_eq!((width, height), (32_767, 32_767 * 32_767));
                assert_eq!(max_coord, crate::imageio::DEFAULT_MAX_COORD);
            }
            other => panic!("the coordinate ceiling is the first one this trips: {other:?}"),
        }
        assert!(matches!(
            decode_nifti(
                &fixture("dimedge_dim_all_32767.nii"),
                DecodeLimits::default().with_max_coord(u32::MAX)
            ),
            Err(SourceError::DimensionLimitExceeded { .. })
        ));
        assert!(matches!(
            decode_nifti(
                &fixture("dimedge_dim_all_32767.nii"),
                DecodeLimits::default()
                    .with_max_coord(u32::MAX)
                    .with_max_pixels(u64::MAX)
            ),
            Err(SourceError::AllocLimitExceeded { .. })
        ));

        let lifted = DecodeLimits::default()
            .with_max_coord(u32::MAX)
            .with_max_pixels(u64::MAX)
            .with_max_alloc_bytes(u64::MAX);
        match decode_nifti(&fixture("dimedge_dim_all_32767.nii"), lifted) {
            Err(SourceError::Nifti(NiftiError::TruncatedData { needed, found, .. })) => {
                assert_eq!(
                    needed, 35_181_150_961_663,
                    "the price is the oracle's own `data bytes needed`"
                );
                assert_eq!(found, 12, "and the file really does hold 12 payload bytes");
            }
            other => panic!("with the ceilings lifted this should reach the payload: {other:?}"),
        }
    }

    #[test]
    fn the_allocation_budget_is_spent_on_the_declared_geometry() {
        let bytes = fixture("dt2_uint8.nii");
        let exact = decode_nifti(&bytes, DecodeLimits::default().with_max_alloc_bytes(6))
            .expect("six bytes is exactly the price");
        assert_eq!(exact.data().len(), 6);

        match decode_nifti(&bytes, DecodeLimits::default().with_max_alloc_bytes(5)) {
            Err(SourceError::AllocLimitExceeded {
                what,
                needed_bytes,
                max_alloc_bytes,
                geometry,
            }) => {
                assert_eq!(what, "NIfTI voxel buffer");
                assert_eq!((needed_bytes, max_alloc_bytes), (6, 5));
                let geometry = geometry.expect("the refusal reports the declared geometry");
                assert_eq!((geometry.width, geometry.height, geometry.bands), (2, 3, 1));
            }
            other => panic!("one byte under the price must be refused: {other:?}"),
        }
    }

    #[test]
    fn vox_offset_is_truncated_down_and_floored_at_the_header() {
        let cases = [
            ("bad_voxoff_neg.nii", 348),
            ("bad_voxoff_small.nii", 348),
            ("bad_voxoff_frac.nii", 352),
            ("dt2_uint8.nii", 352),
            ("bad_voxoff_eof.nii", 1_000_000),
        ];
        for (name, want) in cases {
            let bytes = fixture(name);
            let (version, sentinel) = header_version(&bytes).expect("version");
            let endian = field_endian(&bytes, version, sentinel);
            let header = Header::parse(&bytes, version, endian).expect("header");
            assert_eq!(
                header.data_offset(),
                want,
                "{name} should start its voxels at {want}"
            );
        }
    }

    #[test]
    fn bitpix_is_decoration() {
        let plain = decoded("dt2_uint8.nii");
        let mut poked = fixture("dt2_uint8.nii");
        poke_i16(&mut poked, 72, 64);
        let loaded = decode_nifti(&poked, DecodeLimits::default())
            .expect("bitpix is not consulted for the geometry");
        assert_eq!(loaded.format(), plain.format());
        assert_eq!(loaded.data(), plain.data());
        assert_eq!(
            loaded.fields.get("nifti-bitpix"),
            Some(&crate::imageio::MetadataValue::Int(64)),
            "it is still carried, just never acted on"
        );
    }

    #[test]
    fn scl_slope_and_inter_are_carried_but_never_applied() {
        let mut poked = fixture("dt2_uint8.nii");
        poke_f32(&mut poked, 112, 2.0);
        poke_f32(&mut poked, 116, -3.0);
        let raster = decode_nifti(&poked, DecodeLimits::default()).expect("scaling is not applied");
        assert_eq!(raster.data(), &[128, 129, 130, 131, 132, 133]);
        assert_eq!(
            raster.fields.get("nifti-scl_slope"),
            Some(&crate::imageio::MetadataValue::Double(2.0))
        );
        assert_eq!(
            raster.fields.get("nifti-scl_inter"),
            Some(&crate::imageio::MetadataValue::Double(-3.0))
        );
    }

    #[test]
    fn every_datatype_without_a_carrier_is_refused_by_name() {
        let carried = [
            ("dt256_int8.nii", 256i16, "INT8"),
            ("dt4_int16.nii", 4, "INT16"),
            ("dt8_int32.nii", 8, "INT32"),
            ("dt768_uint32.nii", 768, "UINT32"),
            ("dt64_float64.nii", 64, "FLOAT64"),
            ("dt1024_int64.nii", 1024, "INT64"),
            ("dt1280_uint64.nii", 1280, "UINT64"),
            ("dt1536_float128.nii", 1536, "FLOAT128"),
            ("dt32_complex64.nii", 32, "COMPLEX64"),
            ("dt1792_complex128.nii", 1792, "COMPLEX128"),
            ("dt2048_complex256.nii", 2048, "COMPLEX256"),
        ];
        for (fixture_name, code, name) in carried {
            match refused(fixture_name) {
                SourceError::Nifti(NiftiError::UnsupportedCarrier {
                    datatype,
                    name: got,
                    ..
                }) => {
                    assert_eq!((datatype, got), (code, name), "{fixture_name}");
                }
                other => panic!("{fixture_name} should be refused by name, got {other}"),
            }
        }

        match refused("bad_dt1.nii") {
            SourceError::Nifti(NiftiError::EmptyDatatype { datatype, name }) => {
                assert_eq!((datatype, name), (1, "DT_BINARY"));
            }
            other => panic!("DT_BINARY carries no data: {other}"),
        }
        for (fixture_name, code) in [("bad_dt3.nii", 3i16), ("bad_dt9999.nii", 9999)] {
            match refused(fixture_name) {
                SourceError::Nifti(NiftiError::UnknownDatatype { datatype }) => {
                    assert_eq!(datatype, code);
                }
                other => panic!("{fixture_name} is not a datatype at all: {other}"),
            }
        }

        for name in [
            "dt2_uint8.nii",
            "dt512_uint16.nii",
            "dt16_float32.nii",
            "dt128_rgb24.nii",
            "dt2304_rgba32.nii",
        ] {
            decoded(name);
        }
    }

    #[test]
    fn a_short_voxel_array_is_refused_rather_than_zero_filled() {
        let full = fixture("dt2_uint8.nii");
        for missing in 1..=6usize {
            let short = &full[..full.len() - missing];
            match decode_nifti(short, DecodeLimits::default()) {
                Err(SourceError::Nifti(NiftiError::TruncatedData {
                    offset,
                    found,
                    needed,
                })) => {
                    assert_eq!((offset, needed), (352, 6));
                    assert_eq!(found, (6 - missing) as u64);
                }
                other => panic!("{missing} bytes short should be refused: {other:?}"),
            }
        }
        assert_eq!(decoded("dt2_uint8.nii").data().len(), 6);

        let mut past = fixture("dt2_uint8.nii");
        poke_f32(&mut past, 108, 1_000_000.0);
        assert!(matches!(
            decode_nifti(&past, DecodeLimits::default()).unwrap_err(),
            SourceError::Nifti(NiftiError::TruncatedData {
                offset: 1_000_000,
                found: 0,
                ..
            })
        ));
    }

    #[test]
    fn the_metadata_carries_the_axes_the_flattening_collapsed() {
        let raster = decoded("dim_rank4_2x3x2x2.nii");
        assert_eq!((raster.width(), raster.height()), (2, 12));
        let dim: Vec<i64> = (0..5)
            .map(|i| match raster.fields.get(&format!("nifti-dim[{i}]")) {
                Some(crate::imageio::MetadataValue::Int(v)) => *v,
                other => panic!("nifti-dim[{i}] should be an int, got {other:?}"),
            })
            .collect();
        assert_eq!(
            dim,
            vec![4, 2, 3, 2, 2],
            "the raster is 2x12 but the header said 2x3x2x2"
        );
        assert_eq!(
            raster.fields.get("nifti-version"),
            Some(&crate::imageio::MetadataValue::Int(1))
        );
        assert_eq!(
            raster.fields.get("nifti-byte-order"),
            Some(&crate::imageio::MetadataValue::Str("LSB_FIRST".into()))
        );
    }

    #[test]
    fn a_big_endian_nifti2_header_is_read_in_its_own_byte_order() {
        for (name, endian) in [
            ("endian_nifti2_int16_be.nii", Endian::Big),
            ("endian_nifti2_int16_le.nii", Endian::Little),
        ] {
            let bytes = fixture(name);
            let (version, sentinel) = header_version(&bytes).expect("version");
            assert_eq!(version, Version::Two);
            assert_eq!(field_endian(&bytes, version, sentinel), endian);
            match refused(name) {
                SourceError::Nifti(NiftiError::UnsupportedCarrier { datatype, name, .. }) => {
                    assert_eq!((datatype, name), (4, "INT16"));
                }
                other => panic!("{name} is INT16 in both byte orders: {other}"),
            }
        }
    }
}
