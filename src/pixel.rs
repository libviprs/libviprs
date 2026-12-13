use core::num::NonZeroU16;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum PixelFormat {
    Gray8,
    Gray16,
    Rgb8,
    Rgba8,
    Rgb16,
    Rgba16,
    RgbaF32,
    Multi8(NonZeroU16),
    Multi16(NonZeroU16),
    FloatF32(NonZeroU16),
    Uint32(NonZeroU16),
    Int8(NonZeroU16),
    Int16(NonZeroU16),
    Int32(NonZeroU16),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SampleKind {
    U8,
    U16,
    F32,
    I8,
    I16,
    U32,
    I32,
}

impl SampleKind {
    #[inline]
    pub fn bytes(self) -> usize {
        match self {
            Self::U8 | Self::I8 => 1,
            Self::U16 | Self::I16 => 2,
            Self::F32 | Self::U32 | Self::I32 => 4,
        }
    }

    pub fn is_float(self) -> bool {
        match self {
            Self::U8 | Self::U16 | Self::I8 | Self::I16 | Self::U32 | Self::I32 => false,
            Self::F32 => true,
        }
    }

    pub fn is_signed(self) -> bool {
        match self {
            Self::U8 | Self::U16 | Self::U32 => false,
            Self::I8 | Self::I16 | Self::I32 | Self::F32 => true,
        }
    }

    pub fn range(self) -> Option<(i64, i64)> {
        let range = match self {
            Self::U8 => (0, 0xFF),
            Self::I8 => (i64::from(i8::MIN), i64::from(i8::MAX)),
            Self::U16 => (0, 0xFFFF),
            Self::I16 => (i64::from(i16::MIN), i64::from(i16::MAX)),
            Self::U32 => (0, 0xFFFF_FFFF),
            Self::I32 => (i64::from(i32::MIN), i64::from(i32::MAX)),
            Self::F32 => return None,
        };
        Some(range)
    }

    pub fn max_value(self) -> Option<u32> {
        self.range()
            .map(|(_, hi)| u32::try_from(hi).expect("every sample kind's ceiling fits a u32"))
    }

    pub fn promote(self, other: Self) -> Self {
        use SampleKind::{F32, I8, I16, I32, U8, U16, U32};
        #[rustfmt::skip]
        let promoted = match (self, other) {
            (F32, _) | (_, F32) => F32,
            (U8, U8) => U8,
            (I8, I8) => I8,
            (U8, U16) | (U16, U8) | (U16, U16) => U16,
            (U8, I8) | (U8, I16) | (I8, U8) | (I8, I16)
            | (I16, U8) | (I16, I8) | (I16, I16) => I16,
            (U8, U32) | (U16, U32) | (U32, U8) | (U32, U16) | (U32, U32) => U32,
            (U8, I32) | (I8, U16) | (I8, U32) | (I8, I32)
            | (U16, I8) | (U16, I16) | (U16, I32)
            | (I16, U16) | (I16, U32) | (I16, I32)
            | (U32, I8) | (U32, I16) | (U32, I32)
            | (I32, U8) | (I32, I8) | (I32, U16) | (I32, I16)
            | (I32, U32) | (I32, I32) => I32,
        };
        promoted
    }

    pub fn hist_bins(self) -> Option<usize> {
        match self {
            Self::U8 | Self::I8 => Some(256),
            Self::U16 | Self::I16 => Some(65536),
            Self::U32 | Self::I32 | Self::F32 => None,
        }
    }
}

impl PixelFormat {
    pub fn bytes_per_pixel(self) -> usize {
        self.channels() * self.bytes_per_channel()
    }

    pub fn channels(self) -> usize {
        match self {
            Self::Gray8 | Self::Gray16 => 1,
            Self::Rgb8 | Self::Rgb16 => 3,
            Self::Rgba8 | Self::Rgba16 | Self::RgbaF32 => 4,
            Self::Multi8(n)
            | Self::Multi16(n)
            | Self::FloatF32(n)
            | Self::Uint32(n)
            | Self::Int8(n)
            | Self::Int16(n)
            | Self::Int32(n) => n.get() as usize,
        }
    }

    pub fn with_channels(channels: usize, bytes_per_channel: usize) -> Option<Self> {
        let fmt = match (channels, bytes_per_channel) {
            (1, 1) => Self::Gray8,
            (1, 2) => Self::Gray16,
            (3, 1) => Self::Rgb8,
            (3, 2) => Self::Rgb16,
            (4, 1) => Self::Rgba8,
            (4, 2) => Self::Rgba16,
            (4, 4) => Self::RgbaF32,
            (n, 1) => Self::Multi8(NonZeroU16::new(u16::try_from(n).ok()?)?),
            (n, 2) => Self::Multi16(NonZeroU16::new(u16::try_from(n).ok()?)?),
            (n, 4) => Self::FloatF32(NonZeroU16::new(u16::try_from(n).ok()?)?),
            _ => return None,
        };
        Some(fmt)
    }

    pub fn canonical(self) -> Self {
        match self {
            Self::Gray8
            | Self::Gray16
            | Self::Rgb8
            | Self::Rgba8
            | Self::Rgb16
            | Self::Rgba16
            | Self::RgbaF32 => self,
            Self::Multi8(n) => match n.get() {
                1 => Self::Gray8,
                3 => Self::Rgb8,
                4 => Self::Rgba8,
                _ => self,
            },
            Self::Multi16(n) => match n.get() {
                1 => Self::Gray16,
                3 => Self::Rgb16,
                4 => Self::Rgba16,
                _ => self,
            },
            Self::FloatF32(n) => match n.get() {
                4 => Self::RgbaF32,
                _ => self,
            },
            Self::Uint32(_) | Self::Int8(_) | Self::Int16(_) | Self::Int32(_) => self,
        }
    }

    pub fn is_canonical(self) -> bool {
        self.canonical() == self
    }

    pub fn has_alpha(self) -> bool {
        match self.canonical() {
            Self::Rgba8 | Self::Rgba16 | Self::RgbaF32 => true,
            Self::Uint32(n) | Self::Int8(n) | Self::Int16(n) | Self::Int32(n) => n.get() == 4,
            Self::Gray8
            | Self::Gray16
            | Self::Rgb8
            | Self::Rgb16
            | Self::Multi8(_)
            | Self::Multi16(_)
            | Self::FloatF32(_) => false,
        }
    }

    pub fn is_float(self) -> bool {
        matches!(self, Self::RgbaF32 | Self::FloatF32(_))
    }

    pub fn bytes_per_channel(self) -> usize {
        match self {
            Self::Gray8 | Self::Rgb8 | Self::Rgba8 | Self::Multi8(_) => 1,
            Self::Gray16 | Self::Rgb16 | Self::Rgba16 | Self::Multi16(_) => 2,
            Self::Int8(_) => 1,
            Self::Int16(_) => 2,
            Self::RgbaF32 | Self::FloatF32(_) | Self::Uint32(_) | Self::Int32(_) => 4,
        }
    }

    pub fn kind(self) -> SampleKind {
        match self {
            Self::Gray8 | Self::Rgb8 | Self::Rgba8 | Self::Multi8(_) => SampleKind::U8,
            Self::Gray16 | Self::Rgb16 | Self::Rgba16 | Self::Multi16(_) => SampleKind::U16,
            Self::RgbaF32 | Self::FloatF32(_) => SampleKind::F32,
            Self::Uint32(_) => SampleKind::U32,
            Self::Int8(_) => SampleKind::I8,
            Self::Int16(_) => SampleKind::I16,
            Self::Int32(_) => SampleKind::I32,
        }
    }

    pub fn with_kind(channels: usize, kind: SampleKind) -> Option<Self> {
        match kind {
            SampleKind::U8 | SampleKind::U16 | SampleKind::F32 => {
                Self::with_channels(channels, kind.bytes())
            }
            SampleKind::U32 | SampleKind::I8 | SampleKind::I16 | SampleKind::I32 => {
                let n = NonZeroU16::new(u16::try_from(channels).ok()?)?;
                Some(match kind {
                    SampleKind::U32 => Self::Uint32(n),
                    SampleKind::I8 => Self::Int8(n),
                    SampleKind::I16 => Self::Int16(n),
                    SampleKind::I32 => Self::Int32(n),
                    SampleKind::U8 | SampleKind::U16 | SampleKind::F32 => unreachable!(
                        "the outer arm matches only the four kinds with tuple carriers"
                    ),
                })
            }
        }
    }

    pub fn with_alpha(self) -> Self {
        match self.canonical() {
            Self::Gray8 => Self::Rgba8,
            Self::Gray16 => Self::Rgba16,
            Self::Rgb8 => Self::Rgba8,
            Self::Rgb16 => Self::Rgba16,
            Self::FloatF32(n) if matches!(n.get(), 1 | 3) => Self::RgbaF32,
            Self::Uint32(n) if matches!(n.get(), 1 | 3) => {
                Self::Uint32(NonZeroU16::new(4).expect("4 is non-zero"))
            }
            Self::Int8(n) if matches!(n.get(), 1 | 3) => {
                Self::Int8(NonZeroU16::new(4).expect("4 is non-zero"))
            }
            Self::Int16(n) if matches!(n.get(), 1 | 3) => {
                Self::Int16(NonZeroU16::new(4).expect("4 is non-zero"))
            }
            Self::Int32(n) if matches!(n.get(), 1 | 3) => {
                Self::Int32(NonZeroU16::new(4).expect("4 is non-zero"))
            }
            other => other,
        }
    }

    pub fn without_alpha(self) -> Self {
        match self.canonical() {
            Self::Rgba8 => Self::Rgb8,
            Self::Rgba16 => Self::Rgb16,
            Self::RgbaF32 => Self::FloatF32(NonZeroU16::new(3).expect("3 is non-zero")),
            Self::Uint32(n) if n.get() == 4 => {
                Self::Uint32(NonZeroU16::new(3).expect("3 is non-zero"))
            }
            Self::Int8(n) if n.get() == 4 => Self::Int8(NonZeroU16::new(3).expect("3 is non-zero")),
            Self::Int16(n) if n.get() == 4 => {
                Self::Int16(NonZeroU16::new(3).expect("3 is non-zero"))
            }
            Self::Int32(n) if n.get() == 4 => {
                Self::Int32(NonZeroU16::new(3).expect("3 is non-zero"))
            }
            other => other,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum ColorTypeRefusal {
    Multiband(usize),
    Float,
    Uint32,
    Signed,
}

#[inline]
pub(crate) fn image_color_type(fmt: PixelFormat) -> Result<image::ColorType, ColorTypeRefusal> {
    Ok(match fmt {
        PixelFormat::Gray8 => image::ColorType::L8,
        PixelFormat::Gray16 => image::ColorType::L16,
        PixelFormat::Rgb8 => image::ColorType::Rgb8,
        PixelFormat::Rgba8 => image::ColorType::Rgba8,
        PixelFormat::Rgb16 => image::ColorType::Rgb16,
        PixelFormat::Rgba16 => image::ColorType::Rgba16,
        PixelFormat::Multi8(_) | PixelFormat::Multi16(_) => {
            return Err(ColorTypeRefusal::Multiband(fmt.channels()));
        }
        PixelFormat::RgbaF32 | PixelFormat::FloatF32(_) => {
            return Err(ColorTypeRefusal::Float);
        }
        PixelFormat::Uint32(_) => return Err(ColorTypeRefusal::Uint32),
        PixelFormat::Int8(_) | PixelFormat::Int16(_) | PixelFormat::Int32(_) => {
            return Err(ColorTypeRefusal::Signed);
        }
    })
}

#[inline]
pub(crate) fn read_sample_f64(data: &[u8], kind: SampleKind, off: usize) -> f64 {
    match kind {
        SampleKind::U8 => f64::from(data[off]),
        SampleKind::I8 => f64::from(data[off] as i8),
        SampleKind::U16 => f64::from(u16::from_ne_bytes([data[off], data[off + 1]])),
        SampleKind::I16 => f64::from(i16::from_ne_bytes([data[off], data[off + 1]])),
        SampleKind::U32 => f64::from(u32::from_ne_bytes([
            data[off],
            data[off + 1],
            data[off + 2],
            data[off + 3],
        ])),
        SampleKind::I32 => f64::from(i32::from_ne_bytes([
            data[off],
            data[off + 1],
            data[off + 2],
            data[off + 3],
        ])),
        SampleKind::F32 => f64::from(f32::from_ne_bytes([
            data[off],
            data[off + 1],
            data[off + 2],
            data[off + 3],
        ])),
    }
}

#[inline]
pub(crate) fn write_sample_f64(data: &mut [u8], kind: SampleKind, off: usize, v: f64) {
    let clipped = |lo: i64, hi: i64| -> f64 { v.clamp(lo as f64, hi as f64).trunc() };
    match kind {
        SampleKind::U8 => data[off] = clipped(0, 0xFF) as u8,
        SampleKind::I8 => data[off] = clipped(i64::from(i8::MIN), i64::from(i8::MAX)) as i8 as u8,
        SampleKind::U16 => {
            let b = (clipped(0, 0xFFFF) as u16).to_ne_bytes();
            data[off..off + 2].copy_from_slice(&b);
        }
        SampleKind::I16 => {
            let b = (clipped(i64::from(i16::MIN), i64::from(i16::MAX)) as i16).to_ne_bytes();
            data[off..off + 2].copy_from_slice(&b);
        }
        SampleKind::U32 => {
            let b = (clipped(0, 0xFFFF_FFFF) as u32).to_ne_bytes();
            data[off..off + 4].copy_from_slice(&b);
        }
        SampleKind::I32 => {
            let b = (clipped(i64::from(i32::MIN), i64::from(i32::MAX)) as i32).to_ne_bytes();
            data[off..off + 4].copy_from_slice(&b);
        }
        SampleKind::F32 => write_f32_sample(data, off, v),
    }
}

#[inline]
pub(crate) fn write_f32_sample(data: &mut [u8], off: usize, v: f64) {
    data[off..off + 4].copy_from_slice(&(v as f32).to_ne_bytes());
}

#[cfg(test)]
pub(crate) const ALL_KINDS: [SampleKind; 7] = [
    SampleKind::U8,
    SampleKind::I8,
    SampleKind::U16,
    SampleKind::I16,
    SampleKind::U32,
    SampleKind::I32,
    SampleKind::F32,
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_kind_spine_is_declared_here() {
        const SRC: &str = include_str!("pixel.rs");
        assert!(
            SRC.contains(concat!("pub enum Pixel", "Format")),
            "positive control failed: the scan cannot see this module's source"
        );
        assert!(
            SRC.contains(concat!("pub enum Sample", "Kind")),
            "the SampleKind spine must be declared in src/pixel.rs, not \
             hand-rolled per module"
        );
    }

    #[test]
    fn kind_agrees_with_width_and_floatness() {
        let n = |v: u16| NonZeroU16::new(v).unwrap();
        let named = [
            PixelFormat::Gray8,
            PixelFormat::Gray16,
            PixelFormat::Rgb8,
            PixelFormat::Rgba8,
            PixelFormat::Rgb16,
            PixelFormat::Rgba16,
            PixelFormat::RgbaF32,
            PixelFormat::Multi8(n(7)),
            PixelFormat::Multi16(n(7)),
            PixelFormat::FloatF32(n(7)),
        ];
        let generated: Vec<PixelFormat> = ALL_KINDS
            .iter()
            .map(|&k| PixelFormat::with_kind(7, k).expect("every kind has a carrier"))
            .collect();
        for fmt in named.into_iter().chain(generated) {
            assert_eq!(
                fmt.kind().bytes(),
                fmt.bytes_per_channel(),
                "kind width disagrees for {fmt:?}"
            );
            assert_eq!(
                fmt.kind().is_float(),
                fmt.is_float(),
                "kind floatness disagrees for {fmt:?}"
            );
            assert_eq!(
                fmt.bytes_per_pixel(),
                fmt.channels() * fmt.bytes_per_channel(),
                "bytes_per_pixel disagrees for {fmt:?}"
            );
        }
        assert_eq!(SampleKind::I8.bytes(), 1);
        assert_eq!(SampleKind::I16.bytes(), 2);
        assert_eq!(SampleKind::I32.bytes(), 4);
        assert_eq!(PixelFormat::Int8(n(7)).bytes_per_channel(), 1);
        assert_eq!(PixelFormat::Int16(n(7)).bytes_per_channel(), 2);
        assert_eq!(PixelFormat::Int32(n(7)).bytes_per_channel(), 4);
    }

    #[test]
    fn kind_per_carrier() {
        let n = |v: u16| NonZeroU16::new(v).unwrap();
        assert_eq!(PixelFormat::Gray8.kind(), SampleKind::U8);
        assert_eq!(PixelFormat::Rgba8.kind(), SampleKind::U8);
        assert_eq!(PixelFormat::Multi8(n(5)).kind(), SampleKind::U8);
        assert_eq!(PixelFormat::Gray16.kind(), SampleKind::U16);
        assert_eq!(PixelFormat::Rgb16.kind(), SampleKind::U16);
        assert_eq!(PixelFormat::Multi16(n(5)).kind(), SampleKind::U16);
        assert_eq!(PixelFormat::RgbaF32.kind(), SampleKind::F32);
        assert_eq!(PixelFormat::FloatF32(n(5)).kind(), SampleKind::F32);
        assert_eq!(PixelFormat::Uint32(n(1)).kind(), SampleKind::U32);
        assert_eq!(PixelFormat::Uint32(n(4)).kind(), SampleKind::U32);
        assert_eq!(PixelFormat::Uint32(n(5)).kind(), SampleKind::U32);
        assert_eq!(PixelFormat::Int8(n(1)).kind(), SampleKind::I8);
        assert_eq!(PixelFormat::Int8(n(5)).kind(), SampleKind::I8);
        assert_eq!(PixelFormat::Int16(n(1)).kind(), SampleKind::I16);
        assert_eq!(PixelFormat::Int32(n(1)).kind(), SampleKind::I32);
        assert_ne!(
            PixelFormat::Int8(n(5)).kind(),
            PixelFormat::Multi8(n(5)).kind()
        );
        assert_ne!(
            PixelFormat::Int16(n(5)).kind(),
            PixelFormat::Multi16(n(5)).kind()
        );
        assert_ne!(
            PixelFormat::Int32(n(5)).kind(),
            PixelFormat::Uint32(n(5)).kind()
        );
        assert_ne!(
            PixelFormat::Int32(n(5)).kind(),
            PixelFormat::FloatF32(n(5)).kind()
        );
        assert_eq!(
            PixelFormat::Uint32(n(5)).bytes_per_channel(),
            PixelFormat::FloatF32(n(5)).bytes_per_channel()
        );
        assert_ne!(
            PixelFormat::Uint32(n(5)).kind(),
            PixelFormat::FloatF32(n(5)).kind()
        );
    }

    #[test]
    fn sample_kind_constants() {
        assert_eq!(SampleKind::U8.bytes(), 1);
        assert_eq!(SampleKind::I8.bytes(), 1);
        assert_eq!(SampleKind::U16.bytes(), 2);
        assert_eq!(SampleKind::I16.bytes(), 2);
        assert_eq!(SampleKind::U32.bytes(), 4);
        assert_eq!(SampleKind::I32.bytes(), 4);
        assert_eq!(SampleKind::F32.bytes(), 4);

        assert_eq!(SampleKind::U8.max_value(), Some(255));
        assert_eq!(SampleKind::I8.max_value(), Some(127));
        assert_eq!(SampleKind::U16.max_value(), Some(65535));
        assert_eq!(SampleKind::I16.max_value(), Some(32767));
        assert_eq!(SampleKind::U32.max_value(), Some(4_294_967_295));
        assert_eq!(SampleKind::I32.max_value(), Some(2_147_483_647));
        assert_eq!(SampleKind::F32.max_value(), None);

        assert_eq!(SampleKind::U8.hist_bins(), Some(256));
        assert_eq!(SampleKind::I8.hist_bins(), Some(256));
        assert_eq!(SampleKind::U16.hist_bins(), Some(65536));
        assert_eq!(SampleKind::I16.hist_bins(), Some(65536));
        assert_eq!(SampleKind::U32.hist_bins(), None);
        assert_eq!(SampleKind::I32.hist_bins(), None);
        assert_eq!(SampleKind::F32.hist_bins(), None);

        for kind in ALL_KINDS {
            assert_eq!(
                kind.is_float(),
                kind == SampleKind::F32,
                "{kind:?} disagrees about being a float kind"
            );
        }
    }

    use crate::pixel::ALL_KINDS;

    #[test]
    fn signed_kinds_report_their_range() {
        assert!(!SampleKind::U8.is_signed());
        assert!(!SampleKind::U16.is_signed());
        assert!(!SampleKind::U32.is_signed());
        assert!(SampleKind::I8.is_signed());
        assert!(SampleKind::I16.is_signed());
        assert!(SampleKind::I32.is_signed());
        assert!(SampleKind::F32.is_signed());

        assert_eq!(SampleKind::U8.range(), Some((0, 255)));
        assert_eq!(SampleKind::I8.range(), Some((-128, 127)));
        assert_eq!(SampleKind::U16.range(), Some((0, 65535)));
        assert_eq!(SampleKind::I16.range(), Some((-32768, 32767)));
        assert_eq!(SampleKind::U32.range(), Some((0, 4_294_967_295)));
        assert_eq!(
            SampleKind::I32.range(),
            Some((i64::from(i32::MIN), i64::from(i32::MAX)))
        );
        assert_eq!(SampleKind::F32.range(), None);

        for kind in ALL_KINDS {
            assert_eq!(
                kind.range().map(|(_, hi)| u32::try_from(hi).unwrap()),
                kind.max_value(),
                "{kind:?} range and max_value disagree"
            );
            assert_eq!(
                kind.is_signed(),
                kind.range().is_none_or(|(lo, _)| lo < 0),
                "{kind:?} signedness and range disagree"
            );
        }
    }

    #[test]
    fn promote_is_the_formatalike_order() {
        use SampleKind::{F32, I8, I16, I32, U8, U16, U32};
        #[rustfmt::skip]
        let table: [(SampleKind, SampleKind, SampleKind); 36] = [
            (U8, U8, U8),    (U8, I8, I16),  (U8, U16, U16),  (U8, I16, I16),  (U8, U32, U32),  (U8, I32, I32),
            (I8, U8, I16),   (I8, I8, I8),   (I8, U16, I32),  (I8, I16, I16),  (I8, U32, I32),  (I8, I32, I32),
            (U16, U8, U16),  (U16, I8, I32), (U16, U16, U16), (U16, I16, I32), (U16, U32, U32), (U16, I32, I32),
            (I16, U8, I16),  (I16, I8, I16), (I16, U16, I32), (I16, I16, I16), (I16, U32, I32), (I16, I32, I32),
            (U32, U8, U32),  (U32, I8, I32), (U32, U16, U32), (U32, I16, I32), (U32, U32, U32), (U32, I32, I32),
            (I32, U8, I32),  (I32, I8, I32), (I32, U16, I32), (I32, I16, I32), (I32, U32, I32), (I32, I32, I32),
        ];
        for (a, b, want) in table {
            assert_eq!(a.promote(b), want, "promote({a:?}, {b:?})");
        }

        for kind in ALL_KINDS {
            assert_eq!(kind.promote(F32), F32, "promote({kind:?}, F32)");
            assert_eq!(F32.promote(kind), F32, "promote(F32, {kind:?})");
        }

        for a in ALL_KINDS {
            for b in ALL_KINDS {
                assert_eq!(
                    a.promote(b),
                    b.promote(a),
                    "promote is not symmetric on ({a:?}, {b:?})"
                );
            }
        }

        assert_eq!(U8.promote(I8), I16, "one-byte pair promotes to two bytes");
        assert_eq!(I8.promote(U16), I32, "a two-byte input promotes to four");
        assert_eq!(U16.promote(I16), I32, "a two-byte pair promotes to four");
        assert_eq!(U32.promote(I8), I32, "the narrower input decides the sign");
    }

    #[test]
    fn with_kind_matches_with_channels() {
        for kind in [SampleKind::U8, SampleKind::U16, SampleKind::F32] {
            for channels in [1usize, 2, 3, 4, 7] {
                assert_eq!(
                    PixelFormat::with_kind(channels, kind),
                    PixelFormat::with_channels(channels, kind.bytes()),
                    "with_kind disagrees at {channels} channels of {kind:?}"
                );
            }
            assert_eq!(PixelFormat::with_kind(0, kind), None);
            assert_eq!(PixelFormat::with_kind(65_536, kind), None);
        }
        assert_eq!(
            PixelFormat::with_kind(3, SampleKind::U8),
            Some(PixelFormat::Rgb8)
        );
        assert_eq!(
            PixelFormat::with_kind(4, SampleKind::F32),
            Some(PixelFormat::RgbaF32)
        );
        let n = |v: u16| NonZeroU16::new(v).unwrap();
        for channels in [1usize, 2, 3, 4, 7] {
            assert_eq!(
                PixelFormat::with_kind(channels, SampleKind::U32),
                Some(PixelFormat::Uint32(n(u16::try_from(channels).unwrap()))),
                "with_kind lost the uint carrier at {channels} channels"
            );
            assert_eq!(
                PixelFormat::with_channels(channels, 4),
                PixelFormat::with_kind(channels, SampleKind::F32),
                "with_channels stopped answering float at four bytes"
            );
            assert_ne!(
                PixelFormat::with_kind(channels, SampleKind::U32),
                PixelFormat::with_channels(channels, 4),
                "the width-keyed constructor reached the uint carrier"
            );
        }
        assert_eq!(PixelFormat::with_kind(0, SampleKind::U32), None);
        assert_eq!(PixelFormat::with_kind(65_536, SampleKind::U32), None);
    }

    #[test]
    fn with_kind_answers_a_distinct_carrier_for_every_kind() {
        let n = |v: u16| NonZeroU16::new(v).unwrap();
        let mut seen = Vec::new();
        for kind in ALL_KINDS {
            let fmt = PixelFormat::with_kind(3, kind)
                .unwrap_or_else(|| panic!("{kind:?} has no carrier"));
            assert_eq!(fmt.kind(), kind, "{kind:?} round-trips through with_kind");
            assert!(!seen.contains(&fmt), "{fmt:?} is the carrier for two kinds");
            seen.push(fmt);
            assert_eq!(PixelFormat::with_kind(0, kind), None);
            assert_eq!(PixelFormat::with_kind(65_536, kind), None);
        }
        for kind in [
            SampleKind::I8,
            SampleKind::I16,
            SampleKind::I32,
            SampleKind::U32,
        ] {
            for channels in [1usize, 2, 3, 4, 7] {
                let by_kind =
                    PixelFormat::with_kind(channels, kind).expect("every kind has a carrier");
                let by_width = PixelFormat::with_channels(channels, kind.bytes())
                    .expect("the control: the width does name some format here");
                assert_ne!(
                    by_kind, by_width,
                    "the width-keyed constructor reached {kind:?}'s carrier"
                );
                assert_ne!(
                    by_width.kind(),
                    kind,
                    "asking by width for {kind:?} answered a {:?} format",
                    by_width.kind()
                );
            }
        }
        assert_eq!(
            PixelFormat::with_channels(3, SampleKind::I8.bytes()),
            Some(PixelFormat::Rgb8)
        );
        assert_eq!(
            PixelFormat::with_channels(3, SampleKind::I16.bytes()),
            Some(PixelFormat::Rgb16)
        );
        assert_eq!(
            PixelFormat::with_channels(3, SampleKind::I32.bytes()),
            Some(PixelFormat::FloatF32(n(3)))
        );
        assert_eq!(
            PixelFormat::with_channels(3, SampleKind::U32.bytes()),
            Some(PixelFormat::FloatF32(n(3)))
        );
        assert_eq!(
            PixelFormat::with_kind(3, SampleKind::U32),
            Some(PixelFormat::Uint32(n(3)))
        );
        assert_eq!(
            PixelFormat::with_kind(3, SampleKind::I32),
            Some(PixelFormat::Int32(n(3)))
        );
    }

    #[test]
    fn every_kind_is_carried_and_every_carrier_reports_one() {
        let n = |v: u16| NonZeroU16::new(v).unwrap();
        let carried = ALL_KINDS;
        let formats = [
            PixelFormat::Gray8,
            PixelFormat::Gray16,
            PixelFormat::Rgb8,
            PixelFormat::Rgba8,
            PixelFormat::Rgb16,
            PixelFormat::Rgba16,
            PixelFormat::RgbaF32,
            PixelFormat::Multi8(n(1)),
            PixelFormat::Multi8(n(7)),
            PixelFormat::Multi16(n(1)),
            PixelFormat::Multi16(n(7)),
            PixelFormat::FloatF32(n(4)),
            PixelFormat::FloatF32(n(7)),
            PixelFormat::Uint32(n(1)),
            PixelFormat::Uint32(n(4)),
            PixelFormat::Uint32(n(7)),
            PixelFormat::Int8(n(1)),
            PixelFormat::Int8(n(7)),
            PixelFormat::Int16(n(1)),
            PixelFormat::Int16(n(7)),
            PixelFormat::Int32(n(1)),
            PixelFormat::Int32(n(4)),
            PixelFormat::Int32(n(7)),
        ];
        for fmt in formats {
            assert!(
                carried.contains(&fmt.kind()),
                "{fmt:?} reports a kind outside SampleKind, which cannot happen"
            );
        }
        for kind in ALL_KINDS {
            let fmt = PixelFormat::with_kind(1, kind)
                .unwrap_or_else(|| panic!("{kind:?} has no carrier"));
            assert_eq!(fmt.kind(), kind);
        }
    }

    #[test]
    fn bytes_per_pixel_matches_channels_times_depth() {
        for fmt in [
            PixelFormat::Gray8,
            PixelFormat::Gray16,
            PixelFormat::Rgb8,
            PixelFormat::Rgba8,
            PixelFormat::Rgb16,
            PixelFormat::Rgba16,
        ] {
            assert_eq!(
                fmt.bytes_per_pixel(),
                fmt.channels() * fmt.bytes_per_channel(),
                "Mismatch for {fmt:?}"
            );
        }
    }

    #[test]
    fn alpha_round_trip() {
        assert_eq!(PixelFormat::Rgb8.with_alpha(), PixelFormat::Rgba8);
        assert_eq!(PixelFormat::Rgba8.without_alpha(), PixelFormat::Rgb8);
        assert_eq!(PixelFormat::Rgb16.with_alpha(), PixelFormat::Rgba16);
        assert_eq!(PixelFormat::Rgba16.without_alpha(), PixelFormat::Rgb16);
    }

    #[test]
    fn with_alpha_is_idempotent() {
        assert_eq!(PixelFormat::Rgba8.with_alpha(), PixelFormat::Rgba8);
        assert_eq!(PixelFormat::Rgba16.with_alpha(), PixelFormat::Rgba16);
    }

    #[test]
    fn without_alpha_is_idempotent() {
        assert_eq!(PixelFormat::Rgb8.without_alpha(), PixelFormat::Rgb8);
        assert_eq!(PixelFormat::Gray8.without_alpha(), PixelFormat::Gray8);
    }

    #[test]
    fn has_alpha_correctness() {
        assert!(!PixelFormat::Gray8.has_alpha());
        assert!(!PixelFormat::Rgb8.has_alpha());
        assert!(PixelFormat::Rgba8.has_alpha());
        assert!(!PixelFormat::Gray16.has_alpha());
        assert!(!PixelFormat::Rgb16.has_alpha());
        assert!(PixelFormat::Rgba16.has_alpha());
    }

    #[test]
    fn with_channels_canonicalizes() {
        assert_eq!(PixelFormat::with_channels(1, 1), Some(PixelFormat::Gray8));
        assert_eq!(PixelFormat::with_channels(1, 2), Some(PixelFormat::Gray16));
        assert_eq!(PixelFormat::with_channels(3, 1), Some(PixelFormat::Rgb8));
        assert_eq!(PixelFormat::with_channels(3, 2), Some(PixelFormat::Rgb16));
        assert_eq!(PixelFormat::with_channels(4, 1), Some(PixelFormat::Rgba8));
        assert_eq!(PixelFormat::with_channels(4, 2), Some(PixelFormat::Rgba16));

        let two = PixelFormat::with_channels(2, 1).unwrap();
        assert_eq!(two, PixelFormat::Multi8(NonZeroU16::new(2).unwrap()));
        let five16 = PixelFormat::with_channels(5, 2).unwrap();
        assert_eq!(five16, PixelFormat::Multi16(NonZeroU16::new(5).unwrap()));

        assert_eq!(PixelFormat::with_channels(0, 1), None);
        assert_eq!(PixelFormat::with_channels(1, 3), None);
        assert_eq!(
            PixelFormat::with_channels(usize::from(u16::MAX) + 1, 1),
            None
        );
    }

    #[test]
    fn multi_variant_geometry() {
        let m8 = PixelFormat::with_channels(5, 1).unwrap();
        assert_eq!(m8.channels(), 5);
        assert_eq!(m8.bytes_per_channel(), 1);
        assert_eq!(m8.bytes_per_pixel(), 5);
        assert!(!m8.has_alpha());
        assert_eq!(m8.with_alpha(), m8);
        assert_eq!(m8.without_alpha(), m8);

        let m16 = PixelFormat::with_channels(5, 2).unwrap();
        assert_eq!(m16.channels(), 5);
        assert_eq!(m16.bytes_per_channel(), 2);
        assert_eq!(m16.bytes_per_pixel(), 10);
    }

    #[test]
    fn float_variant_geometry() {
        let rgba = PixelFormat::RgbaF32;
        assert_eq!(rgba.channels(), 4);
        assert_eq!(rgba.bytes_per_channel(), 4);
        assert_eq!(rgba.bytes_per_pixel(), 16);

        let gray = PixelFormat::FloatF32(NonZeroU16::new(1).unwrap());
        assert_eq!(gray.channels(), 1);
        assert_eq!(gray.bytes_per_channel(), 4);
        assert_eq!(gray.bytes_per_pixel(), 4);

        let rgb = PixelFormat::FloatF32(NonZeroU16::new(3).unwrap());
        assert_eq!(rgb.channels(), 3);
        assert_eq!(rgb.bytes_per_channel(), 4);
        assert_eq!(rgb.bytes_per_pixel(), 12);
    }

    #[test]
    fn with_channels_canonicalizes_float() {
        assert_eq!(PixelFormat::with_channels(4, 4), Some(PixelFormat::RgbaF32));
        assert_eq!(
            PixelFormat::with_channels(1, 4),
            Some(PixelFormat::FloatF32(NonZeroU16::new(1).unwrap()))
        );
        assert_eq!(
            PixelFormat::with_channels(7, 4),
            Some(PixelFormat::FloatF32(NonZeroU16::new(7).unwrap()))
        );
        assert_eq!(PixelFormat::with_channels(0, 4), None);
        assert_eq!(PixelFormat::with_channels(1, 8), None);
    }

    #[test]
    fn is_float_correctness() {
        assert!(PixelFormat::RgbaF32.is_float());
        assert!(PixelFormat::FloatF32(NonZeroU16::new(2).unwrap()).is_float());
        assert!(!PixelFormat::Gray8.is_float());
        assert!(!PixelFormat::Gray16.is_float());
        assert!(!PixelFormat::Rgb8.is_float());
        assert!(!PixelFormat::Rgba8.is_float());
        assert!(!PixelFormat::Rgb16.is_float());
        assert!(!PixelFormat::Rgba16.is_float());
        assert!(!PixelFormat::with_channels(5, 1).unwrap().is_float());
        assert!(!PixelFormat::with_channels(5, 2).unwrap().is_float());
    }

    #[test]
    fn float_alpha_helpers() {
        let f1 = PixelFormat::FloatF32(NonZeroU16::new(1).unwrap());
        let f2 = PixelFormat::FloatF32(NonZeroU16::new(2).unwrap());
        let f3 = PixelFormat::FloatF32(NonZeroU16::new(3).unwrap());

        assert!(PixelFormat::RgbaF32.has_alpha());
        assert!(!f1.has_alpha());
        assert!(!f3.has_alpha());

        assert_eq!(f1.with_alpha(), PixelFormat::RgbaF32);
        assert_eq!(f3.with_alpha(), PixelFormat::RgbaF32);
        assert_eq!(f2.with_alpha(), f2);
        assert_eq!(PixelFormat::RgbaF32.with_alpha(), PixelFormat::RgbaF32);

        assert_eq!(PixelFormat::RgbaF32.without_alpha(), f3);
        assert_eq!(f3.without_alpha(), f3);
        assert_eq!(f2.without_alpha(), f2);
    }

    fn alias_table() -> [(PixelFormat, PixelFormat); 7] {
        let nz = |n: u16| NonZeroU16::new(n).expect("the table holds no zeroes");
        [
            (PixelFormat::Multi8(nz(1)), PixelFormat::Gray8),
            (PixelFormat::Multi8(nz(3)), PixelFormat::Rgb8),
            (PixelFormat::Multi8(nz(4)), PixelFormat::Rgba8),
            (PixelFormat::Multi16(nz(1)), PixelFormat::Gray16),
            (PixelFormat::Multi16(nz(3)), PixelFormat::Rgb16),
            (PixelFormat::Multi16(nz(4)), PixelFormat::Rgba16),
            (PixelFormat::FloatF32(nz(4)), PixelFormat::RgbaF32),
        ]
    }

    #[test]
    fn floatf32_4_and_rgbaf32_answer_alike() {
        let alias = PixelFormat::FloatF32(NonZeroU16::new(4).expect("4 is non-zero"));
        let named = PixelFormat::RgbaF32;

        assert_eq!(alias.channels(), named.channels(), "channels disagree");
        assert_eq!(
            alias.bytes_per_channel(),
            named.bytes_per_channel(),
            "bytes_per_channel disagree"
        );
        assert_eq!(
            alias.bytes_per_pixel(),
            named.bytes_per_pixel(),
            "bytes_per_pixel disagree"
        );
        assert_eq!(alias.is_float(), named.is_float(), "is_float disagrees");
        assert_eq!(
            alias.has_alpha(),
            named.has_alpha(),
            "has_alpha disagrees: FloatF32(4) says {} and RgbaF32 says {}",
            alias.has_alpha(),
            named.has_alpha()
        );
        assert_eq!(
            alias.with_alpha(),
            named.with_alpha(),
            "with_alpha disagrees"
        );
        assert_eq!(
            alias.without_alpha(),
            named.without_alpha(),
            "without_alpha disagrees"
        );
    }

    #[test]
    fn every_tuple_spelling_behaves_like_its_canonical_form() {
        for n in 1..=8u16 {
            let nz = NonZeroU16::new(n).expect("n starts at 1");
            for (tuple, depth) in [
                (PixelFormat::Multi8(nz), 1usize),
                (PixelFormat::Multi16(nz), 2),
                (PixelFormat::FloatF32(nz), 4),
            ] {
                let named = PixelFormat::with_channels(usize::from(n), depth)
                    .expect("1..=8 bands at depth 1/2/4 is a valid format");
                assert_eq!(
                    tuple.channels(),
                    named.channels(),
                    "{tuple:?} and {named:?} disagree on channels"
                );
                assert_eq!(
                    tuple.bytes_per_channel(),
                    named.bytes_per_channel(),
                    "{tuple:?} and {named:?} disagree on bytes_per_channel"
                );
                assert_eq!(
                    tuple.bytes_per_pixel(),
                    named.bytes_per_pixel(),
                    "{tuple:?} and {named:?} disagree on bytes_per_pixel"
                );
                assert_eq!(
                    tuple.is_float(),
                    named.is_float(),
                    "{tuple:?} and {named:?} disagree on is_float"
                );
                assert_eq!(
                    tuple.has_alpha(),
                    named.has_alpha(),
                    "{tuple:?} and {named:?} disagree on has_alpha"
                );
                assert_eq!(
                    tuple.with_alpha(),
                    named.with_alpha(),
                    "{tuple:?} and {named:?} disagree on with_alpha"
                );
                assert_eq!(
                    tuple.without_alpha(),
                    named.without_alpha(),
                    "{tuple:?} and {named:?} disagree on without_alpha"
                );
            }
        }
    }

    #[test]
    fn alpha_helpers_land_on_the_named_variant() {
        for (alias, named) in alias_table() {
            assert_eq!(
                alias.with_alpha(),
                named.with_alpha(),
                "{alias:?}.with_alpha() must match {named:?}.with_alpha()"
            );
            assert_eq!(
                alias.without_alpha(),
                named.without_alpha(),
                "{alias:?}.without_alpha() must match {named:?}.without_alpha()"
            );
        }
    }

    #[test]
    fn canonical_maps_the_alias_table_and_nothing_else() {
        let nz = |n: u16| NonZeroU16::new(n).expect("the table holds no zeroes");

        for (alias, named) in alias_table() {
            assert_eq!(
                alias.canonical(),
                named,
                "{alias:?} must canonicalize to {named:?}"
            );
            assert!(
                !alias.is_canonical(),
                "{alias:?} is not the canonical spelling of its layout"
            );
            assert!(named.is_canonical(), "{named:?} is canonical");
        }

        for fmt in [
            PixelFormat::Gray8,
            PixelFormat::Gray16,
            PixelFormat::Rgb8,
            PixelFormat::Rgba8,
            PixelFormat::Rgb16,
            PixelFormat::Rgba16,
            PixelFormat::RgbaF32,
            PixelFormat::Multi8(nz(2)),
            PixelFormat::Multi8(nz(7)),
            PixelFormat::Multi16(nz(2)),
            PixelFormat::Multi16(nz(5)),
            PixelFormat::FloatF32(nz(1)),
            PixelFormat::FloatF32(nz(3)),
            PixelFormat::FloatF32(nz(7)),
        ] {
            assert_eq!(
                fmt.canonical(),
                fmt,
                "{fmt:?} is already canonical and must be left alone"
            );
            assert!(fmt.is_canonical(), "{fmt:?} must report as canonical");
        }
    }

    #[test]
    fn with_channels_uses_a_named_variant_for_exactly_the_aliased_counts() {
        for n in 1..=300usize {
            for depth in [1usize, 2, 4] {
                let fmt = PixelFormat::with_channels(n, depth)
                    .expect("1..=300 bands at depth 1/2/4 is a valid format");
                let is_named = matches!(
                    fmt,
                    PixelFormat::Gray8
                        | PixelFormat::Gray16
                        | PixelFormat::Rgb8
                        | PixelFormat::Rgba8
                        | PixelFormat::Rgb16
                        | PixelFormat::Rgba16
                        | PixelFormat::RgbaF32
                );
                let wants_named = if depth == 4 {
                    n == 4
                } else {
                    n == 1 || n == 3 || n == 4
                };
                assert_eq!(
                    is_named,
                    wants_named,
                    "with_channels({n}, {depth}) produced {fmt:?}, which is \
                     {}a named variant",
                    if is_named { "" } else { "not " }
                );
                assert!(
                    fmt.is_canonical(),
                    "with_channels({n}, {depth}) produced the non-canonical {fmt:?}"
                );
            }
        }
    }

    #[test]
    fn read_sample_f64_reads_every_kind() {
        let cases: [(SampleKind, Vec<u8>, f64); 11] = [
            (SampleKind::U8, vec![0], 0.0),
            (SampleKind::U8, vec![255], 255.0),
            (SampleKind::I8, vec![0xFF], -1.0),
            (SampleKind::I8, vec![0x80], -128.0),
            (SampleKind::U16, 65535u16.to_ne_bytes().to_vec(), 65535.0),
            (SampleKind::I16, (-1i16).to_ne_bytes().to_vec(), -1.0),
            (
                SampleKind::I16,
                i16::MIN.to_ne_bytes().to_vec(),
                f64::from(i16::MIN),
            ),
            (SampleKind::U32, 1u32.to_ne_bytes().to_vec(), 1.0),
            (
                SampleKind::U32,
                u32::MAX.to_ne_bytes().to_vec(),
                f64::from(u32::MAX),
            ),
            (SampleKind::I32, (-1i32).to_ne_bytes().to_vec(), -1.0),
            (SampleKind::F32, 1.5f32.to_ne_bytes().to_vec(), 1.5),
        ];
        for (kind, bytes, want) in cases {
            assert_eq!(bytes.len(), kind.bytes(), "{kind:?} bytes disagree");
            let mut buf = vec![0xAAu8; kind.bytes()];
            buf.extend_from_slice(&bytes);
            let got = read_sample_f64(&buf, kind, kind.bytes());
            assert_eq!(got, want, "{kind:?} read back as {got} not {want}");
        }
    }

    #[test]
    fn read_sample_f64_agrees_with_the_carried_kinds() {
        assert_eq!(read_sample_f64(&[200], SampleKind::U8, 0), 200.0);
        assert_eq!(
            read_sample_f64(&40000u16.to_ne_bytes(), SampleKind::U16, 0),
            40000.0
        );
        assert_eq!(
            read_sample_f64(&(-2.5f32).to_ne_bytes(), SampleKind::F32, 0),
            -2.5
        );
    }

    #[test]
    fn write_sample_f64_writes_every_kind() {
        let cases: [(SampleKind, f64, Vec<u8>); 7] = [
            (SampleKind::U8, 200.0, vec![200]),
            (SampleKind::I8, -100.0, vec![(-100i8) as u8]),
            (SampleKind::U16, 40000.0, 40000u16.to_ne_bytes().to_vec()),
            (
                SampleKind::I16,
                -30000.0,
                (-30000i16).to_ne_bytes().to_vec(),
            ),
            (SampleKind::U32, 90_000.0, 90_000u32.to_ne_bytes().to_vec()),
            (
                SampleKind::I32,
                -90_000.0,
                (-90_000i32).to_ne_bytes().to_vec(),
            ),
            (SampleKind::F32, -2.5, (-2.5f32).to_ne_bytes().to_vec()),
        ];
        for (kind, v, want) in cases {
            assert_eq!(want.len(), kind.bytes(), "{kind:?} bytes disagree");
            let mut buf = vec![0xAAu8; kind.bytes() * 3];
            write_sample_f64(&mut buf, kind, kind.bytes(), v);
            assert_eq!(
                &buf[kind.bytes()..kind.bytes() * 2],
                &want[..],
                "{kind:?} wrote the wrong bytes for {v}"
            );
            assert!(
                buf[..kind.bytes()].iter().all(|&b| b == 0xAA),
                "{kind:?} wrote below its offset"
            );
            assert!(
                buf[kind.bytes() * 2..].iter().all(|&b| b == 0xAA),
                "{kind:?} wrote past its sample"
            );
            assert_eq!(
                read_sample_f64(&buf, kind, kind.bytes()),
                v,
                "{kind:?} did not round-trip {v}"
            );
        }
    }

    #[test]
    fn write_sample_f64_clips_and_truncates() {
        for kind in [
            SampleKind::U8,
            SampleKind::I8,
            SampleKind::U16,
            SampleKind::I16,
            SampleKind::U32,
            SampleKind::I32,
        ] {
            let (lo, hi) = kind.range().expect("an integer kind has a range");
            let mut buf = vec![0u8; kind.bytes()];
            let write_read = |buf: &mut Vec<u8>, v: f64| {
                write_sample_f64(buf, kind, 0, v);
                read_sample_f64(buf, kind, 0)
            };
            assert_eq!(write_read(&mut buf, 1e12), hi as f64, "{kind:?} ceiling");
            assert_eq!(write_read(&mut buf, -1e12), lo as f64, "{kind:?} floor");
            assert_eq!(write_read(&mut buf, 1.7), 1.0, "{kind:?} truncates up");
            assert_eq!(
                write_read(&mut buf, -1.7),
                if kind.is_signed() { -1.0 } else { 0.0 },
                "{kind:?} truncates down"
            );
            assert_eq!(write_read(&mut buf, f64::NAN), 0.0, "{kind:?} NaN");
            assert_eq!(
                write_read(&mut buf, -1.0),
                if kind.is_signed() { -1.0 } else { 0.0 },
                "{kind:?} floor at -1"
            );
        }
        let mut buf = vec![0u8; 4];
        write_sample_f64(&mut buf, SampleKind::F32, 0, 1.7);
        assert_eq!(read_sample_f64(&buf, SampleKind::F32, 0), 1.7f32 as f64);
        write_sample_f64(&mut buf, SampleKind::F32, 0, -1e12);
        assert_eq!(
            read_sample_f64(&buf, SampleKind::F32, 0),
            f64::from(-1e12f32),
            "the float kind clipped a value it can hold"
        );
    }

    #[test]
    fn uint32_is_canonical_at_every_band_count() {
        let n = |v: u16| NonZeroU16::new(v).unwrap();
        for bands in [1u16, 2, 3, 4, 7] {
            let fmt = PixelFormat::Uint32(n(bands));
            assert_eq!(fmt.canonical(), fmt, "Uint32({bands}) is not canonical");
            assert!(fmt.is_canonical());
            assert_eq!(fmt.channels(), usize::from(bands));
            assert_eq!(fmt.bytes_per_pixel(), usize::from(bands) * 4);
            assert!(!fmt.is_float(), "Uint32({bands}) claims to be float");
        }
        assert_eq!(PixelFormat::Multi8(n(4)).canonical(), PixelFormat::Rgba8);
        assert_eq!(
            PixelFormat::FloatF32(n(4)).canonical(),
            PixelFormat::RgbaF32
        );
    }

    #[test]
    fn uint32_alpha_follows_the_four_band_rule() {
        let n = |v: u16| NonZeroU16::new(v).unwrap();
        assert!(PixelFormat::Uint32(n(4)).has_alpha());
        for bands in [1u16, 2, 3, 5, 7] {
            assert!(
                !PixelFormat::Uint32(n(bands)).has_alpha(),
                "Uint32({bands}) claims alpha"
            );
        }
        assert!(PixelFormat::FloatF32(n(4)).has_alpha());
        assert!(!PixelFormat::FloatF32(n(3)).has_alpha());

        assert_eq!(
            PixelFormat::Uint32(n(1)).with_alpha(),
            PixelFormat::Uint32(n(4))
        );
        assert_eq!(
            PixelFormat::Uint32(n(3)).with_alpha(),
            PixelFormat::Uint32(n(4))
        );
        assert_eq!(
            PixelFormat::Uint32(n(4)).with_alpha(),
            PixelFormat::Uint32(n(4))
        );
        assert_eq!(
            PixelFormat::Uint32(n(4)).without_alpha(),
            PixelFormat::Uint32(n(3))
        );
        assert_eq!(
            PixelFormat::Uint32(n(3)).without_alpha(),
            PixelFormat::Uint32(n(3))
        );
        assert_eq!(
            PixelFormat::Uint32(n(7)).with_alpha(),
            PixelFormat::Uint32(n(7))
        );
        assert_eq!(
            PixelFormat::Uint32(n(7)).without_alpha(),
            PixelFormat::Uint32(n(7))
        );
    }
}
