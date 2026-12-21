use std::path::Path;

use lopdf::content::{Content, Operation};
use lopdf::{Dictionary, Document, Object};
use thiserror::Error;

use super::pdf_image_decode::{parms_for, unpredict};
use super::pdf_layers::{OcModel, PdfLayerMode};
use super::pdf_shading::{PdfFillPattern, PdfShading, PdfShadingPaint, read_shading};
use super::pdf_text::{PdfTextRun, TextContext, TextParams, TextTracker};
use super::pdf_tiling::{PdfTiling, read_tiling};
use super::text_policy::{TextFontOutcome, TextReport, font_outcome};
use crate::pdf::{PageRotation, PdfError, page_object_id, page_rotation_of, page_visible_box};

pub type PdfPoint = [f64; 2];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PdfVectorLimits {
    pub max_form_depth: u32,
    pub max_operations: u64,
    pub max_graphics_stack: usize,
    pub max_entities: usize,
    pub max_content_bytes: u64,
    pub max_segments_per_path: usize,
    pub max_images: usize,
    pub max_image_bytes: u64,
    pub max_image_stream_bytes: u64,
    pub max_font_bytes: u64,
}

impl Default for PdfVectorLimits {
    fn default() -> Self {
        Self {
            max_form_depth: 16,
            max_operations: 4_000_000,
            max_graphics_stack: 256,
            max_entities: 1_000_000,
            max_content_bytes: 64 << 20,
            max_segments_per_path: 1_000_000,
            max_images: 4_096,
            max_image_bytes: 512 << 20,
            max_image_stream_bytes: 64 << 20,
            max_font_bytes: 16 << 20,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum PdfPathSegment {
    MoveTo(PdfPoint),
    LineTo(PdfPoint),
    CurveTo {
        c1: PdfPoint,
        c2: PdfPoint,
        end: PdfPoint,
    },
    Close,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum PdfFillRule {
    NonZero,
    EvenOdd,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PdfPaintIntent {
    pub fill: Option<PdfFillRule>,
    pub stroke: bool,
    pub close: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PdfDash {
    pub array: Vec<f64>,
    pub phase: f64,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct PdfStrokeParams {
    pub width: Option<f64>,
    pub round_cap: bool,
    pub dash: Option<PdfDash>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PdfProvenance {
    pub page: usize,
    pub operator: String,
    pub form_path: Vec<String>,
    pub sequence: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PdfFormClip {
    pub form_path: Vec<String>,
    pub corners: [PdfPoint; 4],
    pub first_sequence: u64,
    pub end_sequence: u64,
    pub first_paint_order: u64,
    pub end_paint_order: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PdfPathEntity {
    pub segments: Vec<PdfPathSegment>,
    pub paint: PdfPaintIntent,
    pub clip: Option<PdfFillRule>,
    pub fill_colour: [u8; 3],
    pub stroke_colour: [u8; 3],
    pub fill_alpha: u8,
    pub stroke_alpha: u8,
    pub ctm_scale: f64,
    pub ctm_anisotropy: f64,
    pub fill_pattern: Option<PdfFillPattern>,
    pub pattern_unread: bool,
    pub active_clips: Vec<u64>,
    pub oc_groups: Vec<String>,
    pub soft_masked: bool,
    pub text_clipped: bool,
    pub stroke_params: PdfStrokeParams,
    pub provenance: PdfProvenance,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PdfVectorPage {
    pub page: usize,
    pub width: f64,
    pub height: f64,
    pub rotation_degrees: i64,
    pub entities: Vec<PdfPathEntity>,
    pub form_clips: Vec<PdfFormClip>,
    pub unbalanced_restores: u32,
    pub colour_operators: std::collections::BTreeMap<String, u64>,
    pub text: TextReport,
    pub shading_paints: u32,
    pub pattern_selections: u32,
    pub images: Vec<PdfImagePlacement>,
    pub texts: Vec<PdfTextRun>,
    pub texts_not_recovered: u32,
    pub viewports: Vec<PdfViewport>,
    pub user_unit: f64,
    pub lgidicts: Vec<PdfLgiDict>,
    pub shadings: Vec<PdfShading>,
    pub shading_ops: Vec<PdfShadingPaint>,
    pub shadings_not_sampled: u32,
    pub tilings: Vec<PdfTiling>,
    pub tilings_not_read: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PdfLgiDict {
    pub affine: [f64; 6],
    pub projection_type: String,
    pub datum: Option<String>,
    pub zone: Option<i64>,
    pub hemisphere: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PdfViewport {
    pub bbox: [f64; 4],
    pub name: Option<String>,
    pub measure: Option<PdfMeasure>,
}

#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum PdfMeasure {
    Rl {
        ratio: String,
        x: Option<PdfNumberFormat>,
        y: Option<PdfNumberFormat>,
    },
    Geo {
        local: Vec<PdfPoint>,
        geographic: Vec<[f64; 2]>,
        gcs: PdfGcs,
    },
    Unread {
        subtype: String,
        detail: String,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct PdfNumberFormat {
    pub unit: String,
    pub factor: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PdfGcs {
    pub projected: bool,
    pub epsg: Option<i64>,
    pub wkt: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PdfImagePlacement {
    pub name: Option<String>,
    pub ctm: [f64; 6],
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub bits_per_component: Option<u32>,
    pub colour_space: Option<String>,
    pub decode: Option<Vec<f64>>,
    pub image_mask: bool,
    pub smask: bool,
    pub filters: Vec<String>,
    pub active_clips: Vec<u64>,
    pub soft_masked: bool,
    pub text_clipped: bool,
    pub fill_colour: [u8; 3],
    pub provenance: PdfProvenance,
    pub paint_order: u64,
    pub(crate) stream_over_cap: Option<(u64, u64)>,
    pub(crate) raw: Option<RawImage>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RawImage {
    pub(crate) dict: Dictionary,
    pub(crate) content: Vec<u8>,
}

impl RawImage {
    pub(crate) fn byte_len(&self) -> u64 {
        fn walk(o: &Object) -> u64 {
            match o {
                Object::String(s, _) => s.len() as u64,
                Object::Stream(s) => {
                    s.content.len() as u64 + s.dict.iter().map(|(_, v)| walk(v)).sum::<u64>()
                }
                Object::Array(a) => a.iter().map(walk).sum(),
                Object::Dictionary(d) => d.iter().map(|(_, v)| walk(v)).sum(),
                _ => 0,
            }
        }
        self.content.len() as u64 + self.dict.iter().map(|(_, v)| walk(v)).sum::<u64>()
    }
}

fn inline_key(key: &[u8]) -> &[u8] {
    match key {
        b"BPC" => b"BitsPerComponent",
        b"CS" => b"ColorSpace",
        b"D" => b"Decode",
        b"DP" => b"DecodeParms",
        b"F" => b"Filter",
        b"H" => b"Height",
        b"IM" => b"ImageMask",
        b"I" => b"Interpolate",
        b"W" => b"Width",
        other => other,
    }
}

fn inline_value(key: &[u8], value: &Object) -> Object {
    let spell = |n: &[u8]| -> Vec<u8> {
        match (key, n) {
            (b"ColorSpace", b"G") => b"DeviceGray".to_vec(),
            (b"ColorSpace", b"RGB") => b"DeviceRGB".to_vec(),
            (b"ColorSpace", b"CMYK") => b"DeviceCMYK".to_vec(),
            (b"ColorSpace", b"I") => b"Indexed".to_vec(),
            (b"Filter", b"AHx") => b"ASCIIHexDecode".to_vec(),
            (b"Filter", b"A85") => b"ASCII85Decode".to_vec(),
            (b"Filter", b"LZW") => b"LZWDecode".to_vec(),
            (b"Filter", b"Fl") => b"FlateDecode".to_vec(),
            (b"Filter", b"RL") => b"RunLengthDecode".to_vec(),
            (b"Filter", b"CCF") => b"CCITTFaxDecode".to_vec(),
            (b"Filter", b"DCT") => b"DCTDecode".to_vec(),
            _ => n.to_vec(),
        }
    };
    match value {
        Object::Name(n) => Object::Name(spell(n)),
        Object::Array(a) if matches!(key, b"ColorSpace" | b"Filter") => Object::Array(
            a.iter()
                .map(|o| match o {
                    Object::Name(n) => Object::Name(spell(n)),
                    other => other.clone(),
                })
                .collect(),
        ),
        other => other.clone(),
    }
}

const IMAGE_REF_DEPTH: u32 = 6;

fn image_stream(doc: &Document, stream: &lopdf::Stream, inline: bool) -> RawImage {
    fn resolve(doc: &Document, o: &Object, depth: u32, drop_stream_bytes: bool) -> Option<Object> {
        if depth == 0 {
            return None;
        }
        match o {
            Object::Reference(id) => {
                let target = doc.objects.get(id)?;
                resolve(doc, target, depth - 1, drop_stream_bytes)
            }
            Object::Array(a) => {
                let is_icc =
                    a.first().and_then(|f| f.as_name().ok()) == Some(b"ICCBased".as_slice());
                let is_indexed = a.first().and_then(|f| f.as_name().ok())
                    == Some(b"Indexed".as_slice())
                    || a.first().and_then(|f| f.as_name().ok()) == Some(b"I".as_slice());
                Some(Object::Array(
                    a.iter()
                        .enumerate()
                        .filter_map(|(i, e)| match resolve(doc, e, depth - 1, is_icc) {
                            Some(Object::Stream(s)) if is_indexed && i == 3 => {
                                Some(Object::String(s.content, lopdf::StringFormat::Literal))
                            }
                            other => other,
                        })
                        .collect(),
                ))
            }
            Object::Dictionary(d) => {
                let mut out = Dictionary::new();
                for (k, v) in d.iter() {
                    if let Some(v) = resolve(doc, v, depth - 1, false) {
                        out.set(k.clone(), v);
                    }
                }
                Some(Object::Dictionary(out))
            }
            Object::Stream(s) => {
                let mut dict = Dictionary::new();
                for (k, v) in s.dict.iter() {
                    if let Some(v) = resolve(doc, v, depth - 1, false) {
                        dict.set(k.clone(), v);
                    }
                }
                let content = if drop_stream_bytes {
                    Vec::new()
                } else {
                    s.content.clone()
                };
                Some(Object::Stream(lopdf::Stream::new(dict, content)))
            }
            other => Some(other.clone()),
        }
    }
    let mut dict = Dictionary::new();
    for (k, v) in stream.dict.iter() {
        let key: &[u8] = if inline { inline_key(k) } else { k };
        if !matches!(
            key,
            b"Width"
                | b"Height"
                | b"BitsPerComponent"
                | b"ColorSpace"
                | b"Decode"
                | b"DecodeParms"
                | b"Filter"
                | b"ImageMask"
                | b"SMask"
                | b"SMaskInData"
                | b"Mask"
                | b"Interpolate"
                | b"Intent"
        ) {
            continue;
        }
        let v = if inline {
            inline_value(key, v)
        } else {
            v.clone()
        };
        if let Some(v) = resolve(doc, &v, IMAGE_REF_DEPTH, false) {
            dict.set(key.to_vec(), v);
        }
    }
    RawImage {
        dict,
        content: stream.content.clone(),
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum PdfVectorError {
    #[error("PDF read error: {0}")]
    Read(String),
    #[error("page {page} is out of range (document has {total})")]
    PageOutOfRange { page: usize, total: usize },
    #[error("the PDF is encrypted")]
    Encrypted,
    #[error("unsupported /Rotate {0}")]
    UnsupportedRotation(i64),
    #[error("page {page}: content stream error: {detail}")]
    ContentStream { page: usize, detail: String },
    #[error("form XObject depth limit max_form_depth={limit} exceeded at depth {observed}")]
    FormDepthExceeded { limit: u32, observed: u32 },
    #[error("operation limit max_operations={limit} exceeded ({observed} operations)")]
    OperationLimitExceeded { limit: u64, observed: u64 },
    #[error("graphics state stack limit max_graphics_stack={limit} exceeded at depth {observed}")]
    GraphicsStackExceeded { limit: usize, observed: usize },
    #[error("entity limit max_entities={limit} exceeded")]
    EntityLimitExceeded { limit: usize },
    #[error("content stream limit max_content_bytes={limit} exceeded ({observed} bytes)")]
    ContentBytesExceeded { limit: u64, observed: u64 },
    #[error("path segment limit max_segments_per_path={limit} exceeded ({observed} segments)")]
    PathSegmentsExceeded { limit: usize, observed: usize },
    #[error("image limit max_images={limit} exceeded")]
    ImageLimitExceeded { limit: usize },
    #[error("image data limit max_image_bytes={limit} exceeded ({observed} bytes)")]
    ImageBytesExceeded { limit: u64, observed: u64 },
    #[error("font limit on {what} exceeded: limit {limit}, observed {observed}")]
    FontLimitExceeded {
        what: &'static str,
        limit: u64,
        observed: u64,
    },
    #[error("/Resources reference cycle through object {object}")]
    ResourceCycle { object: u32 },
    #[error("page {page}: unusable page box: {detail}")]
    InvalidPageBox { page: usize, detail: String },
}

pub fn extract_page_paths(
    path: &Path,
    page: usize,
    limits: &PdfVectorLimits,
) -> Result<PdfVectorPage, PdfVectorError> {
    let bytes = std::fs::read(path).map_err(|e| PdfVectorError::Read(e.to_string()))?;
    extract_page_paths_from_bytes(&bytes, page, limits)
}

pub fn extract_page_paths_from_bytes(
    bytes: &[u8],
    page: usize,
    limits: &PdfVectorLimits,
) -> Result<PdfVectorPage, PdfVectorError> {
    crate::pdf_guard::check(bytes).map_err(|limit| PdfVectorError::ContentBytesExceeded {
        limit: limit as u64,
        observed: limit as u64 + 1,
    })?;
    let doc = Document::load_mem(bytes).map_err(|e| PdfVectorError::Read(e.to_string()))?;
    if doc.is_encrypted() {
        return Err(PdfVectorError::Encrypted);
    }
    let pages = doc.get_pages();
    let page_id = page_object_id(&pages, page).map_err(|e| match e {
        PdfError::PageOutOfRange { page, total } => PdfVectorError::PageOutOfRange { page, total },
        other => PdfVectorError::Read(other.to_string()),
    })?;

    let rotation = page_rotation_of(&doc, page_id).map_err(|e| match e {
        PdfError::UnsupportedRotation(d) => PdfVectorError::UnsupportedRotation(d),
        other => PdfVectorError::Read(other.to_string()),
    })?;
    let [l, b, r, t] = page_visible_box(&doc, page_id).unwrap_or([0.0, 0.0, 612.0, 792.0]);
    let (w, h) = (r - l, t - b);
    if ![l, b, r, t, w, h].iter().all(|v| v.is_finite()) || w <= 0.0 || h <= 0.0 {
        return Err(PdfVectorError::InvalidPageBox {
            page,
            detail: format!("[{l} {b} {r} {t}] has no finite, positive extent"),
        });
    }
    let base = Matrix::translate(-l, -b).then(&rotation_matrix(rotation, w, h));
    let (width, height) = match rotation {
        PageRotation::Quarter | PageRotation::ThreeQuarter => (h, w),
        _ => (w, h),
    };

    let mut content_bytes = 0u64;
    let content = page_content(&doc, page_id, page, limits, &mut content_bytes)?;
    let ops = decode(&content, page, limits, 0, 0)?;
    drop(content);
    let mut run = Run {
        content_bytes,
        doc: &doc,
        limits,
        page,
        out: Vec::new(),
        operations: 0,
        unbalanced: 0,
        shadings: 0,
        patterns: 0,
        images: Vec::new(),
        form_path: Vec::new(),
        stack: Vec::new(),
        clips: Vec::new(),
        soft_mask: false,
        text_clip: false,
        render_mode: 0,
        text_clip_pending: false,
        form_clips: Vec::new(),
        stroke: PdfStrokeParams::default(),
        colour_operators: std::collections::BTreeMap::new(),
        text: TextReport::default(),
        tracker: TextTracker::new(limits),
        font: TextFontOutcome::Unresolved,
        fill: [0, 0, 0],
        stroke_colour: [0, 0, 0],
        fill_alpha: 255,
        stroke_alpha: 255,
        fill_pattern: None,
        pattern_unread: false,
        pattern_base: base,
        shading_defs: Vec::new(),
        shading_ops: Vec::new(),
        shading_cache: std::collections::BTreeMap::new(),
        shadings_not_sampled: 0,
        tiling_defs: Vec::new(),
        tiling_cache: std::collections::BTreeMap::new(),
        tilings_not_read: 0,
        image_bytes: 0,
        oc: OcModel::load(&doc),
        hidden: 0,
        oc_open: Vec::new(),
    };
    let resources = inherited_resources(&doc, page_id)?;
    run.stream(&ops, resources, base, 0)?;

    fn read_lgidicts(doc: &Document, page_id: lopdf::ObjectId, base: &Matrix) -> Vec<PdfLgiDict> {
        fn deref<'a>(doc: &'a Document, o: &'a Object) -> Option<&'a Object> {
            doc.dereference(o).ok().map(|(_, o)| o)
        }
        let text = |d: &Dictionary, key: &[u8]| {
            d.get(key)
                .ok()
                .and_then(|o| deref(doc, o))
                .and_then(|o| lopdf::decode_text_string(o).ok())
        };
        let Some(entry) = doc
            .get_dictionary(page_id)
            .ok()
            .and_then(|d| d.get(b"LGIDict").ok())
            .and_then(|o| deref(doc, o))
        else {
            return Vec::new();
        };
        let dicts: Vec<&Object> = match entry {
            Object::Array(a) => a.iter().take(64).collect(),
            other => vec![other],
        };
        let [a, b, c, d, e, f] = base.0;
        let det = a * d - b * c;
        let inverse = Matrix([
            d / det,
            -b / det,
            -c / det,
            a / det,
            (c * f - d * e) / det,
            (b * e - a * f) / det,
        ]);
        dicts
            .into_iter()
            .filter_map(|o| {
                let l = deref(doc, o)?.as_dict().ok()?;
                let ctm: Vec<f64> = deref(doc, l.get(b"CTM").ok()?)?
                    .as_array()
                    .ok()?
                    .iter()
                    .map(|v| {
                        let v = deref(doc, v)?;
                        number(v).or_else(|| lopdf::decode_text_string(v).ok()?.trim().parse().ok())
                    })
                    .collect::<Option<_>>()?;
                let ctm: [f64; 6] = ctm.try_into().ok()?;
                if !ctm.iter().all(|v| v.is_finite()) {
                    return None;
                }
                let [ma, mb, mc, md, me, mf] = inverse.then(&Matrix(ctm)).0;
                let p = l
                    .get(b"Projection")
                    .ok()
                    .and_then(|o| deref(doc, o))
                    .and_then(|o| o.as_dict().ok());
                Some(PdfLgiDict {
                    affine: [ma, mc, mb, md, me, mf],
                    projection_type: p
                        .and_then(|p| text(p, b"ProjectionType"))
                        .unwrap_or_default(),
                    datum: p.and_then(|p| text(p, b"Datum")),
                    zone: p
                        .and_then(|p| p.get(b"Zone").ok())
                        .and_then(|o| deref(doc, o))
                        .and_then(|o| {
                            o.as_i64()
                                .ok()
                                .or_else(|| lopdf::decode_text_string(o).ok()?.trim().parse().ok())
                        }),
                    hemisphere: p.and_then(|p| text(p, b"Hemisphere")),
                })
            })
            .collect()
    }

    fn read_viewports(doc: &Document, page_id: lopdf::ObjectId, base: &Matrix) -> Vec<PdfViewport> {
        fn deref<'a>(doc: &'a Document, o: &'a Object) -> Option<&'a Object> {
            doc.dereference(o).ok().map(|(_, o)| o)
        }
        let numbers = |o: &Object| -> Option<Vec<f64>> {
            deref(doc, o)?
                .as_array()
                .ok()?
                .iter()
                .map(|v| deref(doc, v).and_then(number))
                .collect()
        };
        let text = |d: &Dictionary, key: &[u8]| {
            d.get(key)
                .ok()
                .and_then(|o| deref(doc, o))
                .and_then(|o| lopdf::decode_text_string(o).ok())
        };
        let Some(vps) = doc
            .get_dictionary(page_id)
            .ok()
            .and_then(|d| d.get(b"VP").ok())
            .and_then(|o| deref(doc, o))
            .and_then(|o| o.as_array().ok())
        else {
            return Vec::new();
        };
        let format = |d: &Dictionary, key: &[u8]| -> Option<PdfNumberFormat> {
            let first = deref(doc, d.get(key).ok()?)?.as_array().ok()?.first()?;
            let f = deref(doc, first)?.as_dict().ok()?;
            Some(PdfNumberFormat {
                unit: text(f, b"U")?,
                factor: number(deref(doc, f.get(b"C").ok()?)?)?,
            })
        };
        let measure = |m: &Dictionary, [x0, y0, x1, y1]: [f64; 4]| -> PdfMeasure {
            let subtype = m
                .get(b"Subtype")
                .ok()
                .and_then(|o| o.as_name().ok())
                .map(|n| String::from_utf8_lossy(n).into_owned())
                .unwrap_or_default();
            let unread = |detail: &str| PdfMeasure::Unread {
                subtype: subtype.clone(),
                detail: detail.to_owned(),
            };
            match subtype.as_str() {
                "RL" => PdfMeasure::Rl {
                    ratio: text(m, b"R").unwrap_or_default(),
                    x: format(m, b"X"),
                    y: format(m, b"Y"),
                },
                "GEO" => {
                    let pairs = |key: &[u8]| m.get(key).ok().and_then(numbers);
                    let Some(gpts) = pairs(b"GPTS") else {
                        return unread("no /GPTS array of numbers");
                    };
                    let unit = pairs(b"LPTS")
                        .or_else(|| pairs(b"Bounds"))
                        .unwrap_or_else(|| vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0]);
                    if gpts.len() != unit.len() || gpts.len() % 2 != 0 || gpts.len() > 2 * 1024 {
                        return unread(
                            "/GPTS and /LPTS are not the same number of pairs, up to 1024",
                        );
                    }
                    let Some(gcs) = m
                        .get(b"GCS")
                        .ok()
                        .and_then(|o| deref(doc, o))
                        .and_then(|o| o.as_dict().ok())
                    else {
                        return unread("no /GCS dictionary");
                    };
                    PdfMeasure::Geo {
                        local: unit
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .map(|p| base.apply([x0 + p[0] * (x1 - x0), y0 + p[1] * (y1 - y0)]))
                            .collect(),
                        geographic: gpts.as_chunks::<2>().0.to_vec(),
                        gcs: PdfGcs {
                            projected: gcs.get(b"Type").ok().and_then(|o| o.as_name().ok())
                                == Some(b"PROJCS".as_slice()),
                            epsg: gcs
                                .get(b"EPSG")
                                .ok()
                                .and_then(|o| deref(doc, o))
                                .and_then(|o| o.as_i64().ok()),
                            wkt: text(gcs, b"WKT"),
                        },
                    }
                }
                _ => unread("a measure subtype this reader does not take"),
            }
        };
        vps.iter()
            .take(64)
            .filter_map(|vp| {
                let d = deref(doc, vp)?.as_dict().ok()?;
                let b = numbers(d.get(b"BBox").ok()?)?;
                let &[ax, ay, bx, by] = b.as_slice() else {
                    return None;
                };
                let user = [ax.min(bx), ay.min(by), ax.max(bx), ay.max(by)];
                if !user.iter().all(|v| v.is_finite()) {
                    return None;
                }
                let (p, q) = (
                    base.apply([user[0], user[1]]),
                    base.apply([user[2], user[3]]),
                );
                Some(PdfViewport {
                    bbox: [
                        p[0].min(q[0]),
                        p[1].min(q[1]),
                        p[0].max(q[0]),
                        p[1].max(q[1]),
                    ],
                    name: text(d, b"Name"),
                    measure: d
                        .get(b"Measure")
                        .ok()
                        .and_then(|o| deref(doc, o))
                        .and_then(|o| o.as_dict().ok())
                        .map(|m| measure(m, user)),
                })
            })
            .collect()
    }

    Ok(PdfVectorPage {
        page,
        width,
        height,
        rotation_degrees: rotation.as_degrees(),
        entities: run.out,
        form_clips: run.form_clips,
        unbalanced_restores: run.unbalanced,
        colour_operators: run.colour_operators,
        text: run.text,
        shading_paints: run.shadings,
        pattern_selections: run.patterns,
        images: run.images,
        texts_not_recovered: run.tracker.unrecovered,
        texts: run.tracker.runs,
        viewports: read_viewports(&doc, page_id, &base),
        lgidicts: read_lgidicts(&doc, page_id, &base),
        shadings: run.shading_defs,
        shading_ops: run.shading_ops,
        shadings_not_sampled: run.shadings_not_sampled,
        tilings: run.tiling_defs,
        tilings_not_read: run.tilings_not_read,
        user_unit: doc
            .get_dictionary(page_id)
            .ok()
            .and_then(|d| d.get(b"UserUnit").ok())
            .and_then(|o| doc.dereference(o).ok())
            .and_then(|(_, o)| number(o))
            .unwrap_or(1.0),
    })
}

#[derive(Debug, Clone, Copy)]
struct Matrix([f64; 6]);

impl Matrix {
    const IDENTITY: Self = Self([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);

    fn translate(x: f64, y: f64) -> Self {
        Self([1.0, 0.0, 0.0, 1.0, x, y])
    }

    fn then(&self, next: &Self) -> Self {
        let [a, b, c, d, e, f] = self.0;
        let [na, nb, nc, nd, ne, nf] = next.0;
        Self([
            a * na + b * nc,
            a * nb + b * nd,
            c * na + d * nc,
            c * nb + d * nd,
            e * na + f * nc + ne,
            e * nb + f * nd + nf,
        ])
    }

    fn apply(&self, p: PdfPoint) -> PdfPoint {
        let [a, b, c, d, e, f] = self.0;
        [a * p[0] + c * p[1] + e, b * p[0] + d * p[1] + f]
    }
}

fn rotation_matrix(rotation: PageRotation, w: f64, h: f64) -> Matrix {
    match rotation {
        PageRotation::Zero => Matrix::IDENTITY,
        PageRotation::Quarter => Matrix([0.0, -1.0, 1.0, 0.0, 0.0, w]),
        PageRotation::Half => Matrix([-1.0, 0.0, 0.0, -1.0, w, h]),
        PageRotation::ThreeQuarter => Matrix([0.0, 1.0, -1.0, 0.0, h, 0.0]),
    }
}

fn stream_error(page: usize, detail: impl Into<String>) -> PdfVectorError {
    PdfVectorError::ContentStream {
        page,
        detail: detail.into(),
    }
}

pub(super) fn stream_bytes(
    stream: &lopdf::Stream,
    page: usize,
    limits: &PdfVectorLimits,
    used: &mut u64,
) -> Result<Vec<u8>, PdfVectorError> {
    let over = |observed: u64| PdfVectorError::ContentBytesExceeded {
        limit: limits.max_content_bytes,
        observed,
    };
    let remaining = limits.max_content_bytes.saturating_sub(*used);
    let filters: Vec<Vec<u8>> = match stream.dict.get(b"Filter") {
        Err(_) => Vec::new(),
        Ok(Object::Name(n)) => vec![n.clone()],
        Ok(Object::Array(a)) => a
            .iter()
            .map(|o| {
                o.as_name()
                    .map(<[u8]>::to_vec)
                    .map_err(|_| stream_error(page, "stream filter: entry is not a name"))
            })
            .collect::<Result<_, _>>()?,
        Ok(_) => {
            return Err(stream_error(
                page,
                "stream filter: /Filter is not a name or array",
            ));
        }
    };
    let out = if filters.is_empty() {
        *used = used.saturating_add(stream.content.len() as u64);
        if stream.content.len() as u64 > remaining {
            return Err(over(*used));
        }
        stream.content.clone()
    } else {
        let (last, head) = filters.split_last().expect("not empty");
        let ascii = |f: &Vec<u8>| {
            matches!(
                f.as_slice(),
                b"ASCIIHexDecode" | b"AHx" | b"ASCII85Decode" | b"A85"
            )
        };
        let flate = matches!(last.as_slice(), b"FlateDecode" | b"Fl");
        if !head.iter().all(ascii) || !(flate || ascii(last)) {
            return Err(stream_error(
                page,
                format!(
                    "stream filter: unsupported chain {:?}",
                    filters
                        .iter()
                        .map(|f| String::from_utf8_lossy(f).into_owned())
                        .collect::<Vec<_>>()
                ),
            ));
        }
        let entries: Vec<&Object> = match stream.dict.get(b"DecodeParms") {
            Err(_) => Vec::new(),
            Ok(Object::Array(a)) => a.iter().collect(),
            Ok(one) => vec![one],
        };
        if stream.dict.get(b"DP").is_ok() {
            return Err(stream_error(page, "stream filter: /DP is not supported"));
        }
        for (i, entry) in entries.iter().enumerate() {
            let ok = match entry {
                Object::Null => true,
                Object::Dictionary(d) => {
                    d.is_empty()
                        || (i == head.len()
                            && flate
                            && d.iter().all(|(_, v)| !matches!(v, Object::Reference(_))))
                }
                _ => false,
            };
            if !ok {
                return Err(stream_error(
                    page,
                    "stream filter: this /DecodeParms entry is not supported",
                ));
            }
        }
        let flate_parms = parms_for(&stream.dict, head.len()).filter(|_| flate);
        let stages: &[Vec<u8>] = if flate { head } else { &filters };
        let mut packed = std::borrow::Cow::Borrowed(stream.content.as_slice());
        for (i, stage) in stages.iter().enumerate() {
            let canonical = match stage.as_slice() {
                b"ASCIIHexDecode" | b"AHx" => "ASCIIHexDecode",
                _ => "ASCII85Decode",
            };
            let room = if flate || i + 1 < stages.len() {
                usize::MAX
            } else {
                usize::try_from(remaining).unwrap_or(usize::MAX)
            };
            packed = std::borrow::Cow::Owned(
                super::pdf_image_decode::ascii_decode(canonical, &packed, room).map_err(
                    |e| match e {
                        super::pdf_image_decode::AsciiError::Over => {
                            over(used.saturating_add(remaining).saturating_add(1))
                        }
                        super::pdf_image_decode::AsciiError::Bad(d) => {
                            stream_error(page, format!("stream filter: {d}"))
                        }
                    },
                )?,
            );
        }
        if flate {
            use std::io::Read;
            let mut out = Vec::new();
            flate2::read::ZlibDecoder::new(&packed[..])
                .take(remaining.saturating_add(1))
                .read_to_end(&mut out)
                .map_err(|e| stream_error(page, format!("stream filter: {e}")))?;
            *used = used.saturating_add(out.len() as u64);
            if out.len() as u64 > remaining {
                return Err(over(*used));
            }
            let max_row = out.len();
            unpredict(flate_parms, out, max_row)
                .map_err(|e| stream_error(page, format!("stream filter: {e}")))?
        } else {
            *used = used.saturating_add(packed.len() as u64);
            if packed.len() as u64 > remaining {
                return Err(over(*used));
            }
            packed.into_owned()
        }
    };
    Ok(out)
}

fn page_content(
    doc: &Document,
    page_id: lopdf::ObjectId,
    page: usize,
    limits: &PdfVectorLimits,
    used: &mut u64,
) -> Result<Vec<u8>, PdfVectorError> {
    let mut out = Vec::new();
    let bad = || stream_error(page, "/Contents entry is not a stream");
    let Some(contents) = doc
        .get_dictionary(page_id)
        .ok()
        .and_then(|d| d.get(b"Contents").ok())
    else {
        return Ok(out);
    };
    fn one<'a>(
        doc: &'a Document,
        o: &'a Object,
        page: usize,
    ) -> Result<&'a lopdf::Stream, PdfVectorError> {
        let (_, obj) = doc
            .dereference(o)
            .map_err(|e| stream_error(page, format!("/Contents: {e}")))?;
        obj.as_stream()
            .map_err(|_| stream_error(page, "/Contents entry is not a stream"))
    }
    let (_, top) = doc
        .dereference(contents)
        .map_err(|e| stream_error(page, format!("/Contents: {e}")))?;
    let streams: Vec<&lopdf::Stream> = match top {
        Object::Array(items) => items
            .iter()
            .map(|o| one(doc, o, page))
            .collect::<Result<_, _>>()?,
        other => vec![other.as_stream().map_err(|_| bad())?],
    };
    for stream in streams {
        out.extend_from_slice(&stream_bytes(stream, page, limits, used)?);
        out.push(b'\n');
    }
    Ok(out)
}

fn check_tokens(
    bytes: &[u8],
    limits: &PdfVectorLimits,
    ops_used: u64,
    depth_base: usize,
) -> Result<(), Scan> {
    let (mut ops, mut depth) = (0u64, 0usize);
    fn is_space(b: u8) -> bool {
        matches!(b, 0 | b'\t' | b'\n' | 0x0c | b'\r' | b' ')
    }
    fn is_delim(b: u8) -> bool {
        matches!(
            b,
            b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%'
        )
    }
    let (mut i, mut arrays, mut dicts) = (0usize, 0usize, 0usize);
    let mut in_inline_image = false;
    while i < bytes.len() {
        let b = bytes[i];
        match b {
            _ if is_space(b) => i += 1,
            b'%' => {
                while i < bytes.len() && bytes[i] != b'\n' && bytes[i] != b'\r' {
                    i += 1;
                }
            }
            b'(' => {
                let (mut depth, mut j) = (1usize, i + 1);
                while j < bytes.len() && depth > 0 {
                    match bytes[j] {
                        b'\\' => j += 1,
                        b'(' => depth += 1,
                        b')' => depth -= 1,
                        _ => {}
                    }
                    j += 1;
                }
                if depth > 0 {
                    return Err(Scan::Lex(format!("unterminated string at byte {i}")));
                }
                i = j;
            }
            b'<' if bytes.get(i + 1) == Some(&b'<') => {
                dicts += 1;
                i += 2;
            }
            b'<' => match bytes[i..].iter().position(|&c| c == b'>') {
                Some(n) => i += n + 1,
                None => return Err(Scan::Lex(format!("unterminated hex string at byte {i}"))),
            },
            b'>' if bytes.get(i + 1) == Some(&b'>') => {
                dicts = dicts
                    .checked_sub(1)
                    .ok_or_else(|| Scan::Lex(format!("`>>` without `<<` at byte {i}")))?;
                i += 2;
            }
            b'[' => {
                arrays += 1;
                i += 1;
            }
            b']' => {
                arrays = arrays
                    .checked_sub(1)
                    .ok_or_else(|| Scan::Lex(format!("`]` without `[` at byte {i}")))?;
                i += 1;
            }
            b')' | b'>' | b'{' | b'}' => i += 1,
            b'/' => {
                i += 1;
                while i < bytes.len() && !is_space(bytes[i]) && !is_delim(bytes[i]) {
                    i += 1;
                }
            }
            _ => {
                let start = i;
                while i < bytes.len() && !is_space(bytes[i]) && !is_delim(bytes[i]) {
                    i += 1;
                }
                if is_number_start(bytes[start]) {
                    check_number(&bytes[start..i]).map_err(Scan::Lex)?;
                }
                match &bytes[start..i] {
                    b"BI" => in_inline_image = true,
                    b"ID" if in_inline_image => {
                        let mut j = i;
                        let end = loop {
                            if j + 2 > bytes.len() {
                                return Err(Scan::Lex("inline image has no `EI`".to_string()));
                            }
                            if &bytes[j..j + 2] == b"EI"
                                && j > i
                                && is_space(bytes[j - 1])
                                && bytes.get(j + 2).is_none_or(|c| is_space(*c))
                            {
                                break j + 2;
                            }
                            j += 1;
                        };
                        in_inline_image = false;
                        i = end;
                    }
                    tok if !is_operand(tok) => {
                        ops += 1;
                        if ops_used + ops > limits.max_operations {
                            return Err(Scan::Operations(ops_used + ops));
                        }
                        match tok {
                            b"q" => {
                                depth += 1;
                                if depth_base + depth > limits.max_graphics_stack {
                                    return Err(Scan::Stack(depth_base + depth));
                                }
                            }
                            b"Q" => depth = depth.saturating_sub(1),
                            _ => {}
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    if arrays > 0 {
        return Err(Scan::Lex("unterminated array".to_string()));
    }
    if dicts > 0 {
        return Err(Scan::Lex("unterminated dictionary".to_string()));
    }
    Ok(())
}

enum Scan {
    Lex(String),
    Operations(u64),
    Stack(usize),
}

fn is_number_start(b: u8) -> bool {
    b.is_ascii_digit() || matches!(b, b'+' | b'-' | b'.')
}

fn check_number(tok: &[u8]) -> Result<(), String> {
    let text = String::from_utf8_lossy(tok);
    let body = tok
        .strip_prefix(b"+")
        .or(tok.strip_prefix(b"-"))
        .unwrap_or(tok);
    let (int, frac) = match body.iter().position(|&c| c == b'.') {
        Some(n) => (&body[..n], Some(&body[n + 1..])),
        None => (body, None),
    };
    let digits = |d: &[u8]| d.iter().all(u8::is_ascii_digit);
    if !digits(int)
        || !frac.is_none_or(digits)
        || (int.is_empty() && frac.is_none_or(<[u8]>::is_empty))
    {
        return Err(format!("malformed number `{text}`"));
    }
    if frac.is_none() && int.len() > 18 {
        return Err(format!("integer `{text}` is out of range"));
    }
    Ok(())
}

fn is_operand(tok: &[u8]) -> bool {
    matches!(tok, b"true" | b"false" | b"null" | b"BI" | b"ID" | b"EI")
        || tok
            .first()
            .is_some_and(|b| b.is_ascii_digit() || matches!(b, b'+' | b'-' | b'.'))
}

fn decode(
    bytes: &[u8],
    page: usize,
    limits: &PdfVectorLimits,
    ops_used: u64,
    depth_base: usize,
) -> Result<Vec<Operation>, PdfVectorError> {
    check_tokens(bytes, limits, ops_used, depth_base).map_err(|e| match e {
        Scan::Lex(e) => stream_error(page, format!("tokenize: {e}")),
        Scan::Operations(observed) => PdfVectorError::OperationLimitExceeded {
            limit: limits.max_operations,
            observed,
        },
        Scan::Stack(observed) => PdfVectorError::GraphicsStackExceeded {
            limit: limits.max_graphics_stack,
            observed,
        },
    })?;
    Content::decode(bytes)
        .map(|c| c.operations)
        .map_err(|e| stream_error(page, format!("tokenize: {e}")))
}

fn deref<'a>(doc: &'a Document, obj: &'a Object) -> Option<&'a Object> {
    match obj {
        Object::Reference(id) => doc.get_object(*id).ok(),
        other => Some(other),
    }
}

fn as_dict<'a>(doc: &'a Document, obj: &'a Object) -> Option<&'a Dictionary> {
    deref(doc, obj)?.as_dict().ok()
}

fn group_name(doc: &Document, target: &Object) -> Option<String> {
    let dict = as_dict(doc, target)?;
    let named = |group: &Object| {
        let name = as_dict(doc, group)?.get(b"Name").ok()?;
        lopdf::decode_text_string(deref(doc, name)?).ok()
    };
    match dict.get(b"OCGs").ok().and_then(|o| deref(doc, o)) {
        Some(Object::Array(groups)) => Some(
            groups
                .iter()
                .filter_map(named)
                .collect::<Vec<String>>()
                .join("\u{1f}"),
        ),
        Some(single) => named(single),
        None => named(target),
    }
}

fn resolve_dict<'a>(
    doc: &'a Document,
    obj: &'a Object,
) -> Result<Option<&'a Dictionary>, PdfVectorError> {
    let mut seen: Vec<lopdf::ObjectId> = Vec::new();
    let mut cur = obj;
    loop {
        match cur {
            Object::Reference(id) => {
                if seen.contains(id) || seen.len() >= 64 {
                    return Err(PdfVectorError::ResourceCycle { object: id.0 });
                }
                seen.push(*id);
                match doc.objects.get(id) {
                    Some(next) => cur = next,
                    None => return Ok(None),
                }
            }
            Object::Dictionary(d) => return Ok(Some(d)),
            _ => return Ok(None),
        }
    }
}

fn inherited_resources(
    doc: &Document,
    page_id: lopdf::ObjectId,
) -> Result<Option<&Dictionary>, PdfVectorError> {
    let mut seen = vec![page_id];
    let mut current = page_id;
    loop {
        let Some(dict) = doc.get_object(current).ok().and_then(|o| o.as_dict().ok()) else {
            return Ok(None);
        };
        if let Ok(r) = dict.get(b"Resources") {
            return resolve_dict(doc, r);
        }
        current = match dict.get(b"Parent") {
            Ok(Object::Reference(id)) => *id,
            _ => return Ok(None),
        };
        if seen.contains(&current) {
            return Err(PdfVectorError::ResourceCycle { object: current.0 });
        }
        seen.push(current);
    }
}

fn number(o: &Object) -> Option<f64> {
    match o {
        Object::Integer(i) => Some(*i as f64),
        Object::Real(f) => Some(f64::from(*f)),
        _ => None,
    }
}

struct Run<'a> {
    doc: &'a Document,
    limits: &'a PdfVectorLimits,
    page: usize,
    content_bytes: u64,
    out: Vec<PdfPathEntity>,
    operations: u64,
    unbalanced: u32,
    shadings: u32,
    patterns: u32,
    images: Vec<PdfImagePlacement>,
    form_path: Vec<String>,
    stack: Vec<Saved>,
    clips: Vec<u64>,
    soft_mask: bool,
    text_clip: bool,
    render_mode: i64,
    text_clip_pending: bool,
    form_clips: Vec<PdfFormClip>,
    stroke: PdfStrokeParams,
    colour_operators: std::collections::BTreeMap<String, u64>,
    text: TextReport,
    tracker: TextTracker,
    font: TextFontOutcome,
    fill: [u8; 3],
    stroke_colour: [u8; 3],
    fill_alpha: u8,
    stroke_alpha: u8,
    fill_pattern: Option<PdfFillPattern>,
    pattern_unread: bool,
    pattern_base: Matrix,
    shading_defs: Vec<PdfShading>,
    shading_ops: Vec<PdfShadingPaint>,
    shading_cache: std::collections::BTreeMap<(lopdf::ObjectId, [u64; 6]), Option<usize>>,
    shadings_not_sampled: u32,
    tiling_defs: Vec<PdfTiling>,
    tiling_cache: std::collections::BTreeMap<(lopdf::ObjectId, [u64; 6]), Option<usize>>,
    tilings_not_read: u32,
    image_bytes: u64,
    oc: Option<OcModel>,
    hidden: u32,
    oc_open: Vec<Option<String>>,
}

struct Saved {
    fill: [u8; 3],
    stroke_colour: [u8; 3],
    fill_alpha: u8,
    stroke_alpha: u8,
    fill_pattern: Option<PdfFillPattern>,
    pattern_unread: bool,
    ctm: Matrix,
    clips: usize,
    soft_mask: bool,
    text_clip: bool,
    render_mode: i64,
    stroke: PdfStrokeParams,
    font: TextFontOutcome,
    text: TextParams,
}

#[derive(Default)]
struct PathState {
    segments: Vec<PdfPathSegment>,
    current: Option<PdfPoint>,
    start: Option<PdfPoint>,
    clip: Option<PdfFillRule>,
}

impl Run<'_> {
    fn err(&self, detail: impl Into<String>) -> PdfVectorError {
        stream_error(self.page, detail)
    }

    fn operands(&self, op: &Operation, n: usize) -> Result<Vec<f64>, PdfVectorError> {
        if op.operands.len() != n {
            return Err(self.err(format!(
                "`{}` takes {n} operands, found {}",
                op.operator,
                op.operands.len()
            )));
        }
        op.operands
            .iter()
            .map(|o| {
                number(o)
                    .filter(|v| v.is_finite())
                    .ok_or_else(|| self.err(format!("`{}` has a non-numeric operand", op.operator)))
            })
            .collect()
    }

    fn stream(
        &mut self,
        ops: &[Operation],
        resources: Option<&Dictionary>,
        mut ctm: Matrix,
        depth: u32,
    ) -> Result<(), PdfVectorError> {
        let base = self.stack.len();
        let oc_base = self.oc_open.len();
        let mut path = PathState::default();
        let mut marks: Vec<bool> = Vec::new();
        for op in ops {
            self.operations += 1;
            if self.operations > self.limits.max_operations {
                return Err(PdfVectorError::OperationLimitExceeded {
                    limit: self.limits.max_operations,
                    observed: self.operations,
                });
            }
            let runs_before = self.tracker.runs.len();
            let paint_order = self.paint_order();
            self.tracker.operator(
                self.doc,
                resources,
                &op.operator,
                &op.operands,
                &TextContext {
                    ctm: ctm.0,
                    render_mode: self.render_mode,
                    fill: self.fill,
                    sequence: self.out.len() as u64,
                    paint_order,
                    active_clips: &self.clips,
                    text_clipped: self.text_clip,
                },
            )?;
            if self.hidden > 0 {
                self.tracker.runs.truncate(runs_before);
            }
            match op.operator.as_str() {
                "BMC" => {
                    marks.push(false);
                    self.oc_open.push(None);
                }
                "BDC" => {
                    let target = match op.operands.as_slice() {
                        [Object::Name(tag), Object::Name(prop)] if tag == b"OC" => {
                            let doc = self.doc;
                            resources
                                .and_then(|r| r.get(b"Properties").ok())
                                .and_then(|p| as_dict(doc, p))
                                .and_then(|p| p.get(prop).ok())
                        }
                        _ => None,
                    };
                    let hide = match (target, &self.oc) {
                        (Some(target), Some(oc)) => !oc.shows(self.doc, target, PdfLayerMode::View),
                        _ => false,
                    };
                    self.oc_open
                        .push(target.and_then(|t| group_name(self.doc, t)));
                    self.hidden += u32::from(hide);
                    marks.push(hide);
                }
                "EMC" => {
                    self.oc_open.pop();
                    if marks.pop() == Some(true) {
                        self.hidden -= 1;
                    }
                }
                "q" => {
                    let observed = self.stack.len() + 1;
                    if observed > self.limits.max_graphics_stack {
                        return Err(PdfVectorError::GraphicsStackExceeded {
                            limit: self.limits.max_graphics_stack,
                            observed,
                        });
                    }
                    self.stack.push(Saved {
                        ctm,
                        clips: self.clips.len(),
                        soft_mask: self.soft_mask,
                        text_clip: self.text_clip,
                        render_mode: self.render_mode,
                        stroke: self.stroke.clone(),
                        font: self.font,
                        text: self.tracker.params.clone(),
                        fill: self.fill,
                        stroke_colour: self.stroke_colour,
                        fill_alpha: self.fill_alpha,
                        stroke_alpha: self.stroke_alpha,
                        fill_pattern: self.fill_pattern,
                        pattern_unread: self.pattern_unread,
                    });
                }
                "Q" => {
                    if self.stack.len() > base {
                        if let Some(saved) = self.stack.pop() {
                            ctm = saved.ctm;
                            self.clips.truncate(saved.clips);
                            self.soft_mask = saved.soft_mask;
                            self.text_clip = saved.text_clip;
                            self.render_mode = saved.render_mode;
                            self.stroke = saved.stroke;
                            self.font = saved.font;
                            self.tracker.params = saved.text;
                            self.fill = saved.fill;
                            self.stroke_colour = saved.stroke_colour;
                            self.fill_alpha = saved.fill_alpha;
                            self.stroke_alpha = saved.stroke_alpha;
                            self.fill_pattern = saved.fill_pattern;
                            self.pattern_unread = saved.pattern_unread;
                        }
                    } else {
                        self.unbalanced += 1;
                    }
                }
                "cm" => {
                    let v = self.operands(op, 6)?;
                    ctm = Matrix([v[0], v[1], v[2], v[3], v[4], v[5]]).then(&ctm);
                    if !ctm.0.iter().all(|c| c.is_finite()) {
                        return Err(self.err("`cm` overflows the current transformation matrix"));
                    }
                }
                "m" => {
                    let v = self.operands(op, 2)?;
                    let p = [v[0], v[1]];
                    path.segments.push(PdfPathSegment::MoveTo(ctm.apply(p)));
                    path.current = Some(p);
                    path.start = Some(p);
                }
                "l" => {
                    let v = self.operands(op, 2)?;
                    self.need_point(&path, "l")?;
                    let p = [v[0], v[1]];
                    path.segments.push(PdfPathSegment::LineTo(ctm.apply(p)));
                    path.current = Some(p);
                }
                "c" => {
                    let v = self.operands(op, 6)?;
                    self.need_point(&path, "c")?;
                    self.curve(&mut path, &ctm, [v[0], v[1]], [v[2], v[3]], [v[4], v[5]]);
                }
                "v" => {
                    let v = self.operands(op, 4)?;
                    let cur = self.need_point(&path, "v")?;
                    self.curve(&mut path, &ctm, cur, [v[0], v[1]], [v[2], v[3]]);
                }
                "y" => {
                    let v = self.operands(op, 4)?;
                    self.need_point(&path, "y")?;
                    self.curve(&mut path, &ctm, [v[0], v[1]], [v[2], v[3]], [v[2], v[3]]);
                }
                "h" => {
                    self.operands(op, 0)?;
                    close(&mut path);
                }
                "re" => {
                    let v = self.operands(op, 4)?;
                    let (x, y, w, h) = (v[0], v[1], v[2], v[3]);
                    let corners = [[x, y], [x + w, y], [x + w, y + h], [x, y + h]];
                    path.segments
                        .push(PdfPathSegment::MoveTo(ctm.apply(corners[0])));
                    for c in &corners[1..] {
                        path.segments.push(PdfPathSegment::LineTo(ctm.apply(*c)));
                    }
                    path.segments.push(PdfPathSegment::Close);
                    path.current = Some(corners[0]);
                    path.start = Some(corners[0]);
                }
                "W" => path.clip = Some(PdfFillRule::NonZero),
                "W*" => path.clip = Some(PdfFillRule::EvenOdd),
                "n" => self.paint(&mut path, &ctm, op, None, false, false)?,
                "S" => self.paint(&mut path, &ctm, op, None, true, false)?,
                "s" => self.paint(&mut path, &ctm, op, None, true, true)?,
                "f" | "F" => self.paint(
                    &mut path,
                    &ctm,
                    op,
                    Some(PdfFillRule::NonZero),
                    false,
                    false,
                )?,
                "f*" => self.paint(
                    &mut path,
                    &ctm,
                    op,
                    Some(PdfFillRule::EvenOdd),
                    false,
                    false,
                )?,
                "B" => self.paint(&mut path, &ctm, op, Some(PdfFillRule::NonZero), true, false)?,
                "B*" => self.paint(&mut path, &ctm, op, Some(PdfFillRule::EvenOdd), true, false)?,
                "b" => self.paint(&mut path, &ctm, op, Some(PdfFillRule::NonZero), true, true)?,
                "b*" => self.paint(&mut path, &ctm, op, Some(PdfFillRule::EvenOdd), true, true)?,
                "w" => self.stroke.width = Some(self.operands(op, 1)?[0]),
                "J" => self.stroke.round_cap = self.operands(op, 1)?[0] == 1.0,
                "d" => self.dash(op)?,
                "g" | "G" | "rg" | "RG" | "k" | "K" | "cs" | "CS" | "sc" | "SC" => {
                    *self
                        .colour_operators
                        .entry(op.operator.clone())
                        .or_insert(0) += 1;
                    self.fill_operator(op);
                }
                "gs" => self.ext_gstate(op, resources),
                "Do" => self.do_xobject(op, resources, &ctm, depth)?,
                "Tf" => self.font = font_outcome(self.doc, resources, op.operands.first()),
                "Tr" => self.render_mode = self.operands(op, 1)?[0] as i64,
                "ET" => {
                    if std::mem::take(&mut self.text_clip_pending) {
                        self.text_clip = true;
                    }
                }
                "Tj" | "TJ" | "'" | "\"" => {
                    if self.hidden == 0 {
                        self.text.record_pdf(&op.operator, self.font);
                    }
                    if (4..=7).contains(&self.render_mode) {
                        self.text_clip_pending = true;
                    }
                }
                "sh" if self.hidden == 0 => {
                    self.shadings = self.shadings.saturating_add(1);
                    self.paint_shading(op, resources, &ctm);
                }
                "BI" => {
                    let inline = op.operands.first().and_then(|o| o.as_stream().ok());
                    self.record_image(None, &ctm, "BI", inline)?;
                }
                "scn" | "SCN" => {
                    *self
                        .colour_operators
                        .entry(op.operator.clone())
                        .or_insert(0) += 1;
                    self.fill_operator(op);
                    if let Some(Object::Name(name)) = op.operands.last() {
                        self.patterns = self.patterns.saturating_add(1);
                        if op.operator == "scn" {
                            self.fill_pattern = self.pattern_fill(name, resources);
                            self.pattern_unread = self.fill_pattern.is_none();
                        }
                    }
                }
                _ => {}
            }
            if path.segments.len() > self.limits.max_segments_per_path {
                return Err(PdfVectorError::PathSegmentsExceeded {
                    limit: self.limits.max_segments_per_path,
                    observed: path.segments.len(),
                });
            }
            if path.segments.iter().rev().take(5).any(|s| !finite(s)) {
                return Err(self.err(format!(
                    "`{}` produced a non-finite coordinate",
                    op.operator
                )));
            }
        }
        self.stack.truncate(base);
        self.oc_open.truncate(oc_base);
        self.hidden -= marks.iter().filter(|h| **h).count() as u32;
        Ok(())
    }

    fn paint_order(&self) -> u64 {
        (self.tracker.runs.len() + self.images.len()) as u64
    }

    fn need_point(&self, path: &PathState, op: &str) -> Result<PdfPoint, PdfVectorError> {
        path.current
            .ok_or_else(|| self.err(format!("`{op}` with no current point")))
    }

    fn curve(&self, path: &mut PathState, ctm: &Matrix, c1: PdfPoint, c2: PdfPoint, end: PdfPoint) {
        path.segments.push(PdfPathSegment::CurveTo {
            c1: ctm.apply(c1),
            c2: ctm.apply(c2),
            end: ctm.apply(end),
        });
        path.current = Some(end);
    }

    fn paint(
        &mut self,
        path: &mut PathState,
        ctm: &Matrix,
        op: &Operation,
        fill: Option<PdfFillRule>,
        stroke: bool,
        close_first: bool,
    ) -> Result<(), PdfVectorError> {
        self.operands(op, 0)?;
        let mut state = std::mem::take(path);
        if close_first {
            close(&mut state);
        }
        let hidden = self.hidden > 0;
        if hidden && state.clip.is_none() {
            return Ok(());
        }
        let (fill, stroke) = if hidden {
            (None, false)
        } else {
            (fill, stroke)
        };
        if state.segments.is_empty() && state.clip.is_none() {
            return Ok(());
        }
        if self.out.len() >= self.limits.max_entities {
            return Err(PdfVectorError::EntityLimitExceeded {
                limit: self.limits.max_entities,
            });
        }
        let sequence = self.out.len() as u64;
        let [a, b, c, d, _, _] = ctm.0;
        let det = (a * d - b * c).abs();
        let frobenius = a * a + b * b + c * c + d * d;
        let spread = (frobenius * frobenius - 4.0 * det * det).max(0.0).sqrt();
        let large = ((frobenius + spread) / 2.0).sqrt();
        let small = ((frobenius - spread) / 2.0).max(0.0).sqrt();
        self.out.push(PdfPathEntity {
            segments: state.segments,
            paint: PdfPaintIntent {
                fill,
                stroke,
                close: close_first,
            },
            clip: state.clip,
            fill_colour: self.fill,
            stroke_colour: self.stroke_colour,
            fill_alpha: self.fill_alpha,
            stroke_alpha: self.stroke_alpha,
            ctm_scale: det.sqrt(),
            ctm_anisotropy: if small > 0.0 {
                large / small
            } else {
                f64::INFINITY
            },
            fill_pattern: self.fill_pattern,
            pattern_unread: self.pattern_unread,
            active_clips: self.clips.clone(),
            oc_groups: self.oc_open.iter().flatten().cloned().collect(),
            soft_masked: self.soft_mask,
            text_clipped: self.text_clip,
            stroke_params: self.stroke.clone(),
            provenance: PdfProvenance {
                page: self.page,
                operator: op.operator.clone(),
                form_path: self.form_path.clone(),
                sequence,
            },
        });
        if state.clip.is_some() {
            self.clips.push(sequence);
        }
        Ok(())
    }

    fn dash(&mut self, op: &Operation) -> Result<(), PdfVectorError> {
        let [Object::Array(a), phase] = op.operands.as_slice() else {
            return Err(self.err("`d` takes an array and a phase"));
        };
        let array = a
            .iter()
            .map(|o| number(o).filter(|v| v.is_finite()))
            .collect::<Option<Vec<f64>>>()
            .ok_or_else(|| self.err("`d` has a non-numeric dash entry"))?;
        let phase = number(phase)
            .filter(|v| v.is_finite())
            .ok_or_else(|| self.err("`d` has a non-numeric phase"))?;
        self.stroke.dash = Some(PdfDash { array, phase });
        Ok(())
    }

    fn ext_gstate(&mut self, op: &Operation, resources: Option<&Dictionary>) {
        let [Object::Name(name)] = op.operands.as_slice() else {
            return;
        };
        let doc = self.doc;
        let Some(gs) = resources
            .and_then(|r| r.get(b"ExtGState").ok())
            .and_then(|x| as_dict(doc, x))
            .and_then(|d| d.get(name).ok())
            .and_then(|o| as_dict(doc, o))
        else {
            return;
        };
        let alpha = |key: &[u8]| {
            gs.get(key)
                .ok()
                .and_then(|o| deref(doc, o))
                .and_then(number)
                .filter(|v| v.is_finite())
                .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
        };
        if let Some(a) = alpha(b"ca") {
            self.fill_alpha = a;
        }
        if let Some(a) = alpha(b"CA") {
            self.stroke_alpha = a;
        }
        match gs.get(b"SMask").ok().and_then(|m| deref(doc, m)) {
            Some(Object::Name(n)) if n == b"None" => self.soft_mask = false,
            Some(Object::Dictionary(_) | Object::Stream(_)) => self.soft_mask = true,
            _ => {}
        }
    }

    fn fill_operator(&mut self, op: &Operation) {
        let nums: Vec<f64> = op.operands.iter().filter_map(number).collect();
        let unit = |v: f64| v.clamp(0.0, 1.0);
        let byte = |v: f64| (unit(v) * 255.0).round() as u8;
        let stroke = op
            .operator
            .chars()
            .all(|c| c.is_ascii_uppercase() || c == '*');
        let colour = match (op.operator.to_ascii_lowercase().as_str(), nums.as_slice()) {
            ("cs", _) => Some([0, 0, 0]),
            ("g", [g]) | ("sc" | "scn", [g]) => Some([byte(*g); 3]),
            ("rg", [r, g, b]) | ("sc" | "scn", [r, g, b]) => Some([byte(*r), byte(*g), byte(*b)]),
            ("k", [c, m, y, k]) | ("sc" | "scn", [c, m, y, k]) => {
                let rgb = |v: f64| byte((1.0 - unit(v)) * (1.0 - unit(*k)));
                Some([rgb(*c), rgb(*m), rgb(*y)])
            }
            _ => None,
        };
        if let Some(c) = colour {
            if stroke {
                self.stroke_colour = c;
            } else {
                self.fill = c;
                self.fill_pattern = None;
                self.pattern_unread = false;
            }
        }
    }

    fn shading_index(
        &mut self,
        object: &Object,
        resources: Option<&Dictionary>,
        matrix: Matrix,
    ) -> Option<usize> {
        let key = match object {
            Object::Reference(id) => Some((*id, matrix.0.map(f64::to_bits))),
            _ => None,
        };
        if let Some(hit) = key.and_then(|k| self.shading_cache.get(&k)) {
            return *hit;
        }
        let read = read_shading(self.doc, object, resources, matrix.0)
            .filter(|_| self.shading_defs.len() < 4096);
        let index = read.map(|shading| {
            self.shading_defs.push(shading);
            self.shading_defs.len() - 1
        });
        if index.is_none() {
            self.shadings_not_sampled = self.shadings_not_sampled.saturating_add(1);
        }
        if let Some(k) = key {
            self.shading_cache.insert(k, index);
        }
        index
    }

    fn paint_shading(&mut self, op: &Operation, resources: Option<&Dictionary>, ctm: &Matrix) {
        let [Object::Name(name)] = op.operands.as_slice() else {
            return;
        };
        let doc = self.doc;
        let Some(object) = resources
            .and_then(|r| r.get(b"Shading").ok())
            .and_then(|x| as_dict(doc, x))
            .and_then(|d| d.get(name).ok())
        else {
            return;
        };
        let Some(shading) = self.shading_index(object, resources, *ctm) else {
            return;
        };
        self.shading_ops.push(PdfShadingPaint {
            shading,
            active_clips: self.clips.clone(),
            soft_masked: self.soft_mask,
            provenance: PdfProvenance {
                page: self.page,
                operator: op.operator.clone(),
                form_path: self.form_path.clone(),
                sequence: self.out.len() as u64,
            },
        });
    }

    fn pattern_fill(
        &mut self,
        name: &[u8],
        resources: Option<&Dictionary>,
    ) -> Option<PdfFillPattern> {
        let doc = self.doc;
        let object = resources
            .and_then(|r| r.get(b"Pattern").ok())
            .and_then(|x| as_dict(doc, x))
            .and_then(|d| d.get(name).ok())?;
        if deref(doc, object).is_some_and(|o| o.as_stream().is_ok()) {
            let base = self.pattern_base;
            let key = match object {
                Object::Reference(id) => Some((*id, base.0.map(f64::to_bits))),
                _ => None,
            };
            let index = match key.and_then(|k| self.tiling_cache.get(&k)) {
                Some(hit) => *hit,
                None => {
                    let read =
                        read_tiling(doc, object, base.0).filter(|_| self.tiling_defs.len() < 1024);
                    let index = read.map(|tiling| {
                        self.tiling_defs.push(tiling);
                        self.tiling_defs.len() - 1
                    });
                    if index.is_none() {
                        self.tilings_not_read = self.tilings_not_read.saturating_add(1);
                    }
                    if let Some(k) = key {
                        self.tiling_cache.insert(k, index);
                    }
                    index
                }
            };
            return index.map(PdfFillPattern::Tiling);
        }
        let pattern = as_dict(doc, object)?;
        if pattern.get(b"PatternType").ok().and_then(number) != Some(2.0) {
            return None;
        }
        let matrix = match pattern
            .get(b"Matrix")
            .ok()
            .and_then(|m| deref(doc, m))
            .and_then(|m| m.as_array().ok())
        {
            Some(a) if a.len() == 6 => {
                let mut m = [0.0; 6];
                for (slot, o) in m.iter_mut().zip(a) {
                    *slot = deref(doc, o).and_then(number).filter(|v| v.is_finite())?;
                }
                Matrix(m)
            }
            _ => Matrix::IDENTITY,
        };
        let shading = pattern.get(b"Shading").ok()?;
        let base = self.pattern_base;
        self.shading_index(shading, resources, matrix.then(&base))
            .map(PdfFillPattern::Shading)
    }

    fn record_image(
        &mut self,
        name: Option<String>,
        ctm: &Matrix,
        operator: &str,
        stream: Option<&lopdf::Stream>,
    ) -> Result<(), PdfVectorError> {
        if self.hidden > 0 {
            return Ok(());
        }
        if self.images.len() >= self.limits.max_images {
            return Err(PdfVectorError::ImageLimitExceeded {
                limit: self.limits.max_images,
            });
        }
        let inline = name.is_none();
        let raw = stream.map(|s| image_stream(self.doc, s, inline));
        let held = raw.as_ref().map_or(0, RawImage::byte_len);
        let cap = self.limits.max_image_stream_bytes;
        let over = (held > cap).then_some((held, cap));
        let kept = if over.is_some() { 0 } else { held };
        self.image_bytes = self.image_bytes.saturating_add(kept);
        if self.image_bytes > self.limits.max_image_bytes {
            return Err(PdfVectorError::ImageBytesExceeded {
                limit: self.limits.max_image_bytes,
                observed: self.image_bytes,
            });
        }
        let dict = raw.as_ref().map(|r| &r.dict);
        let int = |key: &[u8]| {
            dict.and_then(|d| d.get(key).ok())
                .and_then(|o| o.as_i64().ok())
                .and_then(|v| u32::try_from(v).ok())
                .filter(|v| *v > 0)
        };
        let image_mask = matches!(
            dict.and_then(|d| d.get(b"ImageMask").ok()),
            Some(Object::Boolean(true))
        );
        let colour_space = dict
            .and_then(|d| d.get(b"ColorSpace").ok())
            .and_then(|o| match o {
                Object::Name(n) => Some(String::from_utf8_lossy(n).into_owned()),
                Object::Array(a) => a
                    .first()
                    .and_then(|f| f.as_name().ok())
                    .map(|n| String::from_utf8_lossy(n).into_owned()),
                _ => None,
            });
        let filters = dict
            .and_then(|d| d.get(b"Filter").ok())
            .map(|f| match f {
                Object::Name(n) => vec![String::from_utf8_lossy(n).into_owned()],
                Object::Array(a) => a
                    .iter()
                    .filter_map(|o| o.as_name().ok())
                    .map(|n| String::from_utf8_lossy(n).into_owned())
                    .collect(),
                _ => Vec::new(),
            })
            .unwrap_or_default();
        self.images.push(PdfImagePlacement {
            name,
            ctm: ctm.0,
            width: int(b"Width"),
            height: int(b"Height"),
            bits_per_component: if image_mask {
                Some(1)
            } else {
                int(b"BitsPerComponent")
            },
            colour_space,
            decode: dict
                .and_then(|d| d.get(b"Decode").ok())
                .and_then(|o| o.as_array().ok())
                .map(|a| a.iter().filter_map(number).collect()),
            image_mask,
            smask: dict.is_some_and(|d| d.has(b"SMask")),
            filters,
            active_clips: self.clips.clone(),
            soft_masked: self.soft_mask,
            text_clipped: self.text_clip,
            fill_colour: self.fill,
            provenance: PdfProvenance {
                page: self.page,
                operator: operator.to_string(),
                form_path: self.form_path.clone(),
                sequence: self.out.len() as u64,
            },
            paint_order: self.paint_order(),
            stream_over_cap: over,
            raw: if over.is_some() { None } else { raw },
        });
        Ok(())
    }

    fn do_xobject(
        &mut self,
        op: &Operation,
        resources: Option<&Dictionary>,
        ctm: &Matrix,
        depth: u32,
    ) -> Result<(), PdfVectorError> {
        let [Object::Name(name)] = op.operands.as_slice() else {
            return Err(self.err("`Do` takes one name operand"));
        };
        let doc = self.doc;
        let Some(xobj) = resources
            .and_then(|r| r.get(b"XObject").ok())
            .and_then(|x| as_dict(doc, x))
            .and_then(|d| d.get(name).ok())
            .and_then(|o| deref(doc, o))
            .and_then(|o| o.as_stream().ok())
        else {
            return Ok(());
        };
        if let (Some(oc), Some(target)) = (&self.oc, xobj.dict.get(b"OC").ok())
            && !oc.shows(doc, target, PdfLayerMode::View)
        {
            return Ok(());
        }
        let is_form = xobj
            .dict
            .get(b"Subtype")
            .ok()
            .and_then(|s| s.as_name().ok())
            .is_some_and(|n| n == b"Form");
        if !is_form {
            let is_image = xobj
                .dict
                .get(b"Subtype")
                .ok()
                .and_then(|s| s.as_name().ok())
                .is_some_and(|n| n == b"Image");
            if is_image {
                let name = String::from_utf8_lossy(name).into_owned();
                self.record_image(Some(name), ctm, "Do", Some(xobj))?;
            }
            return Ok(());
        }
        let observed = depth + 1;
        if observed > self.limits.max_form_depth {
            return Err(PdfVectorError::FormDepthExceeded {
                limit: self.limits.max_form_depth,
                observed,
            });
        }
        let matrix = match xobj.dict.get(b"Matrix").ok().and_then(|m| deref(doc, m)) {
            None => Matrix::IDENTITY,
            Some(Object::Array(a)) if a.len() == 6 => {
                let mut m = [0.0; 6];
                for (slot, o) in m.iter_mut().zip(a) {
                    *slot = deref(doc, o)
                        .and_then(number)
                        .filter(|v| v.is_finite())
                        .ok_or_else(|| self.err("form /Matrix has a non-numeric entry"))?;
                }
                Matrix(m)
            }
            Some(_) => return Err(self.err("form /Matrix is not six numbers")),
        };
        let bytes = stream_bytes(xobj, self.page, self.limits, &mut self.content_bytes)?;
        let ops = decode(
            &bytes,
            self.page,
            self.limits,
            self.operations,
            self.stack.len(),
        )?;
        drop(bytes);
        let own = match xobj.dict.get(b"Resources") {
            Ok(r) => resolve_dict(doc, r)?,
            Err(_) => None,
        };
        self.form_path
            .push(String::from_utf8_lossy(name).into_owned());
        let (clips, soft_mask) = (self.clips.len(), self.soft_mask);
        let (text_clip, render_mode) = (self.text_clip, self.render_mode);
        let stroke = self.stroke.clone();
        let (fill_pattern, pattern_base) = (self.fill_pattern, self.pattern_base);
        let pattern_unread = self.pattern_unread;
        let inner = matrix.then(ctm);
        let first_paint_order = self.paint_order();
        let record = form_bbox(doc, xobj).map(|b| {
            let corners =
                [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]].map(|p| inner.apply(p));
            self.form_clips.push(PdfFormClip {
                form_path: self.form_path.clone(),
                corners,
                first_sequence: self.out.len() as u64,
                end_sequence: self.out.len() as u64,
                first_paint_order,
                end_paint_order: first_paint_order,
            });
            self.form_clips.len() - 1
        });
        self.pattern_base = inner;
        let r = self.stream(&ops, own.or(resources), inner, observed);
        if let Some(i) = record {
            self.form_clips[i].end_sequence = self.out.len() as u64;
            self.form_clips[i].end_paint_order = self.paint_order();
        }
        self.clips.truncate(clips);
        self.soft_mask = soft_mask;
        self.text_clip = text_clip;
        self.render_mode = render_mode;
        self.stroke = stroke;
        (self.fill_pattern, self.pattern_base) = (fill_pattern, pattern_base);
        self.pattern_unread = pattern_unread;
        self.form_path.pop();
        r
    }
}

fn form_bbox(doc: &Document, form: &lopdf::Stream) -> Option<[f64; 4]> {
    let Some(Object::Array(a)) = form.dict.get(b"BBox").ok().and_then(|b| deref(doc, b)) else {
        return None;
    };
    let mut v = [0.0; 4];
    if a.len() != 4 {
        return None;
    }
    for (slot, o) in v.iter_mut().zip(a) {
        *slot = deref(doc, o).and_then(number).filter(|n| n.is_finite())?;
    }
    Some([
        v[0].min(v[2]),
        v[1].min(v[3]),
        v[0].max(v[2]),
        v[1].max(v[3]),
    ])
}

fn finite(seg: &PdfPathSegment) -> bool {
    match seg {
        PdfPathSegment::MoveTo(p) | PdfPathSegment::LineTo(p) => p.iter().all(|c| c.is_finite()),
        PdfPathSegment::CurveTo { c1, c2, end } => [c1, c2, end]
            .iter()
            .all(|p| p.iter().all(|c| c.is_finite())),
        _ => true,
    }
}

fn close(path: &mut PathState) {
    if path.segments.is_empty() {
        return;
    }
    path.segments.push(PdfPathSegment::Close);
    path.current = path.start;
}
