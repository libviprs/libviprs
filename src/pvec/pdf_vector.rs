//! The PDF side of the vector boundary (N5.1).
//!
//! `pdf` only ever turned page geometry into pixels. This module reads the path
//! operators of a page's content stream instead, so a vector PDF reaches
//! normalization as geometry without being rasterized first. It is built on
//! `lopdf`, which is a non-optional dependency, so none of it needs the
//! `pdfium` feature.
//!
//! ```text
//! extract_page_paths(path | bytes, page, limits)
//!   tokenize /Contents (one stream or an array of them)
//!   m l c v y h re   ->  PdfPathSegment   (v and y expanded to full cubics)
//!   cm q Q           ->  CTM over a bounded stack
//!   n f f* F B B* b b* S s W W*  ->  PdfPaintIntent, recorded not interpreted
//!   Do (Form XObject) ->  /Matrix composed in, bounded depth and expansion
//!   page box origin removed, /Rotate composed  ->  PdfPathEntity
//! ```
//!
//! # Coordinates
//!
//! Every point in a [`PdfPathEntity`] is in page space: the CTM, the page box
//! origin and the page's `/Rotate` are already applied, the y axis still points
//! up as in PDF, and the origin is the lower-left corner of the page as it is
//! displayed. The numbers are `f64` widened from the `f32` `lopdf` parses, and
//! nothing here compares or flattens them: curve semantics are N5.2's and PVec's.
//!
//! # What crosses the boundary
//!
//! [`PdfPathEntity`] is shaped like the DWG side's `RawEntity`: a geometry
//! payload plus a provenance record. No `lopdf` object, dictionary or stream is
//! in any public signature, and `tests/pvec_pdf_vector.rs` enumerates the public
//! items and fails on one.
//!
//! # Limits
//!
//! [`PdfVectorLimits`] holds the bounds this adapter needs. N3.6 owns the shared
//! limit set and has not landed, so these are local and N3.6 can replace the
//! struct without touching the entity types. A limit that trips is a typed error
//! naming the limit and the observed value, never a truncated result.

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

/// A page-space point, `[x, y]`.
pub type PdfPoint = [f64; 2];

/// Bounds on one extraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PdfVectorLimits {
    /// Deepest Form XObject nesting. The page's own stream is depth 0.
    pub max_form_depth: u32,
    /// Most content-stream operations processed across the page and every form
    /// expansion, which bounds a form that is invoked many times.
    pub max_operations: u64,
    /// Deepest `q` nesting.
    pub max_graphics_stack: usize,
    /// Most entities returned.
    pub max_entities: usize,
    /// Most decoded content-stream bytes across the page and every form expansion.
    /// A compressed stream is cut off while it decodes, so the bound is on memory
    /// and not only on what is eventually read.
    pub max_content_bytes: u64,
    /// Most segments in one path, counted from the path's first operator to the
    /// operator that paints it.
    pub max_segments_per_path: usize,
    /// Most images (image XObjects and inline images) recorded across the page and every form
    /// expansion (issue #1332).
    pub max_images: usize,
    /// Most bytes of encoded image data kept for the bake across the page, so that a page of
    /// many large images cannot be held in memory twice (issue #1332).
    pub max_image_bytes: u64,
    /// Most encoded bytes one image stream may hold. `max_image_bytes` is a page total, so this
    /// is the cap on any one stream; an image over it is refused alone and the page converts
    /// (issue #1362).
    pub max_image_stream_bytes: u64,
    /// Most decoded bytes of font side data (`/ToUnicode` CMaps and `/CIDToGIDMap` streams)
    /// read across the page and every form expansion. An embedded font program is never read, so
    /// it is not counted here (issue #1687).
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

/// One piece of a path, in page space.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum PdfPathSegment {
    /// Start a subpath.
    MoveTo(PdfPoint),
    /// A straight segment to the point.
    LineTo(PdfPoint),
    /// A cubic Bezier with both control points explicit. `v` and `y` arrive here
    /// already expanded.
    CurveTo {
        /// First control point.
        c1: PdfPoint,
        /// Second control point.
        c2: PdfPoint,
        /// End point.
        end: PdfPoint,
    },
    /// Close the current subpath.
    Close,
}

/// A fill or clip rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum PdfFillRule {
    /// Nonzero winding.
    NonZero,
    /// Even-odd.
    EvenOdd,
}

/// What a painting operator asked for. Recorded, not interpreted: style is N5.4,
/// fills are N5.6.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PdfPaintIntent {
    /// The fill rule when the operator fills.
    pub fill: Option<PdfFillRule>,
    /// Whether the operator strokes.
    pub stroke: bool,
    /// Whether the operator closes the subpath first (`s`, `b`, `b*`).
    pub close: bool,
}

/// A dash pattern as `d` set it, unvalidated: N5.4 refuses a degenerate one, this only records.
#[derive(Debug, Clone, PartialEq)]
pub struct PdfDash {
    /// The dash array, as written.
    pub array: Vec<f64>,
    /// The dash phase.
    pub phase: f64,
}

/// The stroke parameters in force when a path was painted: raw `w` and `d` values in the
/// content stream's own units, never scaled by the CTM and never validated (N5.4 does that).
/// `None` means the operator was not seen in scope, which is not the same as `w 0`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PdfStrokeParams {
    /// The last `w` operand.
    pub width: Option<f64>,
    /// The last `d` operands.
    pub dash: Option<PdfDash>,
}

/// Where an entity came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PdfProvenance {
    /// The 1-based page number.
    pub page: usize,
    /// The painting operator that ended the path (`S`, `f*`, `n`).
    pub operator: String,
    /// The Form XObject names invoked on the way, outermost first. Empty for the
    /// page's own stream.
    pub form_path: Vec<String>,
    /// Position of this entity in the page's output order.
    pub sequence: u64,
}

/// A Form XObject's `/BBox` as the clip it is (issue #1380).
///
/// The box is mapped through the form's `/Matrix` and the invoker's CTM, so `corners` are the page
/// space images of the lower left, lower right, upper right and upper left corners. Every entity
/// whose `sequence` is in `first_sequence..end_sequence` was painted inside the form.
#[derive(Debug, Clone, PartialEq)]
pub struct PdfFormClip {
    /// The form names invoked on the way, outermost first, ending with this form.
    pub form_path: Vec<String>,
    /// The box corners in page space.
    pub corners: [PdfPoint; 4],
    /// `sequence` of the first entity painted inside the form.
    pub first_sequence: u64,
    /// One past the `sequence` of the last entity painted inside the form.
    pub end_sequence: u64,
    /// The `paint_order` of the first text run or image painted inside the form (issue #1742). A
    /// run or image was painted inside it when its `paint_order` is in
    /// `first_paint_order..end_paint_order`; `sequence` cannot say, as it only counts paths.
    pub first_paint_order: u64,
    /// One past the `paint_order` of the last text run or image painted inside the form.
    pub end_paint_order: u64,
}

/// One painted or clipped path.
#[derive(Debug, Clone, PartialEq)]
pub struct PdfPathEntity {
    /// The path, in page space.
    pub segments: Vec<PdfPathSegment>,
    /// What painting was asked for. Both parts are empty for `n`.
    pub paint: PdfPaintIntent,
    /// The rule of a `W` or `W*` that applied to this path.
    pub clip: Option<PdfFillRule>,
    /// The fill colour in force when the path was painted, as sRGB (issue #1544). Black until a
    /// colour operator sets it; a pattern or a colour space this does not know leaves it alone.
    pub fill_colour: [u8; 3],
    /// The stroke colour in force when the path was painted, as sRGB (issue #1578). Black until
    /// a stroke colour operator (`G RG K SC SCN`) sets it.
    pub stroke_colour: [u8; 3],
    /// The fill alpha (`ca` in a graphics state) as a byte, 255 when none was set.
    pub fill_alpha: u8,
    /// The stroke alpha (`CA` in a graphics state) as a byte, 255 when none was set.
    pub stroke_alpha: u8,
    /// The scale of the CTM the path was painted under, the square root of the absolute
    /// determinant, in page points per user unit. A stroke width in user units times this is the
    /// width on the page.
    pub ctm_scale: f64,
    /// The ratio of the larger to the smaller singular value of the CTM, 1 for a similarity.
    /// A width is only one number when this is near 1.
    pub ctm_anisotropy: f64,
    /// The pattern a fill is painted with when the fill colour is a pattern (issue #1578): a
    /// shading pattern this reads. `None` for a flat colour and for a pattern this does not read
    /// (the flat `fill_colour` is then the best this knows).
    pub fill_pattern: Option<PdfFillPattern>,
    /// Whether the fill selects a pattern this reader does not read: a function or mesh shading,
    /// a tiling cell with more than paths in it, a pattern that is missing or over a table cap.
    /// `fill_pattern` is `None` then, and `fill_colour` is whatever colour was in force, not what
    /// the page paints (issue #1742).
    pub pattern_unread: bool,
    /// The `sequence` of every clip-defining entity in force when this path was painted,
    /// outermost first. A path's own `W` takes effect after it is painted, so it is not in
    /// its own list. Scoped by `q`/`Q` and by Form XObject boundaries (N5.3).
    pub active_clips: Vec<u64>,
    /// Whether a soft mask (`/SMask` set through `gs`) was in the graphics state. The mask is
    /// recorded, not evaluated (N5.3).
    pub soft_masked: bool,
    /// Whether a glyph-outline clip (text render mode 4 to 7, applied at `ET`) was in the
    /// graphics state. The outline is not computed (issue #1380).
    pub text_clipped: bool,
    /// `w` and `d` as they stood when the path was painted (N5.4). Recorded, not interpreted.
    pub stroke_params: PdfStrokeParams,
    /// Where it came from.
    pub provenance: PdfProvenance,
}

/// One page's paths.
#[derive(Debug, Clone, PartialEq)]
pub struct PdfVectorPage {
    /// The 1-based page number.
    pub page: usize,
    /// Displayed width after `/Rotate`, in points.
    pub width: f64,
    /// Displayed height after `/Rotate`, in points.
    pub height: f64,
    /// `/Rotate` in degrees, 0, 90, 180 or 270.
    pub rotation_degrees: i64,
    /// The entities in content-stream order, forms expanded in place.
    pub entities: Vec<PdfPathEntity>,
    /// The `/BBox` of every Form XObject invoked, in invocation order (issue #1380).
    pub form_clips: Vec<PdfFormClip>,
    /// `Q` operators that had no matching `q`, which are ignored.
    pub unbalanced_restores: u32,
    /// How many colour operators (`g G rg RG k K cs CS sc SC scn SCN`) ran, by operator, in
    /// operator order. Counted for the monochrome report (N5.4), never interpreted.
    pub colour_operators: std::collections::BTreeMap<String, u64>,
    /// Text-showing operators seen and omitted, by operator and font outcome (N5.5).
    pub text: TextReport,
    /// `sh` operators seen, counted and not interpreted (N5.6).
    pub shading_paints: u32,
    /// Colour operators (`scn`, `SCN`) that selected a named pattern, counted and not
    /// interpreted (N5.6).
    pub pattern_selections: u32,
    /// Images painted, in content-stream order, forms expanded in place (issue #1328).
    pub images: Vec<PdfImagePlacement>,
    /// Text shown in a fill render mode, in content-stream order (issue #1578).
    pub texts: Vec<PdfTextRun>,
    /// The page's `/VP` viewports, in array order (issue #1547).
    pub viewports: Vec<PdfViewport>,
    /// `/UserUnit`, the size of one user space unit in points: 1 unless the page says otherwise.
    pub user_unit: f64,
    /// The page's `/LGIDict` georeferences, the form GeoPDF had before ISO 32000-2 (issue #1548).
    pub lgidicts: Vec<PdfLgiDict>,
    /// The axial and radial shadings the page paints, from `sh` and from shading patterns, with
    /// their functions sampled to stops (issue #1578). [`PdfPathEntity::fill_pattern`] and
    /// [`PdfShadingPaint::shading`] index this.
    pub shadings: Vec<PdfShading>,
    /// Every `sh` that painted one of `shadings`, in content-stream order.
    pub shading_ops: Vec<PdfShadingPaint>,
    /// Shadings, by `sh` or by pattern, that are not axial or radial or whose function or colour
    /// space this does not read, so they have no entry in `shadings`.
    pub shadings_not_sampled: u32,
    /// The tiling patterns the page fills with, their cells read as paths (issue #1578).
    /// [`PdfPathEntity::fill_pattern`] indexes this.
    pub tilings: Vec<PdfTiling>,
    /// Tiling patterns selected for a fill whose cell this does not read (text, images, shadings
    /// or too many paths in the cell), so they have no entry in `tilings`.
    pub tilings_not_read: u32,
}

/// One `/LGIDict` of a page (issue #1548): a map from the page into a projection, and the
/// projection as the dictionary names it. Nothing here interprets the projection.
#[derive(Debug, Clone, PartialEq)]
pub struct PdfLgiDict {
    /// `/CTM` composed with the page's own map, so it takes page space (box origin removed and
    /// `/Rotate` applied, like the paths) into the projection, in PVec's `[a b c d tx ty]` order:
    /// `x' = a x + b y + tx`, `y' = c x + d y + ty`.
    pub affine: [f64; 6],
    /// `/Projection /ProjectionType`, such as `UT` for UTM. Empty when there is none.
    pub projection_type: String,
    /// `/Projection /Datum` when it is a code (`WGE`); absent when it is missing or a dictionary.
    pub datum: Option<String>,
    /// `/Projection /Zone`.
    pub zone: Option<i64>,
    /// `/Projection /Hemisphere`, `N` or `S`.
    pub hemisphere: Option<String>,
}

/// One `/VP` viewport of a page (issue #1547): a box on the page that says what its contents
/// measure.
#[derive(Debug, Clone, PartialEq)]
pub struct PdfViewport {
    /// `/BBox` in page space (box origin removed and `/Rotate` applied, like the path
    /// coordinates), as `[min x, min y, max x, max y]`.
    pub bbox: [f64; 4],
    /// `/Name`, when it is a text string.
    pub name: Option<String>,
    /// `/Measure`, when there is one.
    pub measure: Option<PdfMeasure>,
}

/// A viewport's `/Measure` dictionary (ISO 32000-2, 12.9).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum PdfMeasure {
    /// `/Subtype /RL`: a rectilinear measure, which is how a sheet states its plan scale.
    Rl {
        /// `/R`, the ratio as the sheet prints it (`1 in = 10 ft`).
        ratio: String,
        /// The first number format of `/X`.
        x: Option<PdfNumberFormat>,
        /// The first number format of `/Y`, when the y axis has its own.
        y: Option<PdfNumberFormat>,
    },
    /// `/Subtype /GEO`: a geospatial measure.
    Geo {
        /// `/LPTS` (else `/Bounds`, else the unit square's corners) mapped through `/BBox` into page
        /// space, one per geographic point.
        local: Vec<PdfPoint>,
        /// `/GPTS` as written: (latitude, longitude) pairs, in degrees.
        geographic: Vec<[f64; 2]>,
        /// `/GCS`.
        gcs: PdfGcs,
    },
    /// A measure this reader does not take: another subtype, or one it could not read.
    Unread {
        /// `/Subtype` as written, empty when there is none.
        subtype: String,
        /// Why it was not read.
        detail: String,
    },
}

/// The first `/NumberFormat` of an `/RL` axis: one user space unit is `factor` of `unit`.
#[derive(Debug, Clone, PartialEq)]
pub struct PdfNumberFormat {
    /// `/U`, the unit's label as written (`ft`, `m`).
    pub unit: String,
    /// `/C`, the conversion factor from user space units.
    pub factor: f64,
}

/// A GEO measure's `/GCS`. The CRS's identity, never interpreted here.
#[derive(Debug, Clone, PartialEq)]
pub struct PdfGcs {
    /// `/Type /PROJCS`. A projected GCS still has its `/GPTS` in latitude and longitude, of its
    /// geographic base.
    pub projected: bool,
    /// `/EPSG`, when present.
    pub epsg: Option<i64>,
    /// `/WKT`, when present.
    pub wkt: Option<String>,
}

/// One image painted by the page: an image XObject invoked with `Do`, or an inline image
/// (`BI ... ID ... EI`). Counted with its placement (issue #1328, R2.4) and described well enough
/// for the bake (issue #1332, RL2.1): the dictionary entries the bake rules read, the clips and
/// the soft-mask flag in force, and where it came from.
///
/// The image is the unit square of image space, so [`ctm`](Self::ctm) is the whole map from that
/// square into page space. The encoded pixels are kept privately for
/// [`bake_page_images`](super::pdf_image::bake_page_images), bounded by
/// [`PdfVectorLimits::max_images`] and [`PdfVectorLimits::max_image_bytes`].
#[derive(Debug, Clone, PartialEq)]
pub struct PdfImagePlacement {
    /// The resource name an image XObject was invoked by, or `None` for an inline image.
    pub name: Option<String>,
    /// `[a b c d e f]` in PDF's row-vector convention, page space (box origin removed and
    /// `/Rotate` applied, like the path coordinates).
    pub ctm: [f64; 6],
    /// `/Width`, when it is a positive integer that fits.
    pub width: Option<u32>,
    /// `/Height`, when it is a positive integer that fits.
    pub height: Option<u32>,
    /// `/BitsPerComponent` (1 for an image mask), when present.
    pub bits_per_component: Option<u32>,
    /// The colour space family as written: `DeviceRGB`, `Indexed`, `ICCBased`, `Separation` and
    /// so on. `None` for an image mask or when the entry is missing.
    pub colour_space: Option<String>,
    /// `/Decode`, as written.
    pub decode: Option<Vec<f64>>,
    /// `/ImageMask true`.
    pub image_mask: bool,
    /// The image has an `/SMask` entry (the image key, not the graphics-state kind).
    pub smask: bool,
    /// The names of the stream filters, in order.
    pub filters: Vec<String>,
    /// The `sequence` of every clip-defining entity in force, outermost first (see
    /// [`PdfPathEntity::active_clips`]).
    pub active_clips: Vec<u64>,
    /// Whether a graphics-state soft mask was in force.
    pub soft_masked: bool,
    /// The fill colour in force as sRGB, for an image mask.
    pub fill_colour: [u8; 3],
    /// Where it came from. `operator` is `Do` or `BI`, and `sequence` is the number of entities
    /// painted before the image, so an image painted first has sequence 0 and one painted after
    /// `n` paths has sequence `n`.
    pub provenance: PdfProvenance,
    /// The number of text runs and images painted before this one: its place in the one order
    /// that [`PdfTextRun::paint_order`](super::PdfTextRun::paint_order) shares (issue #1742).
    /// `provenance.sequence` places both among the paths.
    pub paint_order: u64,
    /// The encoded size and the cap, when the stream was over
    /// [`PdfVectorLimits::max_image_stream_bytes`] and its bytes were not kept.
    pub(crate) stream_over_cap: Option<(u64, u64)>,
    /// The encoded image, with its dictionary resolved one level deep.
    pub(crate) raw: Option<RawImage>,
}

/// An image stream as the bake reads it: the dictionary with the references that matter
/// (`/ColorSpace`, `/SMask`, `/Decode` arrays) followed, and the encoded bytes.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RawImage {
    pub(crate) dict: Dictionary,
    pub(crate) content: Vec<u8>,
}

impl RawImage {
    /// The bytes held: the stream, its soft mask and an `Indexed` lookup.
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

/// Inline image keys and values spelt out (PDF 32000-1 table 93 and 94).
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

/// How deep a reference chain in an image dictionary is followed.
const IMAGE_REF_DEPTH: u32 = 6;

/// An image stream as the bake reads it: abbreviations spelt out for an inline image, and the
/// references the bake needs followed (`/ColorSpace` and what is in it, `/SMask`, `/Decode`).
/// An ICC profile's bytes are dropped (only its `/N` is read), an `Indexed` lookup stream becomes
/// a string, and a reference that does not resolve is left out.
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
                            // The lookup of an Indexed space is its bytes, as a string.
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
        // The image's own data and its soft mask are what the bake needs; the rest of the
        // XObject (metadata, thumbnails, optional content) is left behind.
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

/// Why an extraction failed.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum PdfVectorError {
    /// The file is missing, unreadable or not a PDF.
    #[error("PDF read error: {0}")]
    Read(String),
    /// The page number is outside the document.
    #[error("page {page} is out of range (document has {total})")]
    PageOutOfRange {
        /// The requested page.
        page: usize,
        /// Pages in the document.
        total: usize,
    },
    /// The document is encrypted, and this adapter reads no encrypted streams.
    #[error("the PDF is encrypted")]
    Encrypted,
    /// `/Rotate` is not a multiple of 90.
    #[error("unsupported /Rotate {0}")]
    UnsupportedRotation(i64),
    /// A content stream did not tokenize, or an operator was malformed. The page
    /// is not empty, it is unreadable.
    #[error("page {page}: content stream error: {detail}")]
    ContentStream {
        /// The page.
        page: usize,
        /// What went wrong.
        detail: String,
    },
    /// Form XObjects nested deeper than `max_form_depth`.
    #[error("form XObject depth limit max_form_depth={limit} exceeded at depth {observed}")]
    FormDepthExceeded {
        /// The configured limit.
        limit: u32,
        /// The depth reached.
        observed: u32,
    },
    /// More operations than `max_operations`.
    #[error("operation limit max_operations={limit} exceeded ({observed} operations)")]
    OperationLimitExceeded {
        /// The configured limit.
        limit: u64,
        /// The count reached.
        observed: u64,
    },
    /// `q` nested deeper than `max_graphics_stack`.
    #[error("graphics state stack limit max_graphics_stack={limit} exceeded at depth {observed}")]
    GraphicsStackExceeded {
        /// The configured limit.
        limit: usize,
        /// The depth reached.
        observed: usize,
    },
    /// More entities than `max_entities`.
    #[error("entity limit max_entities={limit} exceeded")]
    EntityLimitExceeded {
        /// The configured limit.
        limit: usize,
    },
    /// More decoded content-stream bytes than `max_content_bytes`, or an object or cross
    /// reference stream past the limit every load keeps to.
    #[error("content stream limit max_content_bytes={limit} exceeded ({observed} bytes)")]
    ContentBytesExceeded {
        /// The configured limit.
        limit: u64,
        /// The count reached when decoding stopped.
        observed: u64,
    },
    /// One path with more segments than `max_segments_per_path`.
    #[error("path segment limit max_segments_per_path={limit} exceeded ({observed} segments)")]
    PathSegmentsExceeded {
        /// The configured limit.
        limit: usize,
        /// The count reached.
        observed: usize,
    },
    /// More images than `max_images` on the page (issue #1332).
    #[error("image limit max_images={limit} exceeded")]
    ImageLimitExceeded {
        /// The configured limit.
        limit: usize,
    },
    /// More encoded image bytes than `max_image_bytes` (issue #1332).
    #[error("image data limit max_image_bytes={limit} exceeded ({observed} bytes)")]
    ImageBytesExceeded {
        /// The configured limit.
        limit: u64,
        /// The count reached.
        observed: u64,
    },
    /// A font's side data is past a bound: the decoded `/ToUnicode` and `/CIDToGIDMap` bytes over
    /// `max_font_bytes`, a CMap with too many entries, a `/W` array with too many widths or a
    /// `/CIDToGIDMap` with more than 65 536 glyphs (issue #1687).
    #[error("font limit on {what} exceeded: limit {limit}, observed {observed}")]
    FontLimitExceeded {
        /// Which bound: `font bytes`, `cmap entries`, `cid widths` or `glyphs`.
        what: &'static str,
        /// The bound.
        limit: u64,
        /// The count reached when reading stopped.
        observed: u64,
    },
    /// A `/Resources` lookup came back to an object it had already visited.
    #[error("/Resources reference cycle through object {object}")]
    ResourceCycle {
        /// The object number met twice.
        object: u32,
    },
    /// The page box has no usable extent.
    #[error("page {page}: unusable page box: {detail}")]
    InvalidPageBox {
        /// The page.
        page: usize,
        /// What is wrong with it.
        detail: String,
    },
}

/// Read the paths of one page of a PDF file. `page` is 1-based.
///
/// # Errors
///
/// See [`PdfVectorError`].
pub fn extract_page_paths(
    path: &Path,
    page: usize,
    limits: &PdfVectorLimits,
) -> Result<PdfVectorPage, PdfVectorError> {
    let bytes = std::fs::read(path).map_err(|e| PdfVectorError::Read(e.to_string()))?;
    extract_page_paths_from_bytes(&bytes, page, limits)
}

/// Read the paths of one page of a PDF held in memory. `page` is 1-based.
///
/// # Errors
///
/// See [`PdfVectorError`].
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
    // No /MediaBox at all: the spec's default, US Letter.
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
    };
    let resources = inherited_resources(&doc, page_id)?;
    run.stream(&ops, resources, base, 0)?;

    /// The page's `/LGIDict` (a dictionary or an array of them, at most 64), each `/CTM` (numbers
    /// or, as LGIDict writes them, numeric strings) composed after the inverse of `base` so it
    /// takes page space. A dictionary with no usable `/CTM` is skipped.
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
        // The page map is a box shift and a quarter turn, so it always has an inverse.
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

    /// The `/VP` array of a page (issue #1547), at most 64 viewports, each `/BBox` mapped by `base`
    /// into page space. A viewport with no usable `/BBox` is skipped; a measure that cannot be read is
    /// kept as [`PdfMeasure::Unread`], so the report can say so.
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

/// `[a b c d e f]` in PDF's row-vector convention: `x' = a x + c y + e`,
/// `y' = b x + d y + f`.
#[derive(Debug, Clone, Copy)]
struct Matrix([f64; 6]);

impl Matrix {
    const IDENTITY: Self = Self([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);

    fn translate(x: f64, y: f64) -> Self {
        Self([1.0, 0.0, 0.0, 1.0, x, y])
    }

    /// `self` applied first, then `next`.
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

/// `/Rotate` as an explicit matrix over a `w` by `h` page-relative box, so the
/// result has the displayed page's lower-left as origin and y still up. The
/// rotation is clockwise, as `/Rotate` is.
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

/// The text of one content stream, decoded when it has a filter and as stored when it
/// has none. `used` is the running total for the page, and decoding stops as soon as
/// it would pass `limits.max_content_bytes`, so a stream that inflates to gigabytes is
/// never held. A filter that fails is an error, not a fall back to the raw bytes.
///
/// Only `FlateDecode` is decoded here, either alone or as the last stage after
/// `ASCIIHexDecode`/`ASCII85Decode`. Hex halves its text, but ASCII85 can grow up to four times
/// through `z`, so the last ASCII stage is bounded by what is left of the page's content budget
/// (hex stops writing at it, ASCII85 is checked once it has produced its bytes). Another filter
/// would be an expansion this function cannot bound, so it is refused, not guessed at.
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
        // `/DecodeParms` follows the filter chain by position. A `null`, a missing entry or an
        // empty dictionary is no parameters, and only the Flate stage may carry any, which is a
        // `/Predictor`. What cannot be read exactly (an indirect entry, a parameter on an ASCII
        // stage, `/DP`) is refused, never skipped, because skipping would decode wrong bytes.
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
        // The ASCII stages run one at a time through the reader the images use (lopdf 0.36 has no
        // ASCIIHexDecode). Hex halves the text, but ASCII85 grows up to four times through `z`, so
        // the last stage is held to the room the page has left, and hex stops writing when it is
        // reached. A stage that feeds another one is at most four times the stored bytes (the
        // input is already held), and the Flate stage after it is bounded by `take` below.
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

/// The page's `/Contents` as one logical stream. A page's streams are separate
/// token runs, so they are joined with whitespace, never end to end.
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

/// `lopdf`'s decoder reads what it can and drops the rest, so an unterminated
/// string or array comes back as a shorter, valid-looking operation list. This
/// pass checks the lexical structure first, so a stream that does not tokenize
/// is an error and not a page with fewer paths.
///
/// The same pass counts operators and tracks `q` depth, so a stream that would trip
/// `max_operations` or `max_graphics_stack` is refused before `Content::decode` builds
/// an operation list for it, and what is held while refusing does not grow with the
/// stream. `ops_used` and `depth_base` are what the run has already spent on the page
/// and how deep the graphics stack already is where this stream starts.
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
                        // Binary data up to a whitespace-delimited `EI`.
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

/// Why the lexical pass refused a stream.
enum Scan {
    Lex(String),
    Operations(u64),
    Stack(usize),
}

fn is_number_start(b: u8) -> bool {
    b.is_ascii_digit() || matches!(b, b'+' | b'-' | b'.')
}

/// A PDF number is `[+-]digits[.digits]`. `lopdf` drops what it cannot parse and
/// carries on, so a malformed or out-of-range literal would otherwise read as a
/// shorter, valid-looking page.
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

/// A bare token that is an operand and not an operator.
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

/// Follow a chain of indirect references to the dictionary it ends at. A chain that
/// meets an object twice, or runs past 64 links, is a cycle.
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
                // `objects.get`, not `get_object`: the latter chases references itself and
                // reports a loop as "not found", which would read as "no resources".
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

/// `/Resources` of a page, inherited through `/Parent`. A `/Parent` chain that comes
/// back to a page-tree node it has already visited is a cycle, not "no resources".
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
    /// Decoded content bytes spent so far, for `max_content_bytes`.
    content_bytes: u64,
    out: Vec<PdfPathEntity>,
    operations: u64,
    unbalanced: u32,
    shadings: u32,
    patterns: u32,
    images: Vec<PdfImagePlacement>,
    form_path: Vec<String>,
    /// Saved graphics states. Shared across forms so the bound covers the whole expansion.
    stack: Vec<Saved>,
    /// Sequences of the clip paths in force, outermost first.
    clips: Vec<u64>,
    /// A non-`None` `/SMask` is in force.
    soft_mask: bool,
    /// A glyph-outline clip is in force (issue #1380).
    text_clip: bool,
    /// The text render mode (`Tr`) in force.
    render_mode: i64,
    /// Text was shown in a clipping render mode since `BT`; the clip applies at `ET`.
    text_clip_pending: bool,
    /// The `/BBox` of every form invoked so far.
    form_clips: Vec<PdfFormClip>,
    /// `w` and `d` in force.
    stroke: PdfStrokeParams,
    colour_operators: std::collections::BTreeMap<String, u64>,
    /// Text omitted so far (N5.5).
    text: TextReport,
    /// The text state, and the runs it has shown.
    tracker: TextTracker,
    /// The font the last `Tf` named, part of the graphics state.
    font: TextFontOutcome,
    /// The fill colour in force as sRGB, for an image mask (issue #1332) and a path (issue #1544).
    fill: [u8; 3],
    /// The stroke colour in force, as sRGB.
    stroke_colour: [u8; 3],
    /// `ca` and `CA` as bytes.
    fill_alpha: u8,
    stroke_alpha: u8,
    /// The shading pattern the fill colour selects, if any (issue #1578).
    fill_pattern: Option<PdfFillPattern>,
    /// The fill colour selects a pattern that is not read (issue #1742).
    pattern_unread: bool,
    /// Pattern space to page space for the content stream running: the page's own map, or the
    /// form's at its invocation.
    pattern_base: Matrix,
    shading_defs: Vec<PdfShading>,
    shading_ops: Vec<PdfShadingPaint>,
    /// Shadings already read, by object and matrix, so a pattern used by many paths is one entry.
    shading_cache: std::collections::BTreeMap<(lopdf::ObjectId, [u64; 6]), Option<usize>>,
    shadings_not_sampled: u32,
    tiling_defs: Vec<PdfTiling>,
    /// Tilings already read, by object and matrix.
    tiling_cache: std::collections::BTreeMap<(lopdf::ObjectId, [u64; 6]), Option<usize>>,
    tilings_not_read: u32,
    /// Encoded image bytes kept so far, for `max_image_bytes`.
    image_bytes: u64,
    /// The document's optional content, `None` when it has no `/OCProperties`: then nothing is
    /// hidden and the page is read as it always was.
    oc: Option<OcModel>,
    /// Marked-content spans open right now that the default configuration hides (issue #1637).
    /// Their paint, images, shadings and text are dropped; their clips and state still apply.
    hidden: u32,
}

/// What `q` saves and `Q` restores.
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
    /// `Tc`, `Tw`, `Tz`, `TL`, `Tf` and `Ts`, which are part of the graphics state.
    text: TextParams,
}

/// The path being built by one stream, in page space, plus the user-space current
/// point and subpath start that `v`, `y` and `h` need.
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
        let mut path = PathState::default();
        // Whether each marked-content span this stream opened hides its content.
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
                },
            )?;
            if self.hidden > 0 {
                self.tracker.runs.truncate(runs_before);
            }
            match op.operator.as_str() {
                "BMC" => marks.push(false),
                "BDC" => {
                    // Whether this `BDC` opens an `/OC` span the default configuration hides.
                    let hide = match (op.operands.as_slice(), &self.oc) {
                        ([Object::Name(tag), Object::Name(prop)], Some(oc)) if tag == b"OC" => {
                            let doc = self.doc;
                            resources
                                .and_then(|r| r.get(b"Properties").ok())
                                .and_then(|p| as_dict(doc, p))
                                .and_then(|p| p.get(prop).ok())
                                .is_some_and(|target| !oc.shows(doc, target, PdfLayerMode::View))
                        }
                        _ => false,
                    };
                    self.hidden += u32::from(hide);
                    marks.push(hide);
                }
                "EMC" => {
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
                    // PDF 32000-1 8.5.2.2: the first control point is the current point.
                    let v = self.operands(op, 4)?;
                    let cur = self.need_point(&path, "v")?;
                    self.curve(&mut path, &ctm, cur, [v[0], v[1]], [v[2], v[3]]);
                }
                "y" => {
                    // The second control point is the end point.
                    let v = self.operands(op, 4)?;
                    self.need_point(&path, "y")?;
                    self.curve(&mut path, &ctm, [v[0], v[1]], [v[2], v[3]], [v[2], v[3]]);
                }
                "h" => {
                    self.operands(op, 0)?;
                    close(&mut path);
                }
                "re" => {
                    // PDF 32000-1 8.5.2.1: m, three l, h.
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
                // Text is omitted and counted (N5.5, docs/pvec-text-policy.md).
                "Tr" => self.render_mode = self.operands(op, 1)?[0] as i64,
                "ET" => {
                    // A clipping render mode takes effect when the text object ends.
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
                // Colour, marked content and the rest are other tasks'.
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
        // A stream that leaves `q` open does not leak into its caller, nor a span left open.
        self.stack.truncate(base);
        self.hidden -= marks.iter().filter(|h| **h).count() as u32;
        Ok(())
    }

    /// The place the next text run or image takes in the order the two share (issue #1742).
    /// Hidden ones are never kept, so they take none.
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
        // Hidden content paints nothing, but a clip it sets is kept as one that paints nothing.
        let hidden = self.hidden > 0;
        if hidden && state.clip.is_none() {
            return Ok(());
        }
        let (fill, stroke) = if hidden {
            (None, false)
        } else {
            (fill, stroke)
        };
        // An empty path under `W` is an empty clip region, which excludes everything after it
        // (PDF 32000-1 8.5.4). It is kept so the policy can say so. Painting an empty path with
        // no clip draws nothing.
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
        // Singular values of the linear part: their product is |det|, their sum of squares is the
        // squared Frobenius norm.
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

    /// `d`: the array is kept as written, so a negative entry reaches N5.4's refusal.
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

    /// `gs`: only `/SMask` is read here. A name or dictionary that is missing leaves the
    /// state as it was, as for any other entry this adapter does not interpret.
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

    /// Track the fill and stroke colours: the device operators set them, and a `cs`/`CS` or
    /// `sc`/`SC` with 1, 3 or 4 components is read as gray, RGB or CMYK. A pattern or a colour
    /// space this does not know leaves them alone. The upper case forms are the stroke.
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

    /// The index in `shading_defs` of the shading `object` names under `matrix`, reading it the
    /// first time. `None`, counted in `shadings_not_sampled`, when it is not one this reads.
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
        // PVec's gradient table holds 4,096.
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

    /// `sh`: the named shading, over the clip in force, in the CTM's space.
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

    /// `scn` with a pattern name: the shading or tiling pattern it selects, whose matrix maps
    /// pattern space to the page (or form) the stream runs in, never the CTM in force
    /// (PDF 32000-1 8.7.3.1).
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
        // A tiling pattern is a stream, a shading pattern a dictionary.
        if deref(doc, object).is_some_and(|o| o.as_stream().is_ok()) {
            let base = self.pattern_base;
            let key = match object {
                Object::Reference(id) => Some((*id, base.0.map(f64::to_bits))),
                _ => None,
            };
            let index = match key.and_then(|k| self.tiling_cache.get(&k)) {
                Some(hit) => *hit,
                None => {
                    // PVec's tiling table holds 1,024.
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

    /// Record one painted image with the entries the bake reads. The encoded bytes are kept,
    /// bounded by `max_images` and `max_image_bytes`.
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
        // One stream over its cap is refused alone by the bake, and its bytes are not kept.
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
            // Not found, or not a stream: nothing to expand, as a viewer would do.
            return Ok(());
        };
        // A form or image that is itself marked `/OC` and hidden is not run at all.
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
        // The form's own resources, else the invoker's (PDF 32000-1 7.8.3).
        let own = match xobj.dict.get(b"Resources") {
            Ok(r) => resolve_dict(doc, r)?,
            Err(_) => None,
        };
        self.form_path
            .push(String::from_utf8_lossy(name).into_owned());
        // A form runs as if inside `q`/`Q`: what it clips or masks ends with it.
        let (clips, soft_mask) = (self.clips.len(), self.soft_mask);
        let (text_clip, render_mode) = (self.text_clip, self.render_mode);
        let stroke = self.stroke.clone();
        let (fill_pattern, pattern_base) = (self.fill_pattern, self.pattern_base);
        let pattern_unread = self.pattern_unread;
        // The `/BBox` clips everything the form paints (PDF 32000-1 8.10.2).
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

/// A form's `/BBox` as `[x0, y0, x1, y1]` with the corners ordered, `None` when it is absent or
/// not four finite numbers.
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
