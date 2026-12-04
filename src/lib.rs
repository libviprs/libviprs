#![cfg_attr(docsrs, feature(doc_cfg))]
//! # libviprs — High-performance tile pyramid generation
//!
//! libviprs converts large raster images and PDF documents into multi-resolution
//! tile pyramids suitable for Deep Zoom viewers, slippy-map UIs, and GIS applications.
//!
//! ## Core workflow
//!
//! 1. **Load** an image with [`decode_file`] / [`decode_bytes`], or extract from
//!    PDF with [`extract_page_image`] / [`render_page_pdfium`].
//! 2. **Plan** the pyramid with [`PyramidPlanner`] — choose tile size, overlap,
//!    and layout ([`Layout::DeepZoom`] or [`Layout::Xyz`]).
//! 3. **Run** the pipeline with [`EngineBuilder::new`]`(source, plan, sink)`,
//!    chaining setters (e.g. `.with_engine(...)`, `.with_observer(...)`,
//!    `.with_concurrency(...)`) and finishing with `.run()`. The `source` is
//!    anything implementing [`IntoEngineSource`] — a `&Raster` or any
//!    [`StripSource`] — and the sink is typically an [`FsSink`] (filesystem) or
//!    [`MemorySink`] (in-memory).
//! 4. **Select an engine** with [`EngineKind`]: `Auto` (default; picks based on
//!    source kind and memory budget), `Monolithic` (in-memory),
//!    `Streaming` (sequential strip), `MapReduce` (parallel strip), or
//!    `MapReduceHotCache` (parallel strip, tiles cached in RAM and flushed to
//!    the sink in one canonical-order batch at the end).
//! 5. **Observe progress** by passing an [`EngineObserver`] to
//!    `.with_observer(...)`; lifecycle, level, tile, and batch updates arrive as
//!    [`EngineEvent`] variants (see the [`observe`] module).
//! 6. **Configure** blank tile handling with [`BlankTileStrategy`] to either emit
//!    full tiles or write 1-byte placeholders for uniform-color regions.
//!
//! ## Feature flags
//!
//! - **`pdfium`** — enables [`render_page_pdfium`], [`render_page_pdfium_budgeted`],
//!   and [`PdfiumStripSource`] for full vector PDF rendering via the pdfium library.
//! - **`pdfium-static`** — implies `pdfium` and statically links libpdfium.
//! - **`object-store-sink`** — gates both halves of the injected-backend
//!   seam. Writing: the [`sink_object_store`] module ([`ObjectStoreSink`])
//!   against a user-injected [`ObjectStore`] backend. Reading: that same
//!   trait's `get_range` and `size` methods,
//!   [`ObjectStoreRangeReader`](pmtiles::ObjectStoreRangeReader) in
//!   [`pmtiles::range`], and
//!   [`PmTilesPyramidReader::try_from_object_store`](pyramid_reader::PmTilesPyramidReader::try_from_object_store).
//!   Neither half ships a transport; both take the caller's. The former name
//!   **`s3`** is retained as a deprecated alias
//!   (`s3 = ["object-store-sink"]`) that enables the same module; prefer
//!   `object-store-sink`, as the `s3` alias will be removed in a future release.
//! - **`tracing`** — emits structured spans and events via the `tracing` crate.
//! - **`packfile`** — gates [`PackfileSink`] for writing tiles into tar or zip
//!   archives.
//! - **`avif`** — gates the AV1 decode inside [`decode_avif`] (still images
//!   only). Without it the entry point still parses the container, checks the
//!   codec and applies all three decode limits, and refuses the decode itself.
//! - **`svg`** — gates the SVG rasteriser in [`svg`] and the real body of
//!   [`decode_svg`].
//! - **`jxl`** — gates the JPEG XL loader and lossless encoder: [`decode_jxl`],
//!   [`Raster::encode_jxl`], [`Raster::save_jxl`], the `.jxl` row in
//!   [`Raster::save`]'s extension route and the `"jxl"` row in
//!   [`Raster::encode_to_buffer`]'s format route.
//! - **`jbig2`** — decodes `JBIG2Decode` image streams of a PDF page in
//!   `pvec::pdf_image` through `hayro-jbig2`; implies `pvec-raster`. Do not enable it on
//!   untrusted PDFs yet: `hayro-jbig2` can still allocate several GB (6.4 GB
//!   in #1550) or never return (#1700) (measured on 0.3.1, and 0.4.0 fixes none; `LaurenzV/hayro`
//!   #1700, #1701, #1598, #1550 are open).
//! - **`jp2k`** — gates the JPEG 2000 loader and encoder: [`decode_jp2k`],
//!   [`Raster::encode_jp2k`] and [`Raster::save_jp2k`].
//! - **`dwg-acadsharp`** — experimental, off by default; acadrust is the default
//!   DWG provider. Gates [`cad::acadsharp`], the `acadsharp-rs` DWG
//!   provider behind [`cad::CadDecoder`] (`AcadSharpDecoder`). It needs no .NET
//!   at run time, since `acadsharp-rs` links a NativeAOT archive its own build
//!   script resolves; a build with no archive still compiles and
//!   `AcadSharpDecoder::new` answers a `Provider` error carrying `Unlinked`.
//!   The CAD-neutral [`cad`] core is not behind a feature.
//! - **`dwg-acadrust`** — gates `pvec::dwg_acadrust::AcadrustProvider`, the first
//!   DWG provider behind the replaceable `pvec::DwgProvider` traits, and
//!   `cad::acadrust::AcadrustDecoder`, the [`cad::CadDecoder`] over it that
//!   `vector::convert::default_decoder` returns. Pure Rust,
//!   nothing to install; `acadrust` is a git dependency pinned by revision, on our fork.
//!   On by default.
//! - **`pvec-normalized`** — gates `pvec::normalized`, `Normalized2DGeometry`, the thin
//!   adapter over PVec's public curve model (`pvec-geometry`, with the numeric policy
//!   under it). Pure Rust; both PVec crates are git dependencies pinned by revision.
//! - **`pvec-spline`** — gates `pvec::dwg_spline`, exact B-spline extraction from a
//!   provider's `RawGeometry::Spline`, validated against PVec's numeric policy
//!   (`pvec-numeric`). Needs no reader. Pure Rust; the PVec crate is a git dependency
//!   pinned by revision.
//! - **`pvec-raster`** — gates `raster_pvec::container`, which hands a raster pyramid's
//!   tiles (untouched) and placement to PVec's writer and reads them back through its
//!   reader (issue #1328). Pure Rust; the PVec facade is a git dependency pinned by
//!   revision.
//! - **`pvec-write`** — gates `pvec::writer`, the one funnel that writes normalized geometry into a
//!   PVec artifact through the facade's `PvecWriter`, and `pvec::publish`, the atomic publish of
//!   the artifact and its report (issue #1314). Pure Rust; the PVec facade is a git dependency
//!   pinned by revision.
//! - **`pvec-convert`** — gates `pvec_convert`, the conversion API: a DWG, a view profile and
//!   resource limits in, a published `.pvec` artifact and its conversion report out (issue
//!   #1048). Joins `pvec-write` and `dwg-acadrust`; acadrust is the default provider.
//! - **`pvec-raster-thumbnail`** — gates `pvec::thumbnail` and `PvecConversion::thumbnail`, which
//!   draw the converted sheet as an 8-bit RGB PNG into `PvecConversionOutput::thumbnail` (issue
//!   #1629). Joins `pvec-convert` and `svg`.
//! - **`serde`** — adds public `Serialize` / `Deserialize` derives to the wire
//!   and config types ([`PyramidPlan`], [`EngineConfig`], [`TileCoord`],
//!   [`Layout`], and the rest) so an out-of-process caller can rebuild a job
//!   from a JSON envelope. Adds no dependencies.
//! - **`test-util`** — exposes the crate's test-only sink doubles to dependent
//!   crates, chiefly the external `libviprs-tests` suite. Adds no
//!   dependencies.
//!
//! The four codec features all keep their entry points: with the feature off
//! each one still exists, still compiles and keeps its signature, and returns
//! a typed refusal, so a consumer compiles against either build.
//!
//! `tests/crate_doc_matches_the_crate.rs` holds this list against
//! `[features]` in `Cargo.toml`, because it drifted to five of twelve while
//! being the docs.rs front page (issue #950).
//!
//! ## Error handling and the dual API
//!
//! Image operations come in two forms, and this pairing is a deliberate design
//! choice rather than incidental duplication:
//!
//! - a **fallible** `try_*` method returning `Result<_, `*module*`Error>` —
//!   the primary form for production code, surfacing data-dependent failures
//!   (dimension / band-count mismatches, float input to an integer op,
//!   out-of-range indices) as typed errors; and
//! - a **panicking** short name (`add`, `sub`, `rem_const`, ...) that delegates
//!   to the `try_*` form and `expect`s the result — an ergonomic convenience
//!   for tests, examples, and call sites where the inputs are statically known
//!   to be valid. Each carries a `# Panics` section naming exactly what its
//!   fallible twin rejects.
//!
//! Operations that cannot fail on the value domain — the whole-image
//! reductions and the float-output `linear` / `div` family
//! ([`Raster::div_const`], [`Raster::linear`], [`Raster::linear_uchar`]),
//! which accept every input depth and always produce a representable result —
//! expose only the single infallible form.
//!
//! "Cannot fail on the value domain" is the exact claim, and it is narrower
//! than "cannot fail". These infallible forms still allocate a
//! dimension-sized output, and having no error channel they *panic* when the
//! allocator cannot satisfy that request — an oversized-raster failure driven
//! by the image dimensions, never by the sample values. Their `# Panics`
//! contract is therefore the same allocation panic the panicking twins carry;
//! only the value-domain path is guaranteed infallible.
//!
//! Each op module owns a typed error enum ([`ArithmeticError`], [`BandError`],
//! ...), which keeps a single-family caller's error surface tight. A caller
//! *composing* several families can funnel them all through the
//! `#[non_exhaustive]` crate-level [`OpError`] umbrella and lean on `?` without
//! bespoke mapping glue (see the [`error`] module).
//!
//! The umbrella's boundary is deliberate, not exhaustive: it carries a
//! `#[from]` conversion for each **in-memory pixel-transform** op-family error
//! (arithmetic, bands, colour, composite, convolution, conversion, create,
//! draw, extract, freqfilt, histogram, matrix, morphology, mosaicing, resample,
//! plus the core [`Raster`] error). The I/O, codec, and pipeline error families
//! (source / sink / save / metadata, encode, engine / planner / resume /
//! manifest) are intentionally **excluded** — they belong to different call
//! surfaces than the pixel-transform ops and are not funnelled here.
//!
//! ## Examples
//!
//! See the [libviprs-tests](https://github.com/libviprs/libviprs-tests) repository
//! for comprehensive integration tests, and
//! [libviprs-cli](https://github.com/libviprs/libviprs-cli) for a command-line
//! tool demonstrating every public API.
//!
//! **See also:** the [interactive CLI documentation](https://libviprs.org/cli/)
//! bundles every public knob into runnable examples.

pub mod analyze;
pub mod arithmetic;
pub mod avif;
pub mod bands;
pub mod cad;
pub mod cancel;
pub mod checksum;
pub mod codec;
pub mod colour;
pub mod composite;
pub mod connection;
pub mod conversion;
pub mod convolution;
pub mod create;
pub mod dedupe;
pub mod draw;
pub mod encode;
pub(crate) mod encode_jpeg;
pub mod encode_tiff;
pub mod engine;
pub mod engine_builder;
pub mod error;
pub mod exr;
pub mod extensions;
pub mod extract;
pub mod fits;
pub mod foreign_stubs;
pub mod frames;
pub mod freqfilt;
pub mod geo;
pub mod gif;
pub(crate) mod hex;
pub mod histogram;
pub mod imageio;
pub mod jp2k;
pub mod jxl;
pub(crate) mod level_walk;
#[cfg(loom)]
mod loom_checkpoint_dedupe;
#[cfg(loom)]
mod loom_tests;
pub mod manifest;
pub(crate) mod mapreduce_hot_cache;
pub mod mat;
pub mod matrix;
pub mod morphology;
pub mod mosaicing;
pub mod nifti;
pub mod observe;
pub mod pdf;
#[cfg(test)]
mod pdf_guard;
pub mod pixel;
pub mod planner;
pub mod pmtiles;
pub(crate) mod poison;
pub mod pvec;
#[cfg(feature = "pvec-convert")]
#[cfg_attr(docsrs, doc(cfg(feature = "pvec-convert")))]
pub mod pvec_convert;
pub mod pyramid_migrate;
pub mod pyramid_reader;
pub mod radiance;
pub mod raster;
pub(crate) mod raster_ops;
pub mod raster_pvec;
pub mod resample;
pub mod resize;
pub mod resume;
pub mod retry;
pub mod sink;
#[cfg(feature = "object-store-sink")]
#[cfg_attr(docsrs, doc(cfg(feature = "object-store-sink")))]
pub mod sink_object_store;
#[cfg(feature = "packfile")]
#[cfg_attr(docsrs, doc(cfg(feature = "packfile")))]
pub mod sink_packfile;
pub mod sink_pmtiles;
#[cfg(feature = "pvec-raster")]
#[cfg_attr(docsrs, doc(cfg(feature = "pvec-raster")))]
pub mod sink_pvec;
pub mod source;
pub mod storage;
pub mod stream_verify;
pub mod streaming;
pub mod streaming_mapreduce;
pub mod svg;
pub(crate) mod sync_queue;
pub mod textio;
pub mod uhdr;
pub mod vector;
pub mod verify;
pub mod webp;

// Curated crate-root surface: types and high-level entry points only.
// Leaf helpers, constants, and free functions stay behind their module path
// (e.g. `libviprs::resume::SCHEMA_VERSION`) so `use libviprs::*` does not
// flood callers with implementation detail.
pub use arithmetic::{ArithmeticError, Comparand};
pub use bands::BandError;
// The decoder contract and the primitive IR (issues #1029, #1108). The rule
// for this set is that it is closed under the signatures of its own members:
// a name is here if a root name's method takes it, returns it or yields it,
// because otherwise `PrimitiveSink` can be named from the root and not
// implemented, and `DecodeReport` can be named and not read. That is why
// `Primitive`, `PrimitiveKind`, `PrimitiveCounts`, `Diagnostic`,
// `DiagnosticCode`, `Severity`, `ViewKind`, `Extents` and `ItemHandle` are here.
//
// Closed upward rather than downward on purpose: the seven original names have
// shipped, so removing two of them would be a break, and none of the nine added
// collides with anything at the root. What stays behind `libviprs::cad::` is the
// eight primitive structs and their helpers (`Origin`, `Point3`, `Vector3`),
// because `Line`, `Text` and `Arc` are names a crate root has no business
// claiming: `draw::DrawOp::Line` and `std::sync::Arc` are both one glob import
// away. `tests/cad_1108_root_set_is_closed.rs` holds the rule.
pub use cad::{
    CadDecoder, CadDrawing, CadError, CadSource, CadView, DecodeReport, Diagnostic, DiagnosticCode,
    Extents, ItemHandle, Primitive, PrimitiveCounts, PrimitiveKind, PrimitiveSink, Severity,
    ViewKind,
};
pub use cancel::CancelToken;
pub use checksum::{ChecksumMode, VerifyError, VerifyReport};
pub use codec::{DecodeError, EncodeError, JpegSubsample, TiffCompression};
pub use colour::{ColourError, Intent, Pcs};
pub use composite::{CompositeError, CompositeMode};
pub use connection::{Source, Target, decode_source, encode_to_target};
pub use conversion::{
    Align, Angle, Angle45, ConversionError, Interpretation, JoinDirection, RasterCopyBuilder,
};
pub use convolution::{Combine, ConvolutionError, Kernel, Precision};
pub use create::{CreateError, SdfParams};
pub use dedupe::{DedupeDecision, DedupeIndex, DedupeStrategy, LinkResult};
pub use draw::{Circle, DrawError, DrawOp, Flood, Line, Mask, Paste, Rectangle, Smudge};
#[cfg(feature = "pvec-normalized")]
pub use pvec::{FidelityClass, NormalizeError, Normalized2DGeometry, ProvenanceHandle};
// The TIFF free functions are re-exported at the root (not just behind the
// module path) because the ported foreign cells call them unqualified
// (`tiff_page_count(...)`, `decode_tiff_page(...)`). The `_with_limits` twins
// come with them: they are the same two entry points with the resource
// ceilings passed in rather than defaulted, and splitting a pair across two
// import paths would only make the bounded form the harder one to reach. The
// `save_tiff` family and the `tiff_save` / `tiff_load` round-trip are inherent
// methods on `Raster` and travel with the already-exported `Raster` type.
pub use encode_tiff::{
    decode_tiff_page, decode_tiff_page_with_limits, tiff_page_count, tiff_page_count_with_limits,
};
pub use engine::{
    BlankTileStrategy, EngineConfig, EngineError, EngineResult, StageDurations,
    generate_pyramid_region, is_blank_tile,
};
pub use engine_builder::{EngineBuilder, EngineKind, EngineSource, IntoEngineSource};
pub use error::OpError;
pub use extract::{CompassDirection, Extend, ExtractError, SmartcropInteresting};
// The deferred foreign-format free functions and options are re-exported at
// the root because the ported foreign cell reaches them there
// (`use libviprs::{magickload, decode_openslide, ...}`), matching the imageio
// convention above. The deferred encoders and `dzsave_buffer` are inherent
// methods on `Raster`, so they need no re-export. `decode_svg` used to live
// here too; it moved to `crate::svg` when the SVG lane made it real
// (issue #502) and is re-exported from there, so the crate-root spelling is
// unchanged.
pub use foreign_stubs::{
    MagickLoadOptions, decode_bytes_fail_on, decode_file_fail_on, decode_openslide, magickload,
    magickload_with,
};
pub use frames::{FrameDelay, LoopCount, PageLayout};
pub use freqfilt::FreqfiltError;
pub use geo::{GeoBounds, GeoCoord, GeoTransform, PixelCoord, PixelOrigin};
pub use histogram::HistogramError;
// The imageio free functions are re-exported at the root (not just behind
// the module path) because the ported tests import them from the crate
// root (`use libviprs::{tokenize, parse_thumbnail_geometry, ...}`).
// `decode_svg` keeps its crate-root spelling because the ported foreign and
// connection cells import it from there (`use libviprs::{decode_svg, ...}`),
// the same reason the deferred foreign free functions are re-exported above.
// `SvgOptions` travels with it so a caller never has to name the module path
// just to build the argument.
pub use imageio::{
    MetadataError, MetadataValue, SaveError, ThumbnailGeometry, parse_thumbnail_geometry, tokenize,
};
pub use manifest::{
    ChecksumAlgo, Checksums, GenerationSettings, LevelMetadata, Manifest, ManifestBuilder,
    ManifestError, ManifestV1, SourceMetadata, SparsePolicy,
};
pub use matrix::MatrixError;
pub use morphology::{Direction, MorphologyError};
pub use mosaicing::{MergeDirection, MosaicError};
pub use observe::{
    CollectingObserver, EngineEvent, EngineObserver, FanOutObserver, MemoryTracker, WorkerId,
};
pub use pdf::{
    BackgroundColor, PageRotation, PageSizing, PdfError, PdfInfo, PdfPageInfo, extract_page_image,
    extract_page_image_dpi, extract_page_image_dpi_with, extract_page_image_with_background,
    extract_page_image_with_background_typed, extract_page_image_with_password, pdf_info,
    pdf_info_with_password,
};
#[cfg(feature = "pdfium")]
#[cfg_attr(docsrs, doc(cfg(feature = "pdfium")))]
pub use pdf::{
    BudgetRenderResult, render_page_pdfium, render_page_pdfium_budgeted,
    render_page_pdfium_budgeted_with, render_page_pdfium_with,
};
pub use pixel::PixelFormat;
pub use planner::{
    Layout, LevelPlan, PlannerError, PyramidPlan, PyramidPlanner, TileCoord, TileRect,
};
// `decode_radiance` is re-exported beside the error type because it is the
// format-specific decode entry point a caller reaches for when they already
// know the bytes are Radiance, exactly as `decode_tiff_page` is; the
// content-sniffing `decode_bytes` / `decode_file` reach it too.
pub use radiance::{RadianceError, decode_radiance};
// `decode_gif` is re-exported beside its error type for the same reason
// `decode_radiance` is: it is the direct entry point for a caller who
// already knows the bytes are a GIF and does not want to go through the
// sniff route.
// `decode_gif_with` joins them for the animated half (issue #572): it is
// `decode_gif` with vips's `page` and `n`, and a caller who wants every
// frame reaches for it by name rather than by option struct.
pub use gif::{GifError, decode_gif, decode_gif_with};
// `decode_avif` is re-exported beside its error type for the reason
// `decode_exr` is: it is the direct entry point for a caller who already
// knows the bytes are an AVIF. There is no encoder half to pair it with,
// and unlike EXR that is a scope decision rather than an upstream gap:
// `heifsave` exists and writes HEVC, which is exactly what this cannot do.
pub use avif::{AvifError, decode_avif};
// `decode_exr` is re-exported beside its error type for the same reason
// `decode_radiance` is: it is the direct entry point for a caller who
// already knows the bytes are an OpenEXR file. There is no encoder half
// to pair it with, because libvips has never shipped an EXR writer.
pub use exr::{ExrError, decode_exr};
// `decode_fits` is re-exported for the reason `decode_radiance` is: it is
// the direct entry point for a caller who already knows the bytes are FITS.
// The parser's own ceilings stay behind `libviprs::fits::` rather than
// crowding the crate root with three numeric constants.
pub use fits::{FitsError, decode_fits};
// `decode_nifti` is re-exported for the reason `decode_fits` is: it is the
// direct entry point for a caller who already knows the bytes are a `.nii`.
// There is no encoder half, and there is no libvips half either: the pinned
// build reports `NIfTI load/save with libnifti: false` (issue #510).
pub use nifti::{NiftiError, decode_nifti};
// `decode_mat` is re-exported for the reason `decode_nifti` is: it is the
// direct entry point for a caller who already knows the bytes are a MATLAB
// level 5 file. There is no encoder half, because libvips registers no
// `matsave` (issue #510).
pub use mat::{MatError, decode_mat};
// `decode_analyze_file` is re-exported rather than `decode_analyze`, because
// Analyze is a `.hdr` plus an `.img` and the path-taking half is the one a
// caller who already knows the format actually wants. The buffer-pair and
// filename-resolving halves stay behind `libviprs::analyze::` (issue #764).
pub use analyze::{AnalyzeError, decode_analyze_file};
pub use pyramid_migrate::{
    MigrateError, MigrateOptions, MigrateReport, migrate_directory_to_pmtiles, migrate_to_pmtiles,
};
pub use pyramid_reader::{
    DirectoryPyramidReader, PmTilesPyramidReader, PyramidDescription, PyramidReadError,
    PyramidReader, StructuralSummary,
};
pub use raster::{Raster, RasterError, RegionView};
pub use resample::{
    AffineOptions, Interpolator, ReduceKernel, ResampleError, ResizeOptions, ThumbnailError,
    thumbnail, thumbnail_crop,
};
pub use resume::{
    CompletedTileSet, JobCheckpoint, JobMetadata, ResumeError, ResumeMode, ResumePolicy,
};
pub use retry::{FailurePolicy, RetryPolicy, RetryingSink};
pub use sink::{
    BLANK_TILE_MARKER, CollectedTile, EmissionOrder, FsSink, MemorySink, SinkError, Tile,
    TileFormat, TileSink,
};
#[cfg(feature = "object-store-sink")]
#[cfg_attr(docsrs, doc(cfg(feature = "object-store-sink")))]
pub use sink_object_store::{
    DirectoryObjectStore, ObjectStore, ObjectStoreConfig, ObjectStoreSink,
};
#[cfg(feature = "packfile")]
#[cfg_attr(docsrs, doc(cfg(feature = "packfile")))]
pub use sink_packfile::{PackfileFormat, PackfileSink, PackfileSinkBuilder, ZipSink};
pub use sink_pmtiles::{PmTilesSink, PmTilesSinkBuilder};
pub use source::{
    DeclaredGeometry, ImageHeader, SourceError, clear_load_cache, decode_bytes, decode_file,
    decode_file_sequential, decode_file_with_options, decode_file_with_shrink,
    generate_test_raster, probe_bytes, probe_file, set_load_cache_max_bytes,
    set_load_cache_max_entries,
};
pub use storage::{PMTILES_EXTENSION, PyramidStorage};
pub use streaming::{
    BudgetPolicy, RasterStripSource, StreamingConfig, StripSource, compute_strip_height,
    estimate_streaming_memory,
};
#[cfg(feature = "pdfium")]
#[cfg_attr(docsrs, doc(cfg(feature = "pdfium")))]
pub use streaming::{PdfiumRenderMode, PdfiumStripSource, PdfiumStripSourceBuilder};
pub use streaming_mapreduce::{
    LocalWorkExecutor, MapReduceConfig, StripWorkUnit, WorkContext, WorkExecutor,
};
pub use svg::{SVG_SNIFF_BYTES, SvgOptions, decode_svg, decode_svg_with_limits, looks_like_svg};
// `TileEvidence` is re-exported at the root because it is the type of a field
// on `EngineResult`, which is re-exported here: a caller reading a result
// should not have to reach into a second module to name what it says. The
// verify entry points stay behind `libviprs::verify::`.
pub use verify::TileEvidence;
// `decode_webp` is re-exported for the reason `decode_radiance` is: it is
// the format-specific decode entry point a caller reaches for when they
// already know the bytes are WebP. `decode_webp_with` travels beside it the
// way `decode_svg_with_limits` travels beside `decode_svg`: same entry
// point, one more argument. The option types stay behind
// `libviprs::webp::` so the crate root does not gain a second `SaveOptions`
// or a second `LoadOptions`.
pub use webp::{decode_webp, decode_webp_with};
// `decode_jxl` is re-exported for the reason `decode_webp` and
// `decode_radiance` are: it is the format-specific decode entry point a
// caller reaches for when they already know the bytes are JPEG XL, and
// `JxlError` travels beside it the way `ExrError` and `FitsError` travel
// beside theirs, so a caller can name the type they are matching on. The
// option types stay behind `libviprs::jxl::` so the crate root does not
// gain a third `SaveOptions`.
pub use jp2k::{Jp2kError, decode_jp2k};
pub use jxl::{JxlError, decode_jxl, decode_jxl_with};
// The text/tabular decoders are inherent associated functions on `Raster`
// (`Raster::matrix_load`, `Raster::csv_load`, `Raster::ppm_load`), so the
// ported connection and foreign cells reach them through the crate-root
// `Raster` re-export above. Associated functions need no free-function
// re-export, so the crate root exposes only their encoder counterparts on
// `Raster` and the `textio` module path itself.
