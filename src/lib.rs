#![cfg_attr(docsrs, feature(doc_cfg))]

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
pub(crate) mod pdf_guard;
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
#[cfg(feature = "serde")]
pub mod wire;

pub use analyze::{AnalyzeError, decode_analyze_file};
pub use arithmetic::{ArithmeticError, Comparand};
pub use avif::{AvifError, decode_avif};
pub use bands::BandError;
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
pub use encode_tiff::{
    decode_tiff_page, decode_tiff_page_with_limits, tiff_page_count, tiff_page_count_with_limits,
};
pub use engine::{
    BlankTileStrategy, EngineConfig, EngineError, EngineResult, StageDurations,
    generate_pyramid_region, is_blank_tile,
};
pub use engine_builder::{EngineBuilder, EngineKind, EngineSource, IntoEngineSource};
pub use error::OpError;
pub use exr::{ExrError, decode_exr};
pub use extract::{CompassDirection, Extend, ExtractError, SmartcropInteresting};
pub use fits::{FitsError, decode_fits};
pub use foreign_stubs::{
    MagickLoadOptions, decode_bytes_fail_on, decode_file_fail_on, decode_openslide, magickload,
    magickload_with,
};
pub use frames::{FrameDelay, LoopCount, PageLayout};
pub use freqfilt::FreqfiltError;
pub use geo::{GeoBounds, GeoCoord, GeoTransform, PixelCoord, PixelOrigin};
pub use gif::{GifError, decode_gif, decode_gif_with};
pub use histogram::HistogramError;
pub use imageio::{
    MetadataError, MetadataValue, SaveError, ThumbnailGeometry, parse_thumbnail_geometry, tokenize,
};
pub use jp2k::{Jp2kError, decode_jp2k};
pub use jxl::{JxlError, decode_jxl, decode_jxl_with};
pub use manifest::{
    ChecksumAlgo, Checksums, GenerationSettings, LevelMetadata, Manifest, ManifestBuilder,
    ManifestError, ManifestV1, SourceMetadata, SparsePolicy,
};
pub use mat::{MatError, decode_mat};
pub use matrix::MatrixError;
pub use morphology::{Direction, MorphologyError};
pub use mosaicing::{MergeDirection, MosaicError};
pub use nifti::{NiftiError, decode_nifti};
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
#[cfg(feature = "pvec-normalized")]
pub use pvec::{FidelityClass, NormalizeError, Normalized2DGeometry, ProvenanceHandle};
pub use pyramid_migrate::{
    MigrateError, MigrateOptions, MigrateReport, migrate_directory_to_pmtiles, migrate_to_pmtiles,
};
pub use pyramid_reader::{
    DirectoryPyramidReader, PmTilesPyramidReader, PyramidDescription, PyramidReadError,
    PyramidReader, StructuralSummary,
};
pub use radiance::{RadianceError, decode_radiance};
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
pub use verify::TileEvidence;
pub use webp::{decode_webp, decode_webp_with};
