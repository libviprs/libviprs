use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use thiserror::Error;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

mod calibration;
mod capability;
mod dwg_image;
mod fonts;
mod geodata;
mod georef;
mod hyperlink;
mod layouts;
mod manifest;
mod ole_preview;
mod pdf_hatch;
mod pdf_plot;
mod underlay;
mod underlay_paint;
pub use pdf_plot::{PdfPlot, PdfPlotOutput};
mod references;
pub use fonts::TextFace;
mod shapes;
pub use references::{MAX_NOTES, PlotReferences, ReferencedFile, SupportKind};
#[cfg(feature = "pvec-raster")]
mod pdf;
#[cfg(feature = "pdfium")]
mod pmtiles_plot;
mod xclip;
mod xref;
pub use crate::pvec::LayerOverride;
pub use crate::pvec::writer::recalibrate;
pub use calibration::{
    Calibration, CalibrationError, ControlPoint, CrsDefinition, CrsKind, DefinitionFormat,
    Georeference, GeoreferenceMethod, ScaleClaim, ScaleProvenance,
};
pub use capability::{CapabilityPolicy, ConversionProfile};
#[allow(deprecated)]
pub use georef::{
    GeoreferenceError, GeoreferenceHandoff, HandoffV1, SidecarImport, SourceBox, UnitRecord,
    georef_path, import_sidecar,
};
pub use layouts::{
    LayoutSetError, LayoutSetOutput, PaperSheet, PvecLayoutSet, SheetOutcome, SheetSkip,
    paper_sheets,
};
pub use manifest::{
    CadChoices, CadManifest, CadMode, CadText, LayerCounts, LayerStateNotFound, ManifestColour,
    ManifestFile, ManifestLayer, ManifestLayerState, ManifestLayout, ManifestMask,
    ManifestModelSpace, ManifestPaper, ManifestPlot, ManifestViewport, ManifestWarning, PlotsCount,
    PlotsVisibility, ResolvedLayer, StateLayer, TextSwitch, Visibility, VpRef, apply_choices,
    cad_manifest, check_layer_state, resolve_visibility,
};
#[cfg(feature = "pvec-raster")]
#[cfg_attr(docsrs, doc(cfg(feature = "pvec-raster")))]
pub use pdf::{PdfConversion, PdfConversionOutput, PdfConvertError};

#[derive(Debug, Clone, Copy)]
pub struct IdentityOptions<'a> {
    pub previous: Option<(&'a Path, &'a Path)>,
    pub id_map_out: Option<&'a Path>,
    pub embed: bool,
}

impl IdentityOptions<'_> {
    fn load_previous(&self) -> std::io::Result<Option<(Vec<u8>, Vec<u8>)>> {
        self.previous
            .map(|(artifact, map)| Ok((std::fs::read(artifact)?, std::fs::read(map)?)))
            .transpose()
    }
}
#[cfg(feature = "pdfium")]
pub use pmtiles_plot::{
    PmTilesPlot, PmTilesPlotError, PmTilesPlotOutput, PmTilesSheet, RasterLimits,
};

use crate::CancelToken;
use crate::cad::CadSource;
use crate::observe::{EngineEvent, EngineObserver};
use crate::pvec::annotation::{self, Body};
use crate::pvec::bounds::BoundsReport;
use crate::pvec::classify::{ElementClass, ElementRules};
use crate::pvec::components::{
    ComponentSource, ComponentsError, FillBody, PlacedPatternLine, StreamSelection, TextBody,
    annotation_streams, build_streams, paint_order_stream,
};
use crate::pvec::curve_clip::{CurveClip, CurveClipError, clip_curve};
use crate::pvec::diagnostics::{Diagnostic, DiagnosticCode};
use crate::pvec::dwg_acadrust::AcadrustProvider;
use crate::pvec::dwg_basic::{self, BasicError};
use crate::pvec::dwg_spline::{self, SplineError};
use crate::pvec::fidelity::{Basis, Classification, FidelityReport, ReasonCode, Tally, TallyError};
use crate::pvec::flatten::{
    BlockResolver, FlatEntity, FlattenBounds, FlattenError, LineageStore, SkipReason,
    SkippedInsert, UnplacedLeaf,
};
use crate::pvec::identity::{
    EntityKey, GEN_HATCH_LOOP, GEN_SEGMENT_SPLIT, GEN_TEXT_CARRIER, GEN_VIEWPORT_PIECE,
    GEN_WIDTH_OUTLINE, SCHEME_DWG_HANDLE, entity_key,
};
use crate::pvec::mapping::{kind_of, row_for};
use crate::pvec::normalized::NormalizeError;
use crate::pvec::ordering::key_cmp;
use crate::pvec::polyline_width::{self, Widths};
use crate::pvec::provenance::NoProvenance;
use crate::pvec::publish::{PublishError, StreamedPublishError, publish_streamed_with};
use crate::pvec::regions::{
    MAX_EDGES, RegionConfig, RoomLabel, WallEdge, derive_regions, semantic_stream,
};
use crate::pvec::report::{
    BoundsSplit, CapabilitySummary, ComponentsSummary, ConversionReport, EntityRow, RegionsSummary,
    ReportBuilder, ReportError, RowsDropped, SheetPlotSummary, SheetSummary, SheetViewport,
    UnresolvedXrefRow, ViewSummary, XrefSummary,
};
use crate::pvec::style::{
    DwgLineweight, LineStyleComponent, StrokeWidth, dwg_line_style, dwg_style_input,
};
#[cfg(feature = "pvec-raster-thumbnail")]
use crate::pvec::thumbnail::{INK_HIDDEN, INK_UNSET};
use crate::pvec::transform::{ComposedTransform, promote};
use crate::pvec::writer::{
    CapabilityId, KeyedInput, LeafConfig, OpenArtifact, SpillConfig, WriteConfig, WriteError,
    identity_summary, metres_per_unit, open_geometry, open_geometry_keyed, open_streamed,
};
use crate::pvec::{
    Annotation, AttachmentKind, DwgProvider, EntityId, EntityScope, EntityStyle, ExcludedEntity,
    FidelityClass, LayerStateRule, LayoutKind, Limit, LimitError, PolicyReason, ProvenanceStub,
    ProviderError, RawEntity, RawGeometry, RawVertex, SourceColour, SourceFact, SourceLimits,
    SourceLineweight, SourceUnit, SpaceSelection, TextAnchorV, UnderlayKind, ViewProfile,
    ViewProfileError, ViewportClip, ViewportClipping, ViewportEntity, ViewportFreezeRule,
    select_layout,
};
use crate::pvec::{LeafPaint, Normalized2DGeometry, ViewedEntity};
use crate::sync_queue::bounded;
use pvec_facade::unstable::SourceRevision;
use pvec_geometry::{Curve, Curve2d, CurveKind, Line, Point2, Polyline, Trimmed};
use sha2::{Digest, Sha256};

const BATCH: usize = 256;

const DEFAULT_QUEUE_CAPACITY: usize = 64;

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum PvecConvertError {
    #[error("the source could not be opened")]
    Open(#[source] ProviderError),
    #[error("the view profile could not be applied")]
    View(#[source] ViewProfileError),
    #[error("blocks could not be expanded")]
    Flatten(#[source] FlattenError),
    #[error("the drawing's unit is not known and none was given")]
    UnitRequired,
    #[error("the artifact could not be written")]
    Write(#[source] WriteError),
    #[error("PVec's writer refused every curve, so no artifact was written")]
    NothingStorable {
        report: Box<ConversionReport>,
        fidelity: Box<FidelityReport>,
    },
    #[error("the class counts do not add up")]
    Tally(#[source] TallyError),
    #[error("a component stream could not be built")]
    Components(#[source] ComponentsError),
    #[error("the report could not be built")]
    Report(#[source] ReportError),
    #[error("the artifact could not be published")]
    Publish(#[source] PublishError),
    #[error(
        "{source_class} (handle {handle:?}) needs the PVec capability {name} ({}), which is not allowed",
        capability.get()
    )]
    CapabilityNotAllowed {
        capability: CapabilityId,
        name: &'static str,
        source_class: String,
        handle: Option<u64>,
        layer: String,
        block_path: String,
    },
    #[error("a placed image could not be written")]
    Rasters(#[source] crate::raster_pvec::container::RasterWriteError),
    #[cfg(feature = "pvec-raster-thumbnail")]
    #[error("the thumbnail could not be drawn")]
    Thumbnail(#[source] crate::pvec::thumbnail::ThumbnailError),
    #[error("cancelled")]
    Cancelled,
    #[error("the deadline passed")]
    Deadline,
    #[error(
        "the {stage}{} needs about {observed} bytes, over the {ceiling} byte allocation limit",
        of_layout(.layout)
    )]
    AllocationBudget {
        stage: &'static str,
        layout: String,
        observed: u64,
        ceiling: u64,
    },
    #[error("a plot file was refused: {0}")]
    PlotFile(#[source] crate::cad::plot_files::PlotFileError),
    #[error("a page was refused: {reason}")]
    PageRefused { reason: &'static str },
}

fn of_layout(layout: &str) -> String {
    if layout.is_empty() {
        String::new()
    } else {
        format!(" of layout {layout}")
    }
}

enum Converted {
    Full(Box<PvecConversionOutput>),
    #[cfg(feature = "pvec-raster-thumbnail")]
    Thumbnail(Vec<u8>, crate::pvec::thumbnail::ThumbnailStats),
}

impl Converted {
    fn full(self) -> PvecConversionOutput {
        match self {
            Converted::Full(output) => *output,
            #[cfg(feature = "pvec-raster-thumbnail")]
            Converted::Thumbnail(..) => {
                unreachable!("only a thumbnail-only conversion returns one")
            }
        }
    }
}

#[derive(Debug)]
pub struct PvecConversionOutput {
    pub artifact: PathBuf,
    pub report: ConversionReport,
    pub fidelity: FidelityReport,
    pub written: u64,
    pub peak_queue_depth: u32,
    pub hatch_patterns: BTreeMap<u32, Vec<PlacedPatternLine>>,
    pub text_faces: BTreeMap<u32, TextFace>,
    pub hatch_backgrounds: std::collections::BTreeSet<u32>,
    pub links: Vec<EntityLink>,
    pub notes: Vec<String>,
    pub id_map: Option<Vec<u8>>,
    #[cfg(feature = "pvec-raster-thumbnail")]
    pub thumbnail: Option<Vec<u8>>,
    #[cfg(feature = "pvec-raster-thumbnail")]
    pub thumbnail_stats: Option<crate::pvec::thumbnail::ThumbnailStats>,
}

pub struct PvecConversion<'a> {
    source: CadSource<'a>,
    dest: &'a Path,
    view_profile: ViewProfile,
    unit: Option<SourceUnit>,
    leaves: Option<LeafConfig>,
    producer_version: Option<&'static str>,
    spill: Option<SpillConfig>,
    cancel: CancelToken,
    gate: Gate,
    calibration: Option<Calibration>,
    observer: Option<Arc<dyn EngineObserver>>,
    queue_capacity: usize,
    components: StreamSelection,
    regions: Option<RegionConfig>,
    texts: bool,
    fills: bool,
    element_rules: Option<ElementRules>,
    plot_style: Option<acadrust::plot_style::PlotStyleTable>,
    plot_settings: PlotSettings,
    deadline: Option<std::time::Duration>,
    empty_sheet_ok: bool,
    plot_mode: bool,
    keep_rows: bool,
    monochrome: bool,
    model_cache: Option<Arc<Mutex<Option<Arc<ModelPass>>>>>,
    carried: u64,
    #[cfg(feature = "pvec-raster-thumbnail")]
    thumbnail_width: Option<u32>,
    #[cfg(feature = "pvec-raster-thumbnail")]
    thumbnail_style: crate::thumbnail::ThumbnailStyle,
    #[cfg(feature = "pvec-raster-thumbnail")]
    thumbnail_supersample: u32,
    #[cfg(feature = "pvec-raster-thumbnail")]
    thumbnail_only: bool,
    xrefs: Vec<(String, CadSource<'a>)>,
    xrefs_dir: Option<PathBuf>,
    xref_note: Arc<Mutex<xref::XrefNote>>,
    images: Option<PathBuf>,
    fonts: Option<PathBuf>,
    underlays: Option<PathBuf>,
    arc_sides: bool,
    ole_previews: bool,
    hyperlinks: bool,
    revision: Option<SourceRevision>,
    identity: Option<Option<(Vec<u8>, Vec<u8>)>>,
    identity_embed: bool,
    id_map_out: Option<PathBuf>,
    identity_seed: Option<[u8; 32]>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct PlotSettings {
    pub area: PlotArea,
    pub paper_mm: Option<[f64; 2]>,
    pub orientation: Option<Orientation>,
    pub fit_to_paper: bool,
    pub scale: Option<PlotScale>,
    pub offset_mm: Option<[f64; 2]>,
    pub center: bool,
    pub print_lineweights: Option<bool>,
    pub paperspace_last: Option<bool>,
    pub device: Option<crate::cad::plot_files::PlotDevice>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlotScale {
    pub paper: f64,
    pub paper_unit: SourceUnit,
    pub drawing: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Orientation {
    Portrait,
    Landscape,
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[non_exhaustive]
pub enum PlotArea {
    #[default]
    Layout,
    Extents,
    Window([f64; 4]),
}

impl<'a> PvecConversion<'a> {
    #[must_use]
    pub fn new(source: CadSource<'a>, dest: &'a Path) -> Self {
        Self {
            source,
            dest,
            view_profile: ViewProfile::default_profile(),
            unit: None,
            leaves: None,
            producer_version: None,
            spill: None,
            cancel: CancelToken::new(),
            gate: Gate::of(ConversionProfile::Default),
            calibration: None,
            observer: None,
            queue_capacity: DEFAULT_QUEUE_CAPACITY,
            components: StreamSelection::NONE,
            regions: None,
            texts: false,
            fills: false,
            element_rules: None,
            plot_style: None,
            plot_settings: PlotSettings::default(),
            deadline: None,
            empty_sheet_ok: false,
            plot_mode: false,
            keep_rows: true,
            monochrome: false,
            carried: 0,
            model_cache: None,
            #[cfg(feature = "pvec-raster-thumbnail")]
            thumbnail_width: None,
            #[cfg(feature = "pvec-raster-thumbnail")]
            thumbnail_style: crate::thumbnail::ThumbnailStyle::default(),
            #[cfg(feature = "pvec-raster-thumbnail")]
            thumbnail_supersample: 1,
            #[cfg(feature = "pvec-raster-thumbnail")]
            thumbnail_only: false,
            xrefs: Vec::new(),
            xrefs_dir: None,
            xref_note: Arc::default(),
            images: None,
            fonts: None,
            underlays: None,
            arc_sides: false,
            ole_previews: false,
            hyperlinks: true,
            revision: None,
            identity: None,
            identity_embed: false,
            id_map_out: None,
            identity_seed: None,
        }
    }

    #[must_use]
    pub fn identity(mut self, previous: Option<(Vec<u8>, Vec<u8>)>) -> Self {
        if self.revision.is_none() {
            self.revision = Some(SourceRevision::new([0; 32], 0, [0; 32], 0, String::new()));
        }
        self.identity = Some(previous);
        self
    }

    pub fn identity_options(mut self, options: IdentityOptions<'_>) -> std::io::Result<Self> {
        let previous = options.load_previous()?;
        self = self.identity(previous);
        self.identity_embed = options.embed;
        self.id_map_out = options.id_map_out.map(Path::to_path_buf);
        Ok(self)
    }

    #[must_use]
    pub fn source_revision(mut self, label: impl Into<String>) -> Self {
        self.revision = Some(SourceRevision::new([0; 32], 0, [0; 32], 0, label.into()));
        self
    }

    #[must_use]
    pub fn hyperlinks(mut self, on: bool) -> Self {
        self.hyperlinks = on;
        self
    }

    #[must_use]
    pub fn images(mut self, dir: impl Into<PathBuf>) -> Self {
        self.images = Some(dir.into());
        self
    }

    #[must_use]
    pub fn fonts(mut self, dir: impl Into<PathBuf>) -> Self {
        self.fonts = Some(dir.into());
        self
    }

    pub fn references(&self) -> Result<PlotReferences, ProviderError> {
        self.references_with::<AcadrustProvider>()
    }

    pub fn references_with<P: DwgProvider>(&self) -> Result<PlotReferences, ProviderError> {
        references::open_and_collect::<P>(
            self.source,
            self.images.as_deref(),
            self.xrefs_dir.as_deref(),
            self.fonts.as_deref(),
            !self.ole_previews,
        )
    }

    #[must_use]
    pub fn underlays(mut self, dir: impl Into<PathBuf>) -> Self {
        self.underlays = Some(dir.into());
        self
    }

    #[must_use]
    pub fn ole_previews(mut self, on: bool) -> Self {
        self.ole_previews = on;
        self
    }

    #[must_use]
    pub fn annotations(mut self, on: bool) -> Self {
        self.texts = on;
        self.fills = on;
        self
    }

    #[must_use]
    pub fn texts(mut self, on: bool) -> Self {
        self.texts = on;
        self
    }

    #[must_use]
    pub fn project_plan(mut self, on: bool) -> Self {
        self.gate.project_plan = on;
        self
    }

    #[must_use]
    pub fn fills(mut self, on: bool) -> Self {
        self.fills = on;
        self
    }

    #[must_use]
    pub fn element_rules(mut self, rules: ElementRules) -> Self {
        self.element_rules = Some(rules);
        self
    }

    #[must_use]
    pub fn components(mut self, select: StreamSelection) -> Self {
        self.components = select;
        self
    }

    #[must_use]
    pub fn regions(mut self, config: Option<RegionConfig>) -> Self {
        self.regions = config;
        self
    }

    #[must_use]
    pub fn xref(mut self, block_name: impl Into<String>, source: CadSource<'a>) -> Self {
        self.xrefs.push((block_name.into(), source));
        self
    }

    #[must_use]
    pub fn xrefs(mut self, dir: impl Into<PathBuf>) -> Self {
        self.xrefs_dir = Some(dir.into());
        self
    }

    #[must_use]
    pub fn view_profile(mut self, profile: ViewProfile) -> Self {
        self.view_profile = profile;
        self
    }

    #[must_use]
    pub fn plot_style_table(mut self, table: acadrust::plot_style::PlotStyleTable) -> Self {
        self.plot_style = Some(table);
        self
    }

    #[must_use]
    pub fn limits(mut self, limits: SourceLimits) -> Self {
        self.view_profile = self.view_profile.with_limits(limits);
        self
    }

    #[cfg(feature = "pvec-raster-thumbnail")]
    #[must_use]
    pub fn thumbnail(mut self, width_px: u32) -> Self {
        self.thumbnail_width = Some(width_px);
        self
    }

    #[cfg(feature = "pvec-raster-thumbnail")]
    pub fn convert_thumbnail(
        mut self,
        width_px: u32,
    ) -> Result<(Vec<u8>, crate::pvec::thumbnail::ThumbnailStats), PvecConvertError> {
        self.thumbnail_width = Some(width_px);
        self.thumbnail_only = true;
        match self.drive()? {
            Converted::Thumbnail(png, stats) => Ok((png, stats)),
            Converted::Full(_) => unreachable!("a thumbnail-only conversion returns the picture"),
        }
    }

    #[cfg(feature = "pvec-raster-thumbnail")]
    #[must_use]
    pub fn thumbnail_style(mut self, style: crate::thumbnail::ThumbnailStyle) -> Self {
        self.thumbnail_style = style;
        self
    }

    #[cfg(feature = "pvec-raster-thumbnail")]
    #[doc(hidden)]
    #[must_use]
    pub fn thumbnail_supersample(mut self, factor: u32) -> Self {
        self.thumbnail_supersample = factor;
        self
    }

    #[must_use]
    pub fn plot_settings(mut self, settings: PlotSettings) -> Self {
        self.plot_settings = settings;
        self
    }

    #[must_use]
    pub fn unit(mut self, unit: SourceUnit) -> Self {
        self.unit = Some(unit);
        self
    }

    #[doc(hidden)]
    #[must_use]
    pub fn producer_version(mut self, version: &'static str) -> Self {
        self.producer_version = Some(version);
        self
    }

    #[must_use]
    pub fn leaves(mut self, leaves: LeafConfig) -> Self {
        self.leaves = Some(leaves);
        self
    }

    #[must_use]
    pub fn spill(mut self, spill: SpillConfig) -> Self {
        self.spill = Some(spill);
        self
    }

    #[must_use]
    pub fn cancel(mut self, cancel: CancelToken) -> Self {
        self.cancel = cancel;
        self
    }

    #[must_use]
    pub fn deadline(mut self, within: std::time::Duration) -> Self {
        self.deadline = Some(within);
        self
    }

    fn arm(&mut self) {
        if let Some(at) = self
            .deadline
            .take()
            .and_then(|d| std::time::Instant::now().checked_add(d))
        {
            self.cancel = self.cancel.with_deadline(at);
        }
    }

    #[must_use]
    pub fn observer(mut self, observer: Arc<dyn EngineObserver>) -> Self {
        self.observer = Some(observer);
        self
    }

    #[must_use]
    pub fn queue_capacity(mut self, capacity: usize) -> Self {
        self.queue_capacity = capacity.max(1);
        self
    }

    /// ```compile_fail,E0599
    /// use std::path::Path;
    /// use libviprs::cad::CadSource;
    /// use libviprs::pvec_convert::PvecConversion;
    ///
    /// let _ = PvecConversion::new(CadSource::Bytes(b""), Path::new("o.pvec"))
    ///     .control_points([[0.0, 0.0]]);
    /// ```
    #[must_use]
    pub fn calibration(mut self, calibration: Calibration) -> Self {
        self.calibration = Some(calibration);
        self
    }

    #[must_use]
    pub fn profile(mut self, profile: ConversionProfile) -> Self {
        let project_plan = self.gate.project_plan;
        self.gate = Gate::of(profile);
        self.gate.project_plan = project_plan;
        self
    }

    #[must_use]
    pub fn allowed_capabilities(mut self, allowed: impl IntoIterator<Item = CapabilityId>) -> Self {
        self.gate.allowed = allowed.into_iter().collect();
        self.gate.name = "Custom";
        self
    }

    #[must_use]
    pub fn capability_policy(mut self, policy: CapabilityPolicy) -> Self {
        self.gate.policy = policy;
        self.gate.name = "Custom";
        self
    }

    pub fn probe(self) -> Result<FidelityReport, PvecConvertError> {
        let provider = AcadrustProvider::open(self.source).map_err(PvecConvertError::Open)?;
        let c = self.classify(&provider, Some(self.unit.unwrap_or(provider.source_unit())))?;
        c.tally
            .finish(c.encountered)
            .map_err(PvecConvertError::Tally)
    }

    pub fn probe_with<P: DwgProvider>(self) -> Result<FidelityReport, PvecConvertError> {
        let provider = P::open(self.source).map_err(PvecConvertError::Open)?;
        let c = if self.xrefs.is_empty() {
            self.classify(&provider, self.unit)?
        } else {
            self.classify(&self.with_xrefs(provider)?, self.unit)?
        };
        c.tally
            .finish(c.encountered)
            .map_err(PvecConvertError::Tally)
    }

    pub fn convert(self) -> Result<PvecConversionOutput, PvecConvertError> {
        self.drive().map(Converted::full)
    }

    fn drive(mut self) -> Result<Converted, PvecConvertError> {
        self.arm();
        let observer = self.observer.clone();
        #[cfg(feature = "pvec-raster-thumbnail")]
        if self.thumbnail_width == Some(0) {
            return report_failure(
                observer.as_deref(),
                Err(PvecConvertError::Thumbnail(
                    crate::pvec::thumbnail::ThumbnailError::ZeroWidth,
                )),
            );
        }
        let result = if self.cancel.is_cancelled() {
            Err(PvecConvertError::Cancelled.settled(&self.cancel))
        } else {
            self.open_source(AcadrustProvider::open)
                .and_then(|provider| {
                    let unit = self.unit.unwrap_or_else(|| provider.source_unit());
                    if self.xrefs.is_empty() && self.xrefs_dir.is_none() {
                        if provider.has_insert_clips() {
                            let clipped =
                                xref::XrefProvider::clipped(provider, self.xref_note.clone());
                            return self.run_converted(&clipped, unit);
                        }
                        return self.run_converted(&provider, unit);
                    }
                    let with = self.with_xrefs(provider)?;
                    self.run_converted(&with, unit)
                })
        };
        report_failure(observer.as_deref(), result)
    }

    pub fn convert_with<P: DwgProvider>(
        mut self,
    ) -> Result<PvecConversionOutput, PvecConvertError> {
        self.arm();
        let observer = self.observer.clone();
        let result = if self.cancel.is_cancelled() {
            Err(PvecConvertError::Cancelled.settled(&self.cancel))
        } else {
            self.unit
                .ok_or(PvecConvertError::UnitRequired)
                .and_then(|unit| {
                    let provider = self.open_source(P::open)?;
                    if self.xrefs.is_empty() && self.xrefs_dir.is_none() {
                        if provider.has_insert_clips() {
                            let clipped =
                                xref::XrefProvider::clipped(provider, self.xref_note.clone());
                            return self.run(&clipped, unit);
                        }
                        return self.run(&provider, unit);
                    }
                    let with = self.with_xrefs(provider)?;
                    self.run(&with, unit)
                })
        };
        report_failure(observer.as_deref(), result)
    }

    fn open_source<P: DwgProvider>(
        &mut self,
        open: impl FnOnce(CadSource<'_>) -> Result<P, ProviderError>,
    ) -> Result<P, PvecConvertError> {
        let Some(revision) = self.revision.as_mut() else {
            return open(self.source).map_err(PvecConvertError::Open);
        };
        let bytes = read_revision(self.source, 1, revision).map_err(|e| {
            PvecConvertError::Open(ProviderError::Open {
                provider: "source",
                detail: e.to_string(),
            })
        })?;
        open(CadSource::Bytes(&bytes)).map_err(PvecConvertError::Open)
    }

    fn canonical_params(&self) -> Result<BTreeMap<String, String>, PvecConvertError> {
        let mut p = BTreeMap::new();
        let mut put = |k: &str, v: String| p.insert(k.to_owned(), v);
        put("leaves", format!("{:?}", self.leaves));
        put("view", format!("{:?}", self.view_profile));
        put("gate", format!("{:?}", self.gate));
        put("calibration", format!("{:?}", self.calibration));
        put("components", format!("{:?}", self.components));
        if self.identity.is_some() {
            put("identity", "1".to_owned());
        }
        put("regions", format!("{:?}", self.regions));
        put("texts", self.texts.to_string());
        put("fills", self.fills.to_string());
        put("element_rules", format!("{:?}", self.element_rules));
        put("plot_style", format!("{:?}", self.plot_style));
        put("plot_settings", format!("{:?}", self.plot_settings));
        put("plot_mode", self.plot_mode.to_string());
        if !self.keep_rows {
            put("keep_rows", "0".to_owned());
        }
        put("monochrome", self.monochrome.to_string());
        put("arc_sides", self.arc_sides.to_string());
        put("ole_previews", self.ole_previews.to_string());
        put("hyperlinks", self.hyperlinks.to_string());
        put("empty_sheet_ok", self.empty_sheet_ok.to_string());
        for (name, source) in &self.xrefs {
            let bytes = match source {
                CadSource::Path(p) => std::borrow::Cow::Owned(std::fs::read(p).map_err(|e| {
                    PvecConvertError::Open(ProviderError::Open {
                        provider: "xref",
                        detail: format!("{name}: {e}"),
                    })
                })?),
                CadSource::Bytes(b) => std::borrow::Cow::Borrowed(*b),
            };
            let digest: String = Sha256::digest(&bytes)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            put(&format!("xref:{}", name.to_ascii_lowercase()), digest);
        }
        Ok(p)
    }

    fn with_xrefs<P: DwgProvider>(
        &self,
        host: P,
    ) -> Result<xref::XrefProvider<P>, PvecConvertError> {
        xref::attach(
            host,
            &self.xrefs,
            self.xrefs_dir.as_deref(),
            self.view_profile.limits.max_block_depth,
            self.xref_note.clone(),
            (self.view_profile.limits.max_allocation_bytes, self.carried),
        )
    }

    fn model_pass<P: DwgProvider>(
        &self,
        provider: &P,
        through: ViewProfile,
        view_profile: &ViewProfile,
        model: &crate::pvec::LayoutState,
        source_name: &str,
        layout: &str,
    ) -> Result<Arc<ModelPass>, PvecConvertError> {
        let mut held = self
            .model_cache
            .as_ref()
            .map(|c| c.lock().unwrap_or_else(|e| e.into_inner()));
        if let Some(p) = held
            .as_ref()
            .and_then(|g| (**g).as_ref())
            .filter(|p| p.key == through)
        {
            return Ok(p.clone());
        }
        if let Some(g) = held.as_mut() {
            **g = None;
        }
        let built = Arc::new(ModelPass::build(
            provider,
            self.ole_previews,
            self.underlays.as_deref(),
            (self.texts, self.fills),
            self.fonts.as_deref(),
            through,
            view_profile,
            model,
            source_name,
            self.carried,
            layout,
        )?);
        if let Some(g) = held.as_mut() {
            **g = Some(built.clone());
        }
        Ok(built)
    }

    fn classify<P: DwgProvider>(
        &self,
        provider: &P,
        unit: Option<SourceUnit>,
    ) -> Result<Classified, PvecConvertError> {
        let Self {
            source,
            view_profile,
            cancel,
            gate,
            observer,
            queue_capacity,
            components,
            regions,
            texts: want_texts,
            fills: want_fills,
            element_rules,
            calibration: caller_calibration,
            plot_style,
            plot_settings,
            images,
            fonts,
            underlays,
            arc_sides,
            ole_previews,
            hyperlinks,
            identity,
            ..
        } = self;
        let keyed = identity.is_some();
        let observer = observer.as_deref();
        #[cfg(feature = "pvec-raster-thumbnail")]
        let ink_layers: Option<HashMap<String, u16>> = self.thumbnail_width.map(|_| {
            provider
                .layers()
                .map(|layers| {
                    layers
                        .into_iter()
                        .filter_map(|l| Some((l.name, u16::try_from(l.lineweight?).ok()?)))
                        .collect()
                })
                .unwrap_or_default()
        });
        let tell = |event: EngineEvent| {
            if let Some(o) = observer {
                o.on_event(event);
            }
        };
        tell(EngineEvent::ConversionSourceOpened {
            provider: provider.name().to_owned(),
        });
        if cancel.is_cancelled() {
            return Err(PvecConvertError::Cancelled);
        }
        let view = view_profile
            .apply(provider)
            .map_err(PvecConvertError::View)?;
        tell(EngineEvent::ConversionViewResolved {
            included: view.report.included,
            excluded: view.excluded.len() as u64,
        });
        if cancel.is_cancelled() {
            return Err(PvecConvertError::Cancelled);
        }
        let mut decisions = Decisions::of_view(&view.included);
        drop(view.included);
        let layouts = provider
            .layouts()
            .map_err(|e| PvecConvertError::View(e.into()))?;
        let layout =
            select_layout(&layouts, &view_profile.space).map_err(PvecConvertError::View)?;

        let mut windows: Vec<(ViewportEntity, Window)> = Vec::new();
        let mut window_hidden: Vec<Vec<String>> = Vec::new();
        let no_plot: BTreeSet<String> = if layout.kind == LayoutKind::Paper
            && view_profile.layers.no_plot == LayerStateRule::Exclude
        {
            provider
                .layers()
                .map_err(|e| PvecConvertError::View(e.into()))?
                .into_iter()
                .filter(|l| !l.plottable)
                .map(|l| l.name.to_ascii_lowercase())
                .collect()
        } else {
            BTreeSet::new()
        };
        if layout.kind == LayoutKind::Paper {
            let listed = match provider.viewports() {
                Ok(v) => v,
                Err(ProviderError::CannotReport(_)) => Vec::new(),
                Err(e) => return Err(PvecConvertError::View(e.into())),
            };
            for mut v in listed.into_iter().filter(|v| v.layout == layout.id) {
                let layers = &view_profile.layers;
                v.frozen_layers.retain(|f| {
                    !layers
                        .overrides
                        .iter()
                        .any(|(n, o)| *o == LayerOverride::Visible && n.eq_ignore_ascii_case(f))
                });
                let mut added: Vec<String> = Vec::new();
                for n in layers.hidden_but_shown_in_a_viewport(&layout.name) {
                    added.push(n.to_owned());
                    v.frozen_layers.push(n.to_owned());
                }
                let key = format!("{}/{:X}", layout.name, v.handle.get());
                for (_, name, o) in layers
                    .viewport_overrides
                    .iter()
                    .filter(|(k, ..)| k.eq_ignore_ascii_case(&key))
                {
                    v.frozen_layers.retain(|f| !f.eq_ignore_ascii_case(name));
                    added.retain(|f| !f.eq_ignore_ascii_case(name));
                    if *o == LayerOverride::Hidden {
                        added.push(name.clone());
                        v.frozen_layers.push(name.clone());
                    }
                }
                let window = match viewport_class(&v) {
                    ViewportClass::Paper => Window::Paper,
                    ViewportClass::Dropped(why) => Window::Dropped(why),
                    ViewportClass::Refused(why) => Window::Refused(why),
                    ViewportClass::Drawn(ring) => {
                        let s = v.height / v.view_height;
                        let (hw, hh) = (v.width / 2.0, v.height / 2.0);
                        let rect = match &ring {
                            Some(r) => r.iter().fold(
                                [
                                    f64::INFINITY,
                                    f64::INFINITY,
                                    f64::NEG_INFINITY,
                                    f64::NEG_INFINITY,
                                ],
                                |b, q| {
                                    [
                                        b[0].min(q[0]),
                                        b[1].min(q[1]),
                                        b[2].max(q[0]),
                                        b[3].max(q[1]),
                                    ]
                                },
                            ),
                            None => [
                                v.center[0] - hw,
                                v.center[1] - hh,
                                v.center[0] + hw,
                                v.center[1] + hh,
                            ],
                        };
                        Window::Drawn {
                            map: [
                                s,
                                0.0,
                                0.0,
                                s,
                                v.center[0] - s * (v.view_center[0] + v.view_target[0]),
                                v.center[1] - s * (v.view_center[1] + v.view_target[1]),
                            ],
                            rect,
                            ring,
                        }
                    }
                };
                windows.push((v, window));
                window_hidden.push(added);
            }
        }
        let scale_of = |v: &ViewportEntity| format!("1:{}", v.view_height / v.height);
        let mut drawn_scales = windows
            .iter()
            .filter(|(_, w)| matches!(w, Window::Drawn { .. }))
            .map(|(v, _)| scale_of(v));
        let single_scale = match (drawn_scales.next(), drawn_scales.next()) {
            (Some(one), None) => Some(one),
            _ => None,
        };

        let mut sheet: Option<Sheet> = None;
        if layout.kind == LayoutKind::Paper {
            let fact = match provider.layout_plot(layout.id) {
                Ok(f) => f,
                Err(ProviderError::CannotReport(_)) => SourceFact::NotReportable,
                Err(e) => return Err(PvecConvertError::View(e.into())),
            };
            let text = |v: f64| format!("{v}");
            let stb = plot_style.as_ref().is_some_and(|t| t.is_stb);
            let mut summary = SheetSummary {
                layout: layout.name.clone(),
                frame: "extents".into(),
                unit_source: "drawing".into(),
                calibration: if caller_calibration.is_some() {
                    "caller".into()
                } else {
                    "none".into()
                },
                ..SheetSummary::default()
            };
            if stb {
                summary.notes.push("plot-style-stb-unsupported".into());
            }
            let mut plot_unit = None;
            let mut frame_box = None;
            let mut drop_widths = false;
            let mut written = None;
            let mut place = None;
            let mut windowed = false;
            let mut position = "unmeasured";
            let mut flip = false;
            let mut per_unit = 1.0;
            match &fact {
                SourceFact::Absent => summary.frame_reason = Some("plot-settings-absent".into()),
                SourceFact::Present(p) => {
                    summary.plot = Some(SheetPlotSummary {
                        paper_size: p.paper_size.clone(),
                        paper_width: text(p.paper_width),
                        paper_height: text(p.paper_height),
                        paper_units: p.paper_units,
                        rotation: p.rotation,
                        plot_type: p.plot_type,
                        scale_numerator: text(p.scale_numerator),
                        scale_denominator: text(p.scale_denominator),
                        style_sheet: p.style_sheet.clone(),
                        print_lineweights: p.print_lineweights,
                        scale_lineweights: p.scale_lineweights,
                        plot_plot_styles: p.plot_plot_styles,
                    });
                    let sized = |v: f64| v.is_finite() && v > 0.0;
                    let fit = plot_settings.fit_to_paper;
                    let [n, d] = plot_settings
                        .scale
                        .map_or([p.scale_numerator, p.scale_denominator], |s| {
                            [s.paper, s.drawing]
                        });
                    let drawn_at = |sheet: SourceUnit| {
                        let paper = plot_settings.scale.map_or(sheet, |s| s.paper_unit);
                        let along = if paper == sheet {
                            Some(1.0)
                        } else {
                            metres_per_unit(paper)
                                .ok()
                                .zip(metres_per_unit(sheet).ok())
                                .map(|(pm, sm)| pm / sm)
                        };
                        match along {
                            Some(a) if sized(n) && sized(d) => n / d * a,
                            _ => 1.0,
                        }
                    };
                    let device = plot_settings.device.as_ref();
                    if let Some(pmp) = device.and_then(|d| d.pmp.as_ref()) {
                        summary.notes.push(format!("pmp-not-read {pmp}"));
                    }
                    let layout_paper = if sized(p.paper_width) && sized(p.paper_height) {
                        [p.paper_width, p.paper_height]
                    } else {
                        device
                            .map(|d| d.paper_mm)
                            .filter(|d| sized(d[0]) && sized(d[1]))
                            .unwrap_or([p.paper_width, p.paper_height])
                    };
                    let [paper_w, paper_h] = plot_settings.paper_mm.unwrap_or(layout_paper);
                    if !(sized(paper_w) && sized(paper_h)) {
                        summary.frame_reason = Some("paper-size-zero".into());
                    } else {
                        if plot_settings.paper_mm.is_none()
                            && layout_paper != [p.paper_width, p.paper_height]
                        {
                            summary.notes.push("plot-device-paper".into());
                        }
                        let sheet_unit = match p.paper_units {
                            0 => Some(SourceUnit::Inches),
                            1 => Some(SourceUnit::Millimeters),
                            _ => {
                                summary.notes.push("paper-units-fallback".into());
                                Some(unit.ok_or(PvecConvertError::UnitRequired)?)
                            }
                        };
                        let to_unit = |mm: f64| match sheet_unit {
                            Some(SourceUnit::Millimeters) => Some(mm),
                            Some(SourceUnit::Inches) => Some(mm / 25.4),
                            Some(u) => metres_per_unit(u).ok().map(|m| mm * 0.001 / m),
                            None => None,
                        };
                        let (w, h) = if matches!(p.rotation, 1 | 3) {
                            (paper_h, paper_w)
                        } else {
                            (paper_w, paper_h)
                        };
                        let turned = match plot_settings.orientation {
                            Some(Orientation::Portrait) if w > h => (h, w),
                            Some(Orientation::Landscape) if h > w => (h, w),
                            _ => (w, h),
                        };
                        if turned != (w, h) {
                            summary.notes.push("plot-orientation".into());
                        }
                        let (w, h) = turned;
                        let layout_margins = device
                            .filter(|d| {
                                p.margins == [0.0; 4]
                                    && (d.paper_mm[0] - layout_paper[0]).abs() < 0.5
                                    && (d.paper_mm[1] - layout_paper[1]).abs() < 0.5
                                    && d.paper_name.as_deref().is_none_or(|name| {
                                        p.paper_size.is_empty()
                                            || name.eq_ignore_ascii_case(&p.paper_size)
                                    })
                            })
                            .map(|d| {
                                let [llx, lly, urx, ury] = d.printable_mm;
                                [llx, lly, d.paper_mm[0] - urx, d.paper_mm[1] - ury]
                            })
                            .filter(|m| m.iter().all(|v| v.is_finite() && *v >= 0.0))
                            .filter(|m| *m != [0.0; 4]);
                        if plot_settings.paper_mm.is_none() && layout_margins.is_some() {
                            summary.notes.push("plot-device-margins".into());
                        }
                        let layout_margins = layout_margins.unwrap_or(p.margins);
                        let margins = if plot_settings.paper_mm.is_some() {
                            [0.0; 4]
                        } else {
                            layout_margins
                        };
                        let shift = plot_settings.offset_mm.unwrap_or(p.origin);
                        let (lw, lh) = if matches!(p.rotation, 1 | 3) {
                            (layout_paper[1], layout_paper[0])
                        } else {
                            (layout_paper[0], layout_paper[1])
                        };
                        let own = [
                            lw - layout_margins[0] - layout_margins[2],
                            lh - layout_margins[1] - layout_margins[3],
                        ];
                        let su = |v: [f64; 2]| to_unit(v[0]).zip(to_unit(v[1]));
                        let window_box = match plot_settings.area {
                            PlotArea::Window(w) => Some(w),
                            PlotArea::Layout if p.plot_type == 4 => Some(p.window),
                            _ => None,
                        };
                        let image = to_unit(1.0)
                            .filter(|per_mm| *per_mm > 0.0)
                            .map(|per_mm| {
                                let at = sheet_unit.map_or(1.0, drawn_at) / per_mm;
                                p.paper_image_origin
                                    .map(|v| if v.is_finite() { v * at } else { 0.0 })
                            })
                            .unwrap_or([0.0; 2]);
                        let converted = su([margins[0], margins[1]])
                            .zip(su([margins[2], margins[3]]))
                            .zip(su([w, h]))
                            .zip(su(own))
                            .zip(su([
                                margins[0] + shift[0] + image[0],
                                margins[1] + shift[1] + image[1],
                            ]));
                        if let Some(w) = window_box {
                            if w.iter().all(|v| v.is_finite()) && w[2] > w[0] && w[3] > w[1] {
                                let k = sheet_unit.map_or(1.0, drawn_at);
                                frame_box = Some(w.map(|v| v * k));
                                plot_unit = sheet_unit;
                                windowed = true;
                            } else {
                                summary.frame_reason = Some("plot-window-empty".into());
                            }
                        } else {
                            match converted {
                                Some((((((l, b), (r, t)), size), own), corner)) => {
                                    let at = Place {
                                        margin: [l, b, r, t],
                                        size: [size.0, size.1],
                                        corner: [corner.0, corner.1],
                                    };
                                    let mut k = 1.0;
                                    if fit && plot_settings.area == PlotArea::Layout {
                                        let printable = [
                                            (at.size[0] - l - r, own.0),
                                            (at.size[1] - b - t, own.1),
                                        ];
                                        let tight = printable
                                            .into_iter()
                                            .filter(|(n, d)| sized(*n) && sized(*d))
                                            .min_by(|x, y| (x.0 / x.1).total_cmp(&(y.0 / y.1)));
                                        match tight {
                                            Some((n, d)) if n != d => {
                                                k = d / n;
                                                summary.notes.push("plot-fit-to-paper".into());
                                                summary.notes.push(format!("plot-fit-ratio 1:{k}"));
                                            }
                                            Some(_) => {
                                                summary.notes.push("plot-fit-no-change".into())
                                            }
                                            None => summary.notes.push("plot-fit-skipped".into()),
                                        }
                                    }
                                    if plot_settings.center
                                        && plot_settings.area == PlotArea::Layout
                                    {
                                        summary.notes.push("plot-centre-not-applicable".into());
                                    }
                                    let (x0, y0) = (-at.corner[0] * k, -at.corner[1] * k);
                                    frame_box =
                                        Some([x0, y0, x0 + at.size[0] * k, y0 + at.size[1] * k]);
                                    plot_unit = sheet_unit;
                                    place = Some(at);
                                    if image != [0.0; 2] {
                                        summary.notes.push("paper-image-origin".into());
                                    }
                                    if margins == [0.0; 4] && shift == [0.0; 2] {
                                        position = "measured";
                                    }
                                }
                                None => summary.frame_reason = Some("unit-not-declarable".into()),
                            }
                        }
                    }
                    if let (Some(b), Some(sheet_unit)) = (frame_box, plot_unit) {
                        summary.frame = "paper".into();
                        summary.position = Some(position.into());
                        summary.sheet_box = Some(b.map(text));
                        if matches!(p.paper_units, 0 | 1) {
                            summary.unit_source = "plot-paper-units".into();
                        }
                        drop_widths = !plot_settings
                            .print_lineweights
                            .unwrap_or(p.print_lineweights);
                        summary.widths_dropped = drop_widths;
                        if plot_settings.print_lineweights.is_some() {
                            summary.notes.push("plot-lineweights-overridden".into());
                        }
                        if plot_settings.paper_mm.is_some() {
                            summary.notes.push("plot-paper-overridden".into());
                        }
                        if plot_settings.offset_mm.is_some()
                            && !(plot_settings.center && plot_settings.area == PlotArea::Extents)
                        {
                            summary.notes.push("plot-offset".into());
                        }
                        if windowed {
                            summary.notes.push("plot-area-window".into());
                        } else if p.plot_type != 5 {
                            summary.notes.push("plot-type-not-applied".into());
                        }
                        flip = matches!(p.rotation, 2 | 3);
                        per_unit = drawn_at(sheet_unit);
                        if per_unit != 1.0 {
                            summary.notes.push("plot-scale-applied".into());
                        }
                        if plot_settings.scale.is_some() {
                            summary.notes.push("plot-scale-overridden".into());
                        }
                        written = plot_scale_record(
                            [n, d],
                            plot_settings.scale.map_or(sheet_unit, |s| s.paper_unit),
                            sheet_unit,
                            unit,
                            single_scale.as_deref(),
                            caller_calibration.is_some(),
                            &mut summary,
                        );
                    }
                }
                _ => summary.frame_reason = Some("plot-settings-not-reportable".into()),
            }
            if frame_box.is_none() && *plot_settings != PlotSettings::default() {
                summary.notes.push("plot-settings-not-applied".into());
            }
            summary.unit = plot_unit
                .or(unit)
                .map_or("Unknown", SourceUnit::name)
                .into();
            sheet = Some(Sheet {
                summary,
                frame: frame_box,
                unit: plot_unit,
                calibration: written,
                drop_widths,
                place,
                flip,
                per_unit,
            });
        }
        let mut geodata = None;
        let mut geodata_notes: Vec<String> = Vec::new();
        if caller_calibration.is_none()
            && let Some(fact) = provider.geodata()
        {
            if layout.kind == LayoutKind::Paper {
                geodata_notes.push("geodata-not-applied paper-sheet".into());
            } else {
                match geodata::calibration(&fact) {
                    Ok(c) => geodata = Some(c),
                    Err(why) => geodata_notes.push(format!("geodata-not-applied {why}")),
                }
            }
        }
        let source_name = match *source {
            CadSource::Path(p) => p.display().to_string(),
            CadSource::Bytes(_) => "(bytes)".to_owned(),
        };
        let flat = BlockResolver::new(provider, FlattenBounds::from_profile(view_profile))
            .projecting(true)
            .flatten(
                &EntityScope::Layout(layout.id),
                &source_name,
                &layout.name,
                &mut NoProvenance,
                &mut LineageStore::new(),
            )
            .map_err(PvecConvertError::Flatten)?;
        let (mut flat_lines, mut leader_lines) = line_leaves(provider, &flat.entities);
        let mut shape_ctx = shapes::ShapeCtx::new(fonts.as_deref());
        let symbols = shapes::symbol_leaves(provider, &flat.entities, &mut shape_ctx, Some(1.0));
        let (mut shape_texts, mut shape_inherits) = (symbols.texts, symbols.inherits);
        flat_lines.extend(symbols.leaves);
        leader_lines.extend(symbols.replaced);
        let mut ole_drawn: BTreeMap<LeafKey, ole_preview::OleDrawn> = BTreeMap::new();
        if *ole_previews {
            let (lines, drawn) = ole_leaves(provider, &flat.entities);
            flat_lines.extend(lines);
            ole_drawn = drawn;
        }
        let underlay = underlay_leaves(
            provider,
            &flat.entities,
            underlays.as_deref(),
            (*want_texts, *want_fills),
            SHEET_UNDERLAY_HANDLES,
        );
        let underlay_notes = underlay.notes;
        flat_lines.extend(underlay.lines);
        shape_texts.extend(underlay.annotations);
        shape_inherits.extend(
            underlay
                .carriers
                .iter()
                .map(|(n, h, _)| (n.clone(), h.clone())),
        );
        let underlay_colours = underlay.carriers;
        let underlay_places = underlay.places;
        let proxies = proxy_leaves(provider, &flat.entities);
        flat_lines.extend(proxies.lines);
        ole_drawn.extend(proxies.rest);
        ole_drawn.extend(underlay.pictures);
        let mut proxy_classes = proxies.classes;
        proxy_classes.insert(UNDERLAY_IMAGE.to_owned());
        let proxy_coloured = proxies.coloured;
        let proxy_drawn = proxies.drawn;
        let carried_entities = (flat.entities.len() as u64).saturating_add(flat_lines.len() as u64);
        if carried_entities > view_profile.limits.max_entities {
            return Err(PvecConvertError::Flatten(FlattenError::Limit {
                limit: Limit::Entities,
                observed: carried_entities,
                ceiling: view_profile.limits.max_entities,
                block_path: crate::pvec::InstancePath::root(),
            }));
        }

        let inherited: Vec<(LeafKey, u32, LeafPaint)> = shape_inherits
            .iter()
            .filter_map(|(new, host)| decisions.row(host).map(|r| (new.clone(), r.layer, r.paint)))
            .collect();
        for (new, layer, paint) in inherited {
            decisions.push(&new, layer, paint);
        }
        decisions.rows.sort_by_key(Row::key);
        let coloured: Vec<(LeafKey, u32, LeafPaint)> = underlay_colours
            .iter()
            .map(|(new, _, colour)| {
                (
                    new.clone(),
                    decisions.row(new).map_or(NOT_KEPT, |r| r.layer),
                    LeafPaint::Colour(*colour),
                )
            })
            .collect();
        for (new, layer, paint) in coloured {
            decisions.push(&new, layer, paint);
        }
        decisions.rows.sort_by_key(Row::key);
        let dimensions_expanded: u64 = view
            .expanded_classes
            .iter()
            .filter(|(class, _)| is_dimension_class(class))
            .map(|(_, n)| n)
            .sum();
        let tables_expanded: u64 = view
            .expanded_classes
            .iter()
            .filter(|(class, _)| class.as_str() == "ACAD_TABLE")
            .map(|(_, n)| n)
            .sum();
        let excluded_inserts: BTreeSet<u64> = view
            .excluded
            .iter()
            .filter_map(|x| x.handle.map(|h| h.get()))
            .collect();

        let mut items: Vec<Item<'_>> = Vec::new();
        for f in flat.entities.iter().chain(&flat_lines) {
            let p = &f.entity.provenance;
            let replaced = matches!(f.entity.geometry, RawGeometry::Unmapped { .. })
                && leader_lines.contains(&flat_key(f));
            if !replaced && decisions.kept(&leaf_key_of(p)) {
                items.push(Item::Leaf(f));
            }
        }
        for u in &flat.unplaced {
            let p = &u.entity.provenance;
            if decisions.kept(&leaf_key_of(p)) {
                items.push(Item::Unplaced(u));
            }
        }
        items.extend(view.excluded.iter().map(Item::Excluded));
        for s in &flat.skipped {
            if s.insert_handle
                .is_some_and(|h| excluded_inserts.contains(&h.get()))
            {
                continue;
            }
            items.push(Item::Skipped(s));
        }

        let first = sheet
            .as_ref()
            .and_then(|_| provider.layout_plot(layout.id).ok())
            .and_then(|f| f.present().map(|p| p.draw_viewports_first))
            .unwrap_or(false);
        let first = plot_settings
            .paperspace_last
            .filter(|_| sheet.is_some())
            .unwrap_or(first);
        let drawn: Vec<usize> = windows
            .iter()
            .enumerate()
            .filter(|(_, (_, w))| matches!(w, Window::Drawn { .. }))
            .map(|(k, _)| k)
            .collect();
        let mut pass: Option<Arc<ModelPass>> = None;
        let budget = view_profile.limits.max_allocation_bytes;
        let over = |stage: &'static str, observed: u64| {
            if observed > budget {
                return Err(PvecConvertError::AllocationBudget {
                    stage,
                    layout: layout.name.clone(),
                    observed,
                    ceiling: budget,
                });
            }
            Ok(())
        };
        let mut insert_layers: BTreeMap<u64, String> = BTreeMap::new();
        if !drawn.is_empty() {
            if cancel.is_cancelled() {
                return Err(PvecConvertError::Cancelled);
            }
            let model = layouts
                .iter()
                .find(|l| l.kind == LayoutKind::Model)
                .ok_or_else(|| {
                    PvecConvertError::View(ViewProfileError::NoModelSpace {
                        available: layouts.iter().map(|l| l.name.clone()).collect(),
                    })
                })?;
            let mut through_profile = view_profile.clone();
            through_profile.space = SpaceSelection::Model;
            through_profile.viewport_clipping = ViewportClipping::Unsupported;
            through_profile.layers.frozen_in_viewport = ViewportFreezeRule::IgnoreAndReport;
            through_profile.limits.max_allocation_bytes = budget.saturating_sub(self.carried) / 2;
            let rescued: Vec<String> = view_profile
                .layers
                .hidden_but_shown_in_a_viewport(&layout.name)
                .into_iter()
                .map(str::to_owned)
                .collect();
            through_profile
                .layers
                .overrides
                .retain(|(n, _)| !rescued.iter().any(|r| r.eq_ignore_ascii_case(n)));
            let built = self.model_pass(
                provider,
                through_profile,
                view_profile,
                model,
                &source_name,
                &layout.name,
            )?;
            over("model pass", self.carried.saturating_add(built.held))?;
            for n in &built.shape_notes {
                if !shape_ctx.notes.contains(n) {
                    shape_ctx.notes.push(n.clone());
                }
            }
            pass = Some(built);
            if drawn
                .iter()
                .any(|&k| !windows[k].0.frozen_layers.is_empty())
                && let Some(mf) = pass.as_ref()
            {
                let mut read: BTreeSet<Option<&str>> = BTreeSet::new();
                for path in mf.paths() {
                    let steps = path.steps();
                    let mut via_path = crate::pvec::InstancePath::root();
                    for (i, step) in steps.iter().enumerate() {
                        let container = i.checked_sub(1).map(|j| steps[j].block_name.as_str());
                        if read.insert(container) {
                            let scope = match container {
                                None => EntityScope::Layout(model.id),
                                Some(name) => EntityScope::BlockDefinition {
                                    name: name.to_owned(),
                                    reached_via: via_path.clone(),
                                },
                            };
                            let entities = provider
                                .entities(&scope)
                                .and_then(|mut c| c.collect_all())
                                .map_err(|e| PvecConvertError::View(e.into()))?;
                            for e in entities {
                                if let (RawGeometry::Insert(_), Some(h)) =
                                    (&e.geometry, e.provenance.handle)
                                {
                                    insert_layers.insert(h.get(), e.provenance.layer);
                                }
                            }
                        }
                        via_path = via_path.child(step.block_name.clone(), step.insert_handle);
                    }
                }
            }
        }
        let mut element_leaves: Vec<(usize, FlatEntity)> = Vec::new();
        if let Some(p) = &pass
            && !p.deferred.is_empty()
        {
            let per_unit = sheet.as_ref().map_or(1.0, |s| s.per_unit);
            for &k in &drawn {
                let Window::Drawn { map, rect, .. } = &windows[k].1 else {
                    continue;
                };
                let paper = per_unit / map[0].hypot(map[1]);
                if !(paper.is_finite() && paper > 0.0) {
                    continue;
                }
                let frame = self.plot_mode.then(|| grown(*rect));
                let hosts: Vec<FlatEntity> = p
                    .deferred
                    .iter()
                    .filter(|h| {
                        p.keeps(&flat_key(h))
                            && frame.is_none_or(|r| leaf_box(h).is_none_or(|b| meets(b, map, r)))
                    })
                    .cloned()
                    .collect();
                let made = shapes::symbol_leaves(provider, &hosts, &mut shape_ctx, Some(paper));
                let frozen = &windows[k].0.frozen_layers;
                let mut dropped: BTreeSet<LeafKey> = BTreeSet::new();
                for (new, host) in made.inherits {
                    let layer = p.layer_of(&host).map(str::to_owned);
                    if layer
                        .as_deref()
                        .is_some_and(|l| frozen.iter().any(|f| f.eq_ignore_ascii_case(l)))
                    {
                        dropped.insert(new);
                        continue;
                    }
                    if let (Some(layer), Some(paint)) = (layer, p.paint_of(&host).copied()) {
                        let layer = decisions.name(&layer);
                        decisions.push(&new, layer, paint);
                    }
                }
                decisions.rows.sort_by_key(Row::key);
                shape_texts.extend(made.texts);
                element_leaves.extend(
                    made.leaves
                        .into_iter()
                        .filter(|f| !dropped.contains(&flat_key(f)))
                        .map(|f| (k, f)),
                );
            }
        }
        let model_layer = |k: &LeafKey| pass.as_ref().and_then(|p| p.layer_of(k));
        let paint_of = |k: &LeafKey| {
            decisions
                .row(k)
                .map(|r| &r.paint)
                .or_else(|| pass.as_ref().and_then(|p| p.paint_of(k)))
        };
        let paint_for = |p: &ProvenanceStub, s: &EntityStyle| -> Option<LeafPaint> {
            if (proxy_coloured.contains(&p.class_name)
                || pass
                    .as_ref()
                    .is_some_and(|m| m.proxy_coloured.contains(&p.class_name)))
                && let SourceFact::Present(c @ (SourceColour::Aci(_) | SourceColour::True { .. })) =
                    s.colour
            {
                return Some(LeafPaint::Colour(c));
            }
            if p.class_name == "PDFUNDERLAY"
                && let SourceFact::Present(c @ SourceColour::True { .. }) = s.colour
            {
                return Some(LeafPaint::Colour(c));
            }
            paint_of(&leaf_key_of(p)).copied()
        };
        let paper_rank = if first { u32::MAX } else { 0 };
        let mut via: Vec<(u32, Option<usize>)> = vec![(paper_rank, None); items.len()];
        let mut chosen: Vec<Vec<usize>> = Vec::new();
        if let Some(p) = &pass {
            for &k in &drawn {
                let window = match &windows[k].1 {
                    Window::Drawn { map, rect, .. } if self.plot_mode => Some((*map, grown(*rect))),
                    _ => None,
                };
                chosen.push(
                    (0..p.len())
                        .filter(|&i| {
                            p.eligible(i)
                                && window.as_ref().is_none_or(|(map, rect)| {
                                    p.bounds(i).is_none_or(|b| meets(b, map, *rect))
                                })
                        })
                        .collect(),
                );
            }
        }
        if let Some(p) = &pass {
            let count = |n: usize| u64::try_from(n).unwrap_or(u64::MAX);
            let listed: usize = chosen.iter().map(Vec::len).sum();
            let observed = count(if self.plot_mode {
                listed
            } else {
                p.shown.saturating_mul(drawn.len())
            })
            .saturating_add(count(items.len()))
            .saturating_add(count(p.excluded.len()))
            .saturating_add(count(p.skipped.len()))
            .saturating_add(count(p.unplaced.len()));
            let ceiling = view_profile.limits.max_entities;
            if observed > ceiling {
                return Err(PvecConvertError::Flatten(FlattenError::Limit {
                    limit: Limit::Entities,
                    observed,
                    ceiling,
                    block_path: crate::pvec::InstancePath::root(),
                }));
            }
            over(
                "viewport leaves",
                self.carried
                    .saturating_add(p.held)
                    .saturating_add(count(listed).saturating_mul(64)),
            )?;
            for (n, &k) in drawn.iter().enumerate() {
                for &i in &chosen[n] {
                    items.push(Item::Model(p, i));
                    via.push((u32::try_from(k).unwrap_or(u32::MAX - 2) + 1, Some(k)));
                }
            }
            for (k, f) in &element_leaves {
                items.push(Item::Leaf(f));
                via.push((u32::try_from(*k).unwrap_or(u32::MAX - 2) + 1, Some(*k)));
            }
        }
        let once = u32::try_from(windows.len()).unwrap_or(u32::MAX - 2) + 1;
        if let Some(mv) = pass.as_ref() {
            let excluded: BTreeSet<u64> = mv
                .excluded
                .iter()
                .filter_map(|x| x.handle.map(|h| h.get()))
                .collect();
            for x in &mv.excluded {
                items.push(Item::Excluded(x));
                via.push((once, None));
            }
            for s in &mv.skipped {
                if s.insert_handle.is_some_and(|h| excluded.contains(&h.get())) {
                    continue;
                }
                items.push(Item::Skipped(s));
                via.push((once, None));
            }
            for u in &mv.unplaced {
                if mv.keeps(&leaf_key_of(&u.entity.provenance)) {
                    items.push(Item::Unplaced(u));
                    via.push((once, None));
                }
            }
        }

        let mut perm: Vec<usize> = (0..items.len()).collect();
        let key = |i: usize| match &items[i] {
            Item::Leaf(f) => (
                &f.entity.provenance.block_path,
                f.entity.provenance.handle,
                i as u64,
            ),
            Item::Model(p, n) => (p.path_of(*n), p.handle_of(*n), i as u64),
            Item::Excluded(x) => (&x.block_path, x.handle, i as u64),
            Item::Skipped(s) => (&s.block_path, s.insert_handle, i as u64),
            Item::Unplaced(u) => (
                &u.entity.provenance.block_path,
                u.entity.provenance.handle,
                i as u64,
            ),
        };
        perm.sort_by(|&a, &b| {
            via[a]
                .0
                .cmp(&via[b].0)
                .then_with(|| key_cmp(key(a), key(b)))
        });

        let paint_rank: Option<Vec<u32>> = sheet.is_some().then(|| {
            let mut tables = SortTables::new();
            let model = layouts
                .iter()
                .find(|l| l.kind == LayoutKind::Model)
                .map(|l| l.id);
            let keys: Vec<Vec<(u64, u64)>> = (0..items.len())
                .map(|i| {
                    let (root, path, handle, vp) = match &items[i] {
                        Item::Leaf(f) => (
                            layout.id,
                            &f.entity.provenance.block_path,
                            f.entity.provenance.handle,
                            None,
                        ),
                        Item::Model(p, n) => (
                            model.unwrap_or(layout.id),
                            p.path_of(*n),
                            p.handle_of(*n),
                            via[i].1.map(|k| windows[k].0.handle),
                        ),
                        Item::Excluded(x) => (layout.id, &x.block_path, x.handle, None),
                        Item::Skipped(s) => (layout.id, &s.block_path, s.insert_handle, None),
                        Item::Unplaced(u) => (
                            layout.id,
                            &u.entity.provenance.block_path,
                            u.entity.provenance.handle,
                            None,
                        ),
                    };
                    let mut key = Vec::with_capacity(path.steps().len() + 2);
                    if let Some(vp) = vp {
                        key.push(tables.rank(provider, EntityScope::Layout(layout.id), Some(vp)));
                    }
                    let handle = handle.map(|h| {
                        underlay_places
                            .get(&h)
                            .or_else(|| pass.as_ref().and_then(|p| p.places.get(&h)))
                            .copied()
                            .unwrap_or(h)
                    });
                    let mut scope = EntityScope::Layout(root);
                    for step in path.steps() {
                        key.push(tables.rank(provider, scope, Some(step.insert_handle)));
                        scope = EntityScope::BlockDefinition {
                            name: step.block_name.clone(),
                            reached_via: crate::pvec::InstancePath::root(),
                        };
                    }
                    key.push(tables.rank(provider, scope, handle));
                    key
                })
                .collect();
            let mut order: Vec<usize> = (0..keys.len()).collect();
            order.sort_by(|&a, &b| keys[a].cmp(&keys[b]).then(a.cmp(&b)));
            let mut rank = vec![0u32; keys.len()];
            for (n, i) in order.into_iter().enumerate() {
                rank[i] = u32::try_from(n).unwrap_or(u32::MAX);
            }
            rank
        });
        let mut id_rank: Vec<u32> = Vec::new();
        let mut raster_rank: Vec<u32> = Vec::new();

        let rules = regions.is_some().then(|| {
            element_rules
                .clone()
                .unwrap_or_else(ElementRules::default_profile)
        });
        let mut walls: Vec<WallEdge> = Vec::new();
        let mut lines: Vec<WallEdge> = Vec::new();
        let mut labels: Vec<RoomLabel> = Vec::new();
        let annotate = (*want_texts || *want_fills) && components.line_style;
        let mut texts: Vec<(EntityId, TextBody)> = Vec::new();
        let mut fills: Vec<(Vec<EntityId>, FillBody)> = Vec::new();
        let mut annotation_counts: BTreeMap<String, u64> = BTreeMap::new();
        if dimensions_expanded > 0 {
            annotation_counts.insert("DIMENSION.expanded".into(), dimensions_expanded);
        }
        if tables_expanded > 0 {
            annotation_counts.insert("ACAD_TABLE.expanded".into(), tables_expanded);
        }
        for (class, n) in &proxy_drawn {
            annotation_counts.insert(format!("{class}.proxy-graphics"), *n);
        }
        let mut rasters: Vec<crate::raster_pvec::pyramid::RasterPyramid> = Vec::new();
        let mut placed_pixels = 0u64;
        let mut picture_notes: Vec<String> = self
            .xref_note
            .lock()
            .expect("the xref note is not poisoned")
            .notes
            .clone();
        picture_notes.extend(geodata_notes.iter().cloned());
        for note in underlay_notes {
            if !picture_notes.contains(&note) {
                picture_notes.push(note);
            }
        }
        for note in pass.iter().flat_map(|p| &p.notes) {
            if !picture_notes.contains(note) {
                picture_notes.push(note.clone());
            }
        }
        let mut support = images
            .as_deref()
            .and_then(|d| crate::cad::support_files::SupportDir::open(d).ok());
        let mut font_set =
            Some(fonts::FontSet::open(fonts.as_deref()).map_err(PvecConvertError::PlotFile)?);
        let mut ole_off = 0usize;
        let (tx, rx) = bounded::<Outcome>(*queue_capacity);
        let sent = AtomicU64::new(0);
        fn sheet_cut(curve: &Curve, b: [f64; 4]) -> Option<Vec<Vec<[f64; 2]>>> {
            let points: Vec<[f64; 2]> = match curve {
                Curve::Polyline(p) => p.vertices().iter().map(|v| [v.x, v.y]).collect(),
                Curve::Trimmed(t) if matches!(t.basis(), Curve::Line(_)) => {
                    let (a, z) = (t.eval(0.0).ok()?, t.eval(t.trim().span).ok()?);
                    vec![[a.x, a.y], [z.x, z.y]]
                }
                _ => return None,
            };
            let mut pieces = vec![points.clone()];
            for (axis, lo, hi) in [(0, b[0], b[2]), (1, b[1], b[3])] {
                let mut out: Vec<Vec<[f64; 2]>> = Vec::new();
                for piece in &pieces {
                    let mut cur: Vec<[f64; 2]> = Vec::new();
                    for w in piece.windows(2) {
                        let (a, z) = (w[0], w[1]);
                        let (da, dz) = (a[axis], z[axis]);
                        let (mut t0, mut e0, mut t1, mut e1) = (0.0f64, None, 1.0f64, None);
                        if da == dz {
                            if da < lo || da > hi {
                                if cur.len() >= 2 {
                                    out.push(std::mem::take(&mut cur));
                                }
                                cur.clear();
                                continue;
                            }
                        } else {
                            let (ta, tb) = ((lo - da) / (dz - da), (hi - da) / (dz - da));
                            let ((enter, ee), (leave, le)) = if ta < tb {
                                ((ta, lo), (tb, hi))
                            } else {
                                ((tb, hi), (ta, lo))
                            };
                            if enter > t0 {
                                (t0, e0) = (enter, Some(ee));
                            }
                            if leave < t1 {
                                (t1, e1) = (leave, Some(le));
                            }
                            if t0 >= t1 {
                                if cur.len() >= 2 {
                                    out.push(std::mem::take(&mut cur));
                                }
                                cur.clear();
                                continue;
                            }
                        }
                        let at = |t: f64, edge: Option<f64>, end: [f64; 2]| match edge {
                            None => end,
                            Some(e) => {
                                let mut q = [a[0] + (z[0] - a[0]) * t, a[1] + (z[1] - a[1]) * t];
                                q[axis] = e;
                                q
                            }
                        };
                        let (p0, p1) = (at(t0, e0, a), at(t1, e1, z));
                        if cur.last() != Some(&p0) {
                            if cur.len() >= 2 {
                                out.push(std::mem::take(&mut cur));
                            }
                            cur.clear();
                            cur.push(p0);
                        }
                        cur.push(p1);
                        if e1.is_some() {
                            out.push(std::mem::take(&mut cur));
                        }
                    }
                    if cur.len() >= 2 {
                        out.push(cur);
                    }
                }
                pieces = out;
            }
            let closed = points.len() > 2 && points.first() == points.last();
            if closed
                && pieces.len() > 1
                && pieces[0].first() == points.first()
                && pieces[pieces.len() - 1].last() == points.last()
            {
                let first = pieces.remove(0);
                let last = pieces.len() - 1;
                pieces[last].extend_from_slice(&first[1..]);
                let joined = pieces.pop().expect("one piece at least");
                pieces.insert(0, joined);
            }
            Some(pieces)
        }
        if let Some(sh) = sheet
            .as_mut()
            .filter(|_| plot_settings.area == PlotArea::Extents)
            && let Some(pl) = sh.place
        {
            let mut ext: Option<[f64; 4]> = None;
            let mut grow = |b: [f64; 4]| {
                ext = Some(ext.map_or(b, |e| {
                    [
                        e[0].min(b[0]),
                        e[1].min(b[1]),
                        e[2].max(b[2]),
                        e[3].max(b[3]),
                    ]
                }));
            };
            for (at, item) in items.iter().enumerate() {
                let Item::Leaf(f) = item else { continue };
                if via[at].1.is_some() || f.entity.provenance.class_name == "VIEWPORT" {
                    continue;
                }
                if let Ok(done) = classify_item(item, &f.entity, gate, None)
                    && let Some(b) = done.geometry.source_bounds()
                {
                    let (lo, hi) = (b.min(), b.max());
                    grow([lo.x, lo.y, hi.x, hi.y]);
                }
            }
            for (_, w) in &windows {
                if let Window::Drawn { rect, .. } = w {
                    grow(*rect);
                }
            }
            sh.summary.notes.push("plot-area-extents".into());
            if let Some(e) = ext {
                let e = e.map(|v| v * sh.per_unit);
                let [ml, mb, mr, mt] = pl.margin;
                let (printable_w, printable_h) = (pl.size[0] - ml - mr, pl.size[1] - mb - mt);
                let (ew, eh) = (e[2] - e[0], e[3] - e[1]);
                let mut k = 1.0;
                if plot_settings.fit_to_paper {
                    let by_width = (printable_w / ew, printable_w, ew);
                    let by_height = (printable_h / eh, printable_h, eh);
                    let tight = [by_width, by_height]
                        .into_iter()
                        .filter(|r| r.0.is_finite() && r.0 > 0.0)
                        .min_by(|a, b| a.0.total_cmp(&b.0));
                    match tight {
                        Some((_, n, d)) => {
                            k = d / n;
                            sh.summary.notes.push("plot-fit-to-paper".into());
                            sh.summary.notes.push(format!("plot-fit-ratio 1:{k}"));
                        }
                        None => sh.summary.notes.push("plot-fit-skipped".into()),
                    }
                }
                let (x0, y0) = if plot_settings.center {
                    sh.summary.notes.push("plot-centered".into());
                    (
                        (e[0] + e[2]) / 2.0 - printable_w * k / 2.0 - ml * k,
                        (e[1] + e[3]) / 2.0 - printable_h * k / 2.0 - mb * k,
                    )
                } else {
                    (e[0] - pl.corner[0] * k, e[1] - pl.corner[1] * k)
                };
                let b = [x0, y0, x0 + pl.size[0] * k, y0 + pl.size[1] * k];
                sh.frame = Some(b);
                sh.summary.sheet_box = Some(b.map(|v| format!("{v}")));
            } else {
                sh.summary.notes.push("plot-extents-empty".into());
            }
        }
        let frame = sheet.as_ref().and_then(|s| s.frame);
        let sheet_map = sheet.as_ref().and_then(|s| {
            let k = s.per_unit;
            match s.frame.filter(|_| s.flip) {
                Some(b) => Some([-k, 0.0, 0.0, -k, b[0] + b[2], b[1] + b[3]]),
                None => (k != 1.0).then_some([k, 0.0, 0.0, k, 0.0, 0.0]),
            }
        });
        if let Some(m) = sheet_map {
            let [p, q, r, s, u, v] = m;
            let at = |pt: [f64; 2]| [p * pt[0] + q * pt[1] + u, r * pt[0] + s * pt[1] + v];
            for (_, w) in &mut windows {
                if let Window::Drawn { map, rect, ring } = w {
                    let [a, b, c, d, tx, ty] = *map;
                    *map = [
                        p * a + q * c,
                        p * b + q * d,
                        r * a + s * c,
                        r * b + s * d,
                        p * tx + q * ty + u,
                        r * tx + s * ty + v,
                    ];
                    let (lo, hi) = (at([rect[0], rect[1]]), at([rect[2], rect[3]]));
                    *rect = [
                        lo[0].min(hi[0]),
                        lo[1].min(hi[1]),
                        lo[0].max(hi[0]),
                        lo[1].max(hi[1]),
                    ];
                    if let Some(points) = ring {
                        for pt in points.iter_mut() {
                            *pt = at(*pt);
                        }
                    }
                }
            }
        }
        let drop_widths = sheet.as_ref().is_some_and(|s| s.drop_widths);
        let dash_k = sheet.as_ref().map_or(1.0, |s| s.per_unit);
        let ltscale = Some(provider.global_linetype_scale())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(1.0);
        let paper_dashes = provider.paper_space_linetype_scaling();
        let table = plot_style.as_ref().filter(|t| !t.is_stb);
        let mut clipped = [0u64; 4];
        let mut next_id = 0u64;
        let mut through = vec![0u64; windows.len()];
        let mut unreported: Vec<u64> = Vec::new();
        let counting = self.plot_mode;
        let stream_config = sheet
            .as_ref()
            .map_or(unit, |s| s.unit.or(unit))
            .filter(|_| sheet.as_ref().and_then(|s| s.frame).is_none())
            .filter(|_| self.identity.is_none())
            .filter(|_| {
                !items.iter().any(|item| match item {
                    Item::Leaf(f) => f.entity.provenance.class_name == "IMAGE",
                    Item::Model(p, n) => p.decisions.names[p.leaves[*n].class as usize] == "IMAGE",
                    _ => false,
                })
            })
            .zip(self.leaves)
            .map(|(unit, leaves)| WriteConfig {
                unit,
                leaves: Some(leaves),
                producer_version: self.producer_version,
            });
        let stream = stream_config.as_ref().zip(self.spill.as_ref());
        let consumed = std::thread::scope(|scope| {
            let consumer = scope.spawn(|| {
                consume(
                    rx,
                    &sent,
                    observer,
                    counting,
                    stream.map(|(config, spill)| (config, spill, cancel)),
                )
            });
            let mut failure = None;
            for (n, &at) in perm.iter().enumerate() {
                if n.is_multiple_of(BATCH) && cancel.is_cancelled() {
                    failure = Some(PvecConvertError::Cancelled);
                    break;
                }
                let window = via[at].1;
                let model_leaf;
                let model_item;
                let current: &Item<'_> = match &items[at] {
                    Item::Model(p, n) => {
                        model_leaf = p.leaf(*n);
                        model_item = Item::Leaf(&model_leaf);
                        &model_item
                    }
                    other => other,
                };
                let widths = match current {
                    Item::Leaf(f)
                        if matches!(
                            f.entity.provenance.class_name.as_str(),
                            "LWPOLYLINE" | "POLYLINE"
                        ) =>
                    {
                        match (&f.entity.geometry, f.entity.provenance.handle) {
                            (
                                RawGeometry::Polyline {
                                    vertices, closed, ..
                                },
                                Some(h),
                            ) => provider
                                .polyline_widths(h)
                                .and_then(|w| polyline_width::plan(vertices, *closed, &w)),
                            _ => None,
                        }
                    }
                    _ => None,
                };
                let outlined_leaf;
                let outlined;
                let base: &Item<'_> = match (&widths, current) {
                    (Some(Widths::Outline(ring)), Item::Leaf(f)) => {
                        let mut leaf = (*f).clone();
                        if let RawGeometry::Polyline {
                            elevation, normal, ..
                        } = leaf.entity.geometry
                        {
                            leaf.entity.geometry = RawGeometry::Polyline {
                                vertices: ring.clone(),
                                closed: true,
                                elevation,
                                normal,
                            };
                        }
                        outlined_leaf = leaf;
                        outlined = Item::Leaf(&outlined_leaf);
                        &outlined
                    }
                    (_, item) => item,
                };
                let lifted_leaf;
                let lifted;
                let item: &Item<'_> = match (window.map(|k| &windows[k].1), base) {
                    (Some(Window::Drawn { map, .. }), Item::Leaf(f)) => {
                        lifted_leaf = f.through(*map);
                        lifted = Item::Leaf(&lifted_leaf);
                        &lifted
                    }
                    (None, Item::Leaf(f)) if sheet_map.is_some() => {
                        lifted_leaf = f.through(sheet_map.expect("checked in the guard"));
                        lifted = Item::Leaf(&lifted_leaf);
                        &lifted
                    }
                    _ => base,
                };
                let stroke_width = match (&widths, item) {
                    (Some(Widths::Stroke(w)), Item::Leaf(f)) => {
                        let [a, b, c, d, ..] = f.matrix();
                        Some(w * (a * d - b * c).abs().sqrt()).filter(|w| w.is_finite() && *w > 0.0)
                    }
                    _ => None,
                };
                let stand_in;
                let raw: &RawEntity = match item {
                    Item::Leaf(f) => &f.entity,
                    Item::Model(..) => unreachable!("a model leaf is put back together above"),
                    Item::Unplaced(u) => &u.entity,
                    Item::Excluded(x) => {
                        stand_in = stub(
                            x.handle.map(|h| h.get()),
                            &x.class_name,
                            x.block_path.clone(),
                            &x.layer,
                            x.reason.code(),
                        );
                        &stand_in
                    }
                    Item::Skipped(s) => {
                        stand_in = stub(
                            s.insert_handle.map(|h| h.get()),
                            "INSERT",
                            s.block_path.clone(),
                            "",
                            s.reason.code(),
                        );
                        &stand_in
                    }
                };
                let mut done =
                    match classify_item(item, raw, gate, window.map(|k| windows[k].0.handle)) {
                        Ok(done) => done,
                        Err(e) => {
                            failure = Some(e);
                            break;
                        }
                    };
                if sheet.is_some()
                    && window.is_none()
                    && matches!(item, Item::Leaf(_))
                    && raw.provenance.class_name == "VIEWPORT"
                {
                    let decided = raw
                        .provenance
                        .handle
                        .and_then(|h| windows.iter().find(|(v, _)| v.handle == h));
                    let space = |why: &str| {
                        without_geometry(
                            Classification::ignored_by_policy("space", "VIEWPORT"),
                            vec![format!("VIEWPORT: {why}")],
                        )
                    };
                    done = match decided {
                        None => {
                            if let Some(h) = raw.provenance.handle {
                                unreported.push(h.get());
                            }
                            without_geometry(
                                Classification::refused(ReasonCode::ViewNotEnabled, "VIEWPORT"),
                                vec![
                                    "VIEW_NOT_ENABLED (508): the provider reports nothing about this viewport, so it cannot be placed"
                                        .to_owned(),
                                ],
                            )
                        }
                        Some((_, Window::Paper)) => without_geometry(
                            Classification::ignored_by_policy(
                                PolicyReason::PaperView.field(),
                                "VIEWPORT",
                            ),
                            vec![format!(
                                "{}: the sheet's own paper view, not a window onto the model",
                                PolicyReason::PaperView.code()
                            )],
                        ),
                        Some((_, Window::Dropped(why))) => {
                            space(&format!("contributes nothing to a print ({why})"))
                        }
                        Some((_, Window::Drawn { .. })) => space("model space is drawn through it"),
                        Some((_, Window::Refused(why))) => without_geometry(
                            Classification::refused(ReasonCode::ViewNotEnabled, "VIEWPORT"),
                            vec![format!(
                                "VIEW_NOT_ENABLED (508): a viewport this profile cannot map ({why})"
                            )],
                        ),
                    };
                }
                let mut frozen_here = false;
                if let (Some(k), Item::Leaf(f)) = (window, item) {
                    let v = &windows[k].0;
                    let cold = |layer: &str| {
                        v.frozen_layers
                            .iter()
                            .any(|l| l.eq_ignore_ascii_case(layer))
                    };
                    let by_override = |layer: &str| {
                        window_hidden[k]
                            .iter()
                            .any(|l| l.eq_ignore_ascii_case(layer))
                    };
                    let mut overridden = false;
                    let mut parent = "0";
                    let mut through_cold = false;
                    for step in f.entity.provenance.block_path.steps() {
                        if let Some(own) = insert_layers.get(&step.insert_handle.get()) {
                            if !own.eq_ignore_ascii_case("0") {
                                parent = own;
                            }
                            through_cold |= cold(parent);
                            overridden |= cold(parent) && by_override(parent);
                        }
                    }
                    let frozen = through_cold || model_layer(&flat_key(f)).is_some_and(cold);
                    overridden |= model_layer(&flat_key(f))
                        .is_some_and(|layer| cold(layer) && by_override(layer));
                    if frozen {
                        if view_profile.layers.frozen_in_viewport == ViewportFreezeRule::Apply {
                            frozen_here = true;
                            done = without_geometry(
                                Classification::ignored_by_policy(
                                    if overridden {
                                        PolicyReason::LayerOverridden.field()
                                    } else {
                                        "layers.frozen_in_viewport"
                                    },
                                    raw.provenance.class_name.as_str(),
                                ),
                                vec![format!(
                                    "{}: its layer is {} in viewport {:X}",
                                    if overridden {
                                        PolicyReason::LayerOverridden.code()
                                    } else {
                                        PolicyReason::ViewportFrozen.code()
                                    },
                                    if overridden { "hidden" } else { "frozen" },
                                    v.handle.get()
                                )],
                            );
                        } else {
                            done.warnings.push(format!(
                                "{}: its layer is frozen in viewport {:X}, drawn anyway",
                                PolicyReason::ViewportFrozen.code(),
                                v.handle.get()
                            ));
                        }
                    }
                }
                let (clip_box, ring, edge) = match window.map(|k| &windows[k].1) {
                    Some(Window::Drawn { rect, ring, .. }) => (
                        Some(frame.map_or(*rect, |b| {
                            [
                                rect[0].max(b[0]),
                                rect[1].max(b[1]),
                                rect[2].min(b[2]),
                                rect[3].min(b[3]),
                            ]
                        })),
                        ring.as_ref(),
                        "viewport",
                    ),
                    _ => (frame, None, "sheet"),
                };
                let mut more: Vec<Done> = Vec::new();
                let mut generator: u16 = if matches!(widths, Some(Widths::Outline(_))) {
                    GEN_WIDTH_OUTLINE
                } else {
                    0
                };
                let mut whole = window.is_none();
                let mut uncut = true;
                if let (Some(b), Some(bounds), Some(curve), false) = (
                    clip_box,
                    done.geometry.source_bounds(),
                    done.geometry.geometry(),
                    frozen_here,
                ) {
                    let (lo, hi) = (bounds.min(), bounds.max());
                    let class = raw.provenance.class_name.as_str();
                    let outside = |why: &str| {
                        without_geometry(
                            Classification::ignored_by_policy("viewport_clipping", class),
                            vec![format!("{}: {why}", PolicyReason::OutsideViewport.code())],
                        )
                    };
                    let boxed = lo.x >= b[0] && hi.x <= b[2] && lo.y >= b[1] && hi.y <= b[3];
                    type Pieces = (Vec<Normalized2DGeometry>, Option<String>);
                    let mut cut: Option<Result<Pieces, (Done, Option<usize>)>> = None;
                    if b[0] > b[2]
                        || b[1] > b[3]
                        || hi.x < b[0]
                        || lo.x > b[2]
                        || hi.y < b[1]
                        || lo.y > b[3]
                    {
                        cut = Some(Err((
                            outside(&format!("wholly outside the {edge}")),
                            Some(0),
                        )));
                    } else if ring.is_some() || !boxed {
                        let fidelity = done.geometry.fidelity();
                        let degenerate = |e: String| {
                            without_geometry(
                                Classification::refused(ReasonCode::DegenerateGeometry, class),
                                vec![format!(
                                    "{class}: a piece cut at the {edge} edge is degenerate: {e}"
                                )],
                            )
                        };
                        match (ring, ring.is_none().then(|| sheet_cut(curve, b)).flatten()) {
                            (None, Some(pieces)) if pieces.is_empty() => {
                                cut = Some(Err((
                                    outside(&format!("wholly outside the {edge}")),
                                    Some(0),
                                )));
                            }
                            (None, Some(pieces)) => {
                                let line = matches!(curve, Curve::Trimmed(_));
                                let built: Result<Vec<Normalized2DGeometry>, String> = pieces
                                    .iter()
                                    .map(|p| {
                                        if line {
                                            let a = Point2::checked(p[0][0], p[0][1])
                                                .map_err(|e| e.to_string())?;
                                            let z = Point2::checked(p[1][0], p[1][1])
                                                .map_err(|e| e.to_string())?;
                                            let l = Line::new(a, a.vector_to(z))
                                                .map_err(|e| e.to_string())?;
                                            let t = Trimmed::new(
                                                Curve::Line(l),
                                                0.0,
                                                a.distance(z),
                                                true,
                                            )
                                            .map_err(|e| e.to_string())?;
                                            Normalized2DGeometry::from_curve(
                                                Curve::Trimmed(t),
                                                fidelity,
                                            )
                                            .map_err(|e| e.to_string())
                                        } else {
                                            Normalized2DGeometry::polyline(p, fidelity)
                                                .map_err(|e| e.to_string())
                                        }
                                    })
                                    .collect();
                                cut = Some(
                                    built.map(|p| (p, None)).map_err(|e| (degenerate(e), None)),
                                );
                            }
                            _ => {
                                let as_ring = |r: [f64; 4]| {
                                    vec![[r[0], r[1]], [r[2], r[1]], [r[2], r[3]], [r[0], r[3]]]
                                };
                                let rings: Vec<Vec<[f64; 2]>> = match ring {
                                    Some(r) => std::iter::once(r.clone())
                                        .chain(frame.map(as_ring))
                                        .collect(),
                                    None => vec![as_ring(b)],
                                };
                                let mut current = vec![curve.clone()];
                                let mut split = false;
                                let mut tolerance: Option<f64> = None;
                                let mut refused: Option<(Done, Option<usize>)> = None;
                                'rings: for r in &rings {
                                    let points: Result<Vec<Point2>, _> =
                                        r.iter().map(|q| Point2::checked(q[0], q[1])).collect();
                                    let points = match points {
                                        Ok(p) => p,
                                        Err(e) => {
                                            refused = Some((degenerate(e.to_string()), None));
                                            break;
                                        }
                                    };
                                    let mut next = Vec::with_capacity(current.len());
                                    for c in std::mem::take(&mut current) {
                                        match clip_curve(&c, &points) {
                                            Ok(CurveClip::Inside) => next.push(c),
                                            Ok(CurveClip::Outside) => split = true,
                                            Ok(CurveClip::Split {
                                                pieces,
                                                fidelity,
                                                parameter_tolerance,
                                            }) => {
                                                split = true;
                                                if fidelity == FidelityClass::SupportedEquivalent {
                                                    tolerance = Some(
                                                        tolerance
                                                            .unwrap_or(0.0)
                                                            .max(parameter_tolerance),
                                                    );
                                                }
                                                next.extend(pieces);
                                            }
                                            Err(CurveClipError::Unsupported(kind)) => {
                                                let bx = c.bounds().ok();
                                                let outline = bx.and_then(|bx| {
                                                    let (l, h) = (bx.min(), bx.max());
                                                    let corners = [
                                                        Point2::new(l.x, l.y),
                                                        Point2::new(h.x, l.y),
                                                        Point2::new(h.x, h.y),
                                                        Point2::new(l.x, h.y),
                                                        Point2::new(l.x, l.y),
                                                    ];
                                                    Polyline::new(corners.to_vec())
                                                        .ok()
                                                        .map(Curve::Polyline)
                                                });
                                                match outline.map(|o| clip_curve(&o, &points)) {
                                                    Some(Ok(CurveClip::Inside)) => {
                                                        next.push(c);
                                                        continue;
                                                    }
                                                    Some(Ok(CurveClip::Outside))
                                                        if bx.is_some_and(|bx| {
                                                            let (l, h) = (bx.min(), bx.max());
                                                            !points.iter().any(|q| {
                                                                q.x >= l.x
                                                                    && q.x <= h.x
                                                                    && q.y >= l.y
                                                                    && q.y <= h.y
                                                            })
                                                        }) =>
                                                    {
                                                        split = true;
                                                        continue;
                                                    }
                                                    _ => {}
                                                }
                                                let what = if kind == CurveKind::RationalBSpline {
                                                    "a rational spline".to_owned()
                                                } else {
                                                    format!("a {kind:?}")
                                                };
                                                refused = Some((
                                                    without_geometry(
                                                        Classification::refused(
                                                            ReasonCode::ViewNotEnabled,
                                                            class,
                                                        ),
                                                        vec![format!(
                                                            "VIEW_NOT_ENABLED (508): the curve crosses the {edge} edge, and {what} is not cut exactly yet"
                                                        )],
                                                    ),
                                                    Some(1),
                                                ));
                                                break 'rings;
                                            }
                                            Err(e) => {
                                                refused = Some((degenerate(e.to_string()), None));
                                                break 'rings;
                                            }
                                        }
                                    }
                                    current = next;
                                }
                                cut = match refused {
                                    Some(d) => Some(Err(d)),
                                    None if !split => None,
                                    None if current.is_empty() => Some(Err((
                                        outside(&format!("outside the {edge}")),
                                        Some(0),
                                    ))),
                                    None => {
                                        let fidelity = if tolerance.is_some() {
                                            fidelity.max(FidelityClass::SupportedEquivalent)
                                        } else {
                                            fidelity
                                        };
                                        let note = tolerance.map(|t| {
                                            format!(
                                                "{class}: cut at the {edge} edge by knot insertion, parameter tolerance {t:e}"
                                            )
                                        });
                                        let built: Result<Vec<Normalized2DGeometry>, String> =
                                            current
                                                .into_iter()
                                                .map(|c| {
                                                    Normalized2DGeometry::from_curve(c, fidelity)
                                                        .map_err(|e| e.to_string())
                                                })
                                                .collect();
                                        Some(
                                            built
                                                .map(|p| (p, note))
                                                .map_err(|e| (degenerate(e), None)),
                                        )
                                    }
                                };
                            }
                        }
                    }
                    match cut {
                        None => {}
                        Some(Err((d, counter))) => {
                            whole = false;
                            uncut = false;
                            if let Some(k) = counter {
                                clipped[k] += 1;
                            }
                            done = d;
                        }
                        Some(Ok((records, note))) => {
                            whole = false;
                            uncut = false;
                            clipped[2] += 1;
                            clipped[3] += records.len() as u64;
                            let mut gated_pieces = Vec::with_capacity(records.len());
                            for r in records {
                                match gated(r, &raw.provenance, gate) {
                                    Ok(mut d) => {
                                        d.warnings.extend(note.clone());
                                        gated_pieces.push(d);
                                    }
                                    Err(e) => {
                                        failure = Some(e);
                                        break;
                                    }
                                }
                            }
                            if failure.is_some() {
                                break;
                            }
                            let mut it = gated_pieces.into_iter();
                            if let Some(first) = it.next() {
                                done = first;
                            }
                            more = it.collect();
                            generator |= GEN_VIEWPORT_PIECE;
                        }
                    }
                }
                let monochrome = self.monochrome;
                let effective_aci = match paint_for(&raw.provenance, &raw.style) {
                    Some(LeafPaint::Colour(SourceColour::Aci(i))) if table.is_some() => Some(i),
                    _ => None,
                };
                let base_input = || {
                    let mut input = dwg_style_input(&raw.style, true);
                    input.linetype_scale *= ltscale
                        * match window.map(|k| &windows[k].1) {
                            Some(Window::Drawn { map, .. }) if !paper_dashes => {
                                map[0].hypot(map[1])
                            }
                            _ => dash_k,
                        };
                    if let (Some(t), Some(aci)) = (table, effective_aci) {
                        let style = t.aci_entries[usize::from(aci)].lineweight;
                        if let Some(mm) = usize::from(style)
                            .checked_sub(1)
                            .filter(|_| style != 255)
                            .and_then(|i| t.lineweights.get(i))
                        {
                            let mm = if t.apply_factor {
                                mm * t.scale_factor.max(0.0)
                            } else {
                                *mm
                            };
                            input.lineweight = Some(DwgLineweight::Hundredths(
                                (f64::from(mm) * 100.0).round() as i16,
                            ));
                        }
                        let size = f64::from(t.aci_entries[usize::from(aci)].linepattern_size);
                        let pattern = match t.aci_entries[usize::from(aci)].linetype {
                            0 => Some(Vec::new()),
                            1 => Some(vec![size, -size / 2.0]),
                            2 => Some(vec![0.0, -size / 2.0]),
                            3 => Some(vec![size, -size / 4.0, 0.0, -size / 4.0]),
                            _ => None,
                        };
                        if let Some(p) = pattern {
                            input.linetype_scale = 1.0;
                            input.linetype_name = None;
                            input.linetype_elements = Some(p).filter(|p| !p.is_empty());
                        }
                    }
                    if monochrome {
                        input.lineweight = Some(DwgLineweight::Hundredths(25));
                    }
                    input
                };
                let split_arcs = *arc_sides
                    && std::iter::once(&done).chain(more.iter()).any(|d| {
                        matches!(
                            d.geometry.geometry(),
                            Some(Curve::Composite(c))
                                if c.segments().iter().any(|s| !matches!(s, Curve::Polyline(_)))
                        )
                    });
                if !frozen_here
                    && matches!(raw.geometry, RawGeometry::Polyline { .. })
                    && (matches!(
                        raw.provenance.class_name.as_str(),
                        "LWPOLYLINE" | "POLYLINE"
                    ) || proxy_classes.contains(&raw.provenance.class_name)
                        || pass
                            .as_ref()
                            .is_some_and(|m| m.proxy_classes.contains(&raw.provenance.class_name)))
                    && (split_arcs
                        || (components.line_style
                            && (table.is_some()
                                || dwg_style_input(&raw.style, true)
                                    .linetype_elements
                                    .is_some())
                            && raw
                                .provenance
                                .handle
                                .is_some_and(|h| !provider.polyline_linetype_generation(h))))
                {
                    let centre: Option<Vec<f64>> = if uncut {
                        let input = base_input();
                        let mut pattern: Vec<f64> = Vec::new();
                        for e in input.linetype_elements.iter().flatten() {
                            let pen_down = *e >= 0.0 || e.is_nan();
                            if pen_down != pattern.len().is_multiple_of(2) {
                                pattern.push(0.0);
                            }
                            pattern.push(e.abs() * input.linetype_scale);
                        }
                        let n = pattern.len();
                        let period: f64 = pattern.iter().sum();
                        (n >= 2
                            && n.is_multiple_of(2)
                            && pattern[0] > 0.0
                            && pattern[n - 2] > 0.0
                            && period.is_finite()
                            && period > 0.0)
                            .then_some(pattern)
                    } else {
                        None
                    };
                    let centred = |piece: Done| -> Result<Vec<Done>, PvecConvertError> {
                        let Some(pattern) = &centre else {
                            return Ok(vec![piece]);
                        };
                        let Some(Curve::Polyline(pl)) = piece.geometry.geometry() else {
                            return Ok(vec![piece]);
                        };
                        let [a, b] = pl.vertices() else {
                            return Ok(vec![piece]);
                        };
                        let side = (b.x - a.x).hypot(b.y - a.y);
                        let period: f64 = pattern.iter().sum();
                        let gap = pattern[pattern.len() - 1];
                        let periods = ((side + gap) / period + 1e-9).floor();
                        let half = (side - (periods * period - gap)) / 2.0;
                        if !(side.is_finite() && periods >= 1.0 && half > 1e-9 * side.max(1.0)) {
                            return Ok(vec![piece]);
                        }
                        let t = half / side;
                        let at = |t: f64| {
                            let mut q = *a;
                            q.x = a.x + (b.x - a.x) * t;
                            q.y = a.y + (b.y - a.y) * t;
                            q
                        };
                        let fidelity = piece.geometry.fidelity();
                        let parts: Option<Vec<Normalized2DGeometry>> =
                            [(0.0, t), (t, 1.0 - t), (1.0 - t, 1.0)]
                                .into_iter()
                                .map(|(from, to)| {
                                    let line = Polyline::new(vec![at(from), at(to)]).ok()?;
                                    Normalized2DGeometry::from_curve(
                                        Curve::Polyline(line),
                                        fidelity,
                                    )
                                    .ok()
                                })
                                .collect();
                        let Some(parts) = parts else {
                            return Ok(vec![piece]);
                        };
                        let mut out = Vec::with_capacity(3);
                        for (k, part) in parts.into_iter().enumerate() {
                            let mut one = gated(part, &raw.provenance, gate)?;
                            one.solid = k != 1;
                            if k == 0 {
                                one.warnings.extend(piece.warnings.clone());
                            }
                            out.push(one);
                        }
                        Ok(out)
                    };
                    let mut restarted: Vec<Done> = Vec::new();
                    for d in std::iter::once(done).chain(std::mem::take(&mut more)) {
                        let sides: Vec<Curve> = match d.geometry.geometry() {
                            Some(Curve::Polyline(p)) => p
                                .vertices()
                                .windows(2)
                                .filter_map(|w| Polyline::new(w.to_vec()).ok().map(Curve::Polyline))
                                .collect(),
                            Some(Curve::Composite(c)) => c
                                .segments()
                                .iter()
                                .flat_map(|s| match s {
                                    Curve::Polyline(p) => p
                                        .vertices()
                                        .windows(2)
                                        .filter_map(|w| {
                                            Polyline::new(w.to_vec()).ok().map(Curve::Polyline)
                                        })
                                        .collect(),
                                    other => vec![other.clone()],
                                })
                                .collect(),
                            _ => Vec::new(),
                        };
                        let fidelity = d.geometry.fidelity();
                        let built: Result<Vec<Normalized2DGeometry>, _> = sides
                            .into_iter()
                            .map(|c| Normalized2DGeometry::from_curve(c, fidelity))
                            .collect();
                        match built {
                            Ok(parts)
                                if parts.len() > 1
                                    || (split_arcs
                                        && matches!(
                                            d.geometry.geometry(),
                                            Some(Curve::Composite(_))
                                        )) =>
                            {
                                for (k, part) in parts.into_iter().enumerate() {
                                    match gated(part, &raw.provenance, gate) {
                                        Ok(mut piece) => {
                                            if k == 0 {
                                                piece.warnings.extend(d.warnings.clone());
                                            }
                                            match centred(piece) {
                                                Ok(v) => restarted.extend(v),
                                                Err(e) => {
                                                    failure = Some(e);
                                                    break;
                                                }
                                            }
                                        }
                                        Err(e) => {
                                            failure = Some(e);
                                            break;
                                        }
                                    }
                                }
                                if failure.is_some() {
                                    break;
                                }
                            }
                            _ => match centred(d) {
                                Ok(v) => restarted.extend(v),
                                Err(e) => {
                                    failure = Some(e);
                                    break;
                                }
                            },
                        }
                    }
                    if failure.is_some() {
                        break;
                    }
                    let mut it = restarted.into_iter();
                    done = it.next().expect("a polyline leaves at least one record");
                    more = it.collect();
                    generator |= GEN_SEGMENT_SPLIT;
                }
                let mut pending: Option<Body> = None;
                let mut mask_here = false;
                let mut mask_paper = false;
                let class_name = raw.provenance.class_name.as_str();
                let dimension = is_dimension_class(class_name);
                let (text_class, fill_class) = (
                    dimension
                        || matches!(
                            class_name,
                            "TEXT" | "MTEXT" | "ATTDEF" | "MULTILEADER" | "TOLERANCE"
                        ),
                    matches!(class_name, "HATCH" | "SOLID" | "WIPEOUT"),
                );
                if annotate
                    && matches!(item, Item::Leaf(_))
                    && matches!(raw.geometry, RawGeometry::Unmapped { .. })
                    && ((text_class && !*want_texts) || (fill_class && !*want_fills))
                {
                    let (class, choice) = (
                        raw.provenance.class_name.as_str(),
                        if text_class { "texts" } else { "fills" },
                    );
                    done.warnings
                        .push(format!("{class}: not carried, {choice} are off"));
                }
                if !frozen_here
                    && matches!(item, Item::Leaf(_))
                    && matches!(raw.geometry, RawGeometry::Unmapped { .. })
                    && is_solid_class(class_name)
                {
                    let note = format!("solid-not-drawn {class_name}");
                    if !picture_notes.contains(&note) {
                        picture_notes.push(note);
                    }
                }
                if !*ole_previews
                    && class_name == "OLE2FRAME"
                    && !frozen_here
                    && matches!(item, Item::Leaf(_))
                    && matches!(raw.geometry, RawGeometry::Unmapped { .. })
                {
                    ole_off += 1;
                }
                let ole_here = ((class_name == "OLE2FRAME"
                    || proxy_classes.contains(class_name)
                    || pass
                        .as_ref()
                        .is_some_and(|m| m.proxy_classes.contains(class_name)))
                    && !frozen_here
                    && matches!(item, Item::Leaf(_))
                    && matches!(raw.geometry, RawGeometry::Unmapped { .. }))
                .then(|| {
                    let key = leaf_key_of(&raw.provenance);
                    ole_drawn
                        .get(&key)
                        .or_else(|| pass.as_ref().and_then(|p| p.ole.get(&key)))
                })
                .flatten();
                let ole_wanted = |r: &Annotation| match r {
                    Annotation::Text { .. } => *want_texts,
                    _ => *want_fills,
                };
                let ole_runs = annotate && ole_here.is_some_and(|d| d.runs.iter().any(ole_wanted));
                if annotate
                    && !frozen_here
                    && let Item::Leaf(f) = item
                    && matches!(raw.geometry, RawGeometry::Unmapped { .. })
                    && (ole_runs || (text_class && *want_texts) || (fill_class && *want_fills))
                {
                    let class = raw.provenance.class_name.as_str();
                    let keep = |p: [f64; 2]| {
                        clip_box.is_none_or(|b| {
                            p[0] >= b[0] && p[0] <= b[2] && p[1] >= b[1] && p[1] <= b[3]
                        }) && ring.is_none_or(|r| {
                            let mut inside = false;
                            for (i, a) in r.iter().enumerate() {
                                let b = &r[(i + 1) % r.len()];
                                if (a[1] > p[1]) != (b[1] > p[1])
                                    && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0]
                                {
                                    inside = !inside;
                                }
                            }
                            inside
                        })
                    };
                    let cut_to = if ring.is_none() { clip_box } else { None };
                    let made = match ole_here {
                        Some(d) if ole_runs => annotation::map_runs(
                            f,
                            d.runs.iter().filter(|r| ole_wanted(r)).cloned().collect(),
                            &keep,
                            cut_to,
                        ),
                        _ => raw
                            .provenance
                            .handle
                            .and_then(|h| match raw.provenance.block_path.steps().last() {
                                Some(via) if class == "ATTDEF" => {
                                    provider.inserted_attribute(h, via.insert_handle)
                                }
                                _ => shape_texts
                                    .get(&h.get())
                                    .or_else(|| pass.as_ref().and_then(|p| p.texts.get(&h.get())))
                                    .cloned()
                                    .or_else(|| provider.annotation(h)),
                            })
                            .ok_or("it draws nothing the provider can report")
                            .and_then(|a| {
                                let mask = (class == "MTEXT" || dimension)
                                    .then_some(raw.provenance.handle)
                                    .flatten()
                                    .and_then(|h| provider.text_background(h))
                                    .and_then(|(scale, colour)| {
                                        let paper = colour.is_none() || self.monochrome;
                                        mask_here = true;
                                        mask_paper = paper;
                                        text_mask(&a, scale, colour.filter(|_| !paper))
                                    })
                                    .or_else(|| {
                                        let colour = (class == "HATCH")
                                            .then_some(raw.provenance.handle)
                                            .flatten()
                                            .and_then(|h| provider.hatch_background(h))?;
                                        let Annotation::Fill {
                                            rings,
                                            elevation,
                                            normal,
                                            pattern: Some(_),
                                            ..
                                        } = &a
                                        else {
                                            return None;
                                        };
                                        mask_here = true;
                                        Some(Annotation::Fill {
                                            rings: rings.clone(),
                                            elevation: *elevation,
                                            normal: *normal,
                                            pattern: None,
                                            rgba: if self.monochrome {
                                                0xFFFF_FFFF
                                            } else {
                                                colour
                                            },
                                            unread_loops: 0,
                                            pattern_lines: Vec::new(),
                                        })
                                    });
                                match mask {
                                    Some(m) => annotation::map_runs(f, vec![m, a], &keep, cut_to),
                                    None => annotation::map(f, a, &keep, cut_to),
                                }
                            }),
                    };
                    let made_clipped = matches!(made, Err(annotation::CLIPPED));
                    let carried = match made {
                        Ok((carriers, body)) => carriers
                            .into_iter()
                            .map(|c| classify_leaf(&f.carrying(c), gate, None))
                            .collect::<Result<Vec<_>, _>>()
                            .map(|pieces| {
                                pieces
                                    .iter()
                                    .all(|d| d.geometry.geometry().is_some())
                                    .then_some((pieces, body))
                            }),
                        Err(annotation::CLIPPED) => Ok(None),
                        Err(why) => {
                            let why = match &raw.geometry {
                                RawGeometry::Unmapped { reason } if dimension => reason.as_str(),
                                _ => why,
                            };
                            done.warnings.push(format!("{class}: not carried, {why}"));
                            Ok(None)
                        }
                    };
                    match carried {
                        Err(e) => {
                            failure = Some(e);
                            break;
                        }
                        Ok(Some((mut pieces, mut body))) => {
                            if let (Some(h), Body::Text(lines)) = (raw.provenance.handle, &mut body)
                                && let Some(style) = provider.text_style(h)
                            {
                                if let Some(Err(e)) = font_set.as_mut().map(|set| set.face(&style))
                                {
                                    failure = Some(PvecConvertError::PlotFile(e));
                                    break;
                                }
                                for line in lines.iter_mut() {
                                    line.style = Some(style.clone());
                                }
                            }
                            let left_out = match class {
                                _ if dimension => Some(
                                    "its block is missing, so its text is rebuilt from the measurement and nothing else is drawn",
                                ),
                                _ => None,
                            };
                            for piece in &mut pieces {
                                piece.classification =
                                    Classification::supported(Basis::Equivalent, class);
                                piece.warnings.push(format!(
                                    "{class}: carried in a PVec stream, on hidden geometry"
                                ));
                                if let Some(why) = left_out {
                                    piece.warnings.push(format!("{class}: {why}"));
                                }
                            }
                            *annotation_counts
                                .entry(format!("{class}.mapped"))
                                .or_default() += 1;
                            pending = Some(body);
                            let mut it = pieces.into_iter();
                            done = it.next().expect("a mapped annotation has a carrier");
                            more = it.collect();
                            generator |= if raw.provenance.class_name == "HATCH" {
                                GEN_HATCH_LOOP
                            } else {
                                GEN_TEXT_CARRIER
                            };
                        }
                        Ok(None) if made_clipped => {
                            *annotation_counts
                                .entry(format!("{class}.clipped"))
                                .or_default() += 1;
                        }
                        Ok(None) => {
                            *annotation_counts
                                .entry(format!("{class}.unmapped"))
                                .or_default() += 1;
                        }
                    }
                }
                if let (Some(sup), Item::Leaf(f), false) = (support.as_mut(), item, frozen_here)
                    && raw.provenance.class_name == "IMAGE"
                    && matches!(raw.geometry, RawGeometry::Unmapped { .. })
                    && let Some(frame) = raw.provenance.handle.and_then(|h| provider.image_frame(h))
                {
                    let named = frame
                        .file_name
                        .rsplit(['\\', '/'])
                        .next()
                        .unwrap_or_default();
                    let left = dwg_image::MAX_TOTAL_PIXELS.saturating_sub(placed_pixels);
                    let unloaded = !frame.loaded;
                    let placed = if unloaded {
                        Err("its definition is unloaded".to_owned())
                    } else if rasters.len() >= dwg_image::MAX_IMAGES {
                        Err(format!(
                            "the conversion already placed {} images",
                            dwg_image::MAX_IMAGES
                        ))
                    } else {
                        dwg_image::place(
                            &frame,
                            |p| f.map_point(p),
                            sup,
                            clip_box,
                            ring.map(Vec::as_slice),
                            left,
                        )
                    };
                    match placed {
                        Ok(pyramid) => {
                            placed_pixels += u64::from(pyramid.width) * u64::from(pyramid.height);
                            rasters.push(pyramid);
                            raster_rank.push(paint_rank.as_ref().map_or(0, |r| r[at]));
                            done.warnings
                                .push(format!("IMAGE: placed as a raster from {named}"));
                        }
                        Err(why) => {
                            let note = if unloaded {
                                format!("image-unloaded {named}")
                            } else {
                                format!("image-not-placed {named}")
                            };
                            if !picture_notes.contains(&note) {
                                picture_notes.push(note);
                            }
                            done.warnings
                                .push(format!("IMAGE: not drawn, {why} ({named})"));
                        }
                    }
                }
                if support.is_none()
                    && matches!(item, Item::Leaf(_))
                    && !frozen_here
                    && raw.provenance.class_name == "IMAGE"
                    && matches!(raw.geometry, RawGeometry::Unmapped { .. })
                    && let Some(frame) = raw.provenance.handle.and_then(|h| provider.image_frame(h))
                {
                    let named = frame
                        .file_name
                        .rsplit(['\\', '/'])
                        .next()
                        .unwrap_or_default();
                    let note = format!("image-not-placed {named}");
                    if !picture_notes.contains(&note) {
                        picture_notes.push(note);
                    }
                }
                if let Some(d) = ole_here {
                    for note in d.notes.iter().filter(|n| n.starts_with("proxy-graphics-")) {
                        if !picture_notes.contains(note) {
                            picture_notes.push(note.clone());
                        }
                    }
                    if d.notes
                        .iter()
                        .any(|n| n.starts_with("OLE2FRAME: not drawn"))
                        && !picture_notes.iter().any(|n| n == "ole-preview-not-drawn")
                    {
                        picture_notes.push("ole-preview-not-drawn".to_owned());
                    }
                    done.warnings.extend(d.notes.iter().cloned());
                    if !d.runs.is_empty() && !ole_runs {
                        done.warnings.push(
                            "OLE2FRAME: its cells and text are not carried, texts and fills are off"
                                .to_owned(),
                        );
                    }
                    if class_name == UNDERLAY_IMAGE {
                        done.warnings
                            .extend(d.notes.iter().map(|n| format!("PDFUNDERLAY: {n}")));
                    }
                }
                if let (Some(d), Item::Leaf(f)) = (ole_here, item)
                    && let Some((frame, bytes, dib)) = &d.picture
                {
                    let left = dwg_image::MAX_TOTAL_PIXELS.saturating_sub(placed_pixels);
                    if let Ok(px) = ole_preview::pixels(bytes, *dib)
                        && let Err(e) = over(
                            "ole preview",
                            px.saturating_mul(4).saturating_add(bytes.len() as u64),
                        )
                    {
                        failure = Some(e);
                        break;
                    }
                    let placed = if rasters.len() >= dwg_image::MAX_IMAGES {
                        Err(format!(
                            "the conversion already placed {} images",
                            dwg_image::MAX_IMAGES
                        ))
                    } else {
                        ole_preview::place(
                            frame,
                            bytes,
                            *dib,
                            |p| f.map_point(p),
                            clip_box,
                            ring.map(Vec::as_slice),
                            left,
                        )
                    };
                    match placed {
                        Ok(pyramid) => {
                            placed_pixels += u64::from(pyramid.width) * u64::from(pyramid.height);
                            rasters.push(pyramid);
                            raster_rank.push(paint_rank.as_ref().map_or(0, |r| r[at]));
                            done.warnings.push(if class_name == UNDERLAY_IMAGE {
                                "PDFUNDERLAY: placed as a raster from its page".to_owned()
                            } else {
                                "OLE2FRAME: placed as a raster from its preview".to_owned()
                            });
                        }
                        Err(why) if class_name == UNDERLAY_IMAGE => {
                            let note = d.notes.first().cloned().unwrap_or_default();
                            if !picture_notes.contains(&note) {
                                picture_notes.push(note);
                            }
                            done.warnings
                                .push(format!("PDFUNDERLAY: picture not drawn, {why}"));
                        }
                        Err(why) => {
                            if !picture_notes.iter().any(|n| n == "ole-preview-not-drawn") {
                                picture_notes.push("ole-preview-not-drawn".to_owned());
                            }
                            done.warnings.push(format!("OLE2FRAME: not drawn, {why}"));
                        }
                    }
                }
                let mut carried_ids: Vec<EntityId> = Vec::new();
                let mut stop = false;
                for done in std::iter::once(done).chain(more) {
                    let mut diagnostic =
                        entity_diagnostic(item, raw, &done.classification, &layout.name);
                    if let Some(d) = &mut diagnostic {
                        d.source = Some(source_name.clone());
                    }
                    let id = EntityId::at(next_id);
                    next_id += 1;
                    if let Some(r) = &paint_rank {
                        id_rank.push(r[at]);
                    }
                    if pending.is_some() {
                        carried_ids.push(id);
                    }
                    if let (Some(rules), Item::Leaf(f), true) = (&rules, item, whole) {
                        match &raw.geometry {
                            RawGeometry::Line { start, end }
                                if done.geometry.geometry().is_some() =>
                            {
                                let class = rules.classify(raw).class;
                                let edge = WallEdge {
                                    entity: id,
                                    start: f.map_point(*start),
                                    end: f.map_point(*end),
                                };
                                if class == ElementClass::Wall {
                                    walls.push(edge);
                                } else if class != ElementClass::Column && lines.len() <= MAX_EDGES
                                {
                                    lines.push(edge);
                                }
                            }
                            RawGeometry::Unmapped { .. }
                                if matches!(
                                    raw.provenance.class_name.as_str(),
                                    "TEXT" | "MTEXT"
                                ) =>
                            {
                                let anchor =
                                    raw.provenance.handle.and_then(|h| provider.text_anchor(h));
                                if let Some((text, at)) =
                                    anchor.filter(|(t, _)| !t.trim().is_empty())
                                {
                                    labels.push(RoomLabel {
                                        at: f.map_point(at),
                                        text: text.trim().to_owned(),
                                    });
                                }
                            }
                            _ => {}
                        }
                    }
                    let side = (*components != StreamSelection::NONE
                        && done.geometry.geometry().is_some())
                    .then(|| {
                        let (style, bad_style, own_colour) = if pending.is_some() {
                            let c = LineStyleComponent::new(id, None, None, false).ok();
                            let bad = c.is_none();
                            (c, bad, false)
                        } else if components.line_style {
                            let mut input = base_input();
                            if done.solid {
                                input.linetype_elements = Some(Vec::new());
                            }
                            if drop_widths {
                                input.lineweight = None;
                            }
                            let mut c = dwg_line_style(id, &input).ok();
                            if let (Some(c), Some(w)) = (c.as_mut(), stroke_width) {
                                c.width = Some(StrokeWidth::Width(w));
                            }
                            let bad = c.is_none();
                            (c, bad, input.colour_index.is_some())
                        } else {
                            (None, false, false)
                        };
                        let leaf_paint = if components.stroke_paint
                            && matches!(pending, None | Some(Body::Text(_)))
                        {
                            paint_for(&raw.provenance, &raw.style)
                        } else {
                            None
                        };
                        let paint = match leaf_paint {
                            Some(LeafPaint::Colour(c)) => paint_word(c).map(|word| {
                                let (Some(t), Some(aci)) = (table, effective_aci) else {
                                    return word;
                                };
                                let [r, g, b, _] = word.to_be_bytes();
                                let [r, g, b] = t.resolve_color(aci).map_or([r, g, b], |c| {
                                    c.map(|v| (v * 255.0).round().clamp(0.0, 255.0) as u8)
                                });
                                let s = f64::from(t.resolve_screening(aci));
                                let [r, g, b] = [r, g, b]
                                    .map(|c| (255.0 - (255.0 - f64::from(c)) * s).round() as u8);
                                u32::from_be_bytes([r, g, b, 255])
                            }),
                            _ => None,
                        };
                        Side {
                            stub: ProvenanceStub {
                                handle: raw.provenance.handle,
                                class_name: String::new(),
                                block_path: raw.provenance.block_path.steps().first().map_or_else(
                                    crate::pvec::InstancePath::root,
                                    |s| {
                                        crate::pvec::InstancePath::root()
                                            .child(String::new(), s.insert_handle)
                                    },
                                ),
                                layer: match item {
                                    Item::Leaf(f) => {
                                        let key = flat_key(f);
                                        decisions
                                            .layer_name(&key)
                                            .or_else(|| model_layer(&key))
                                            .map(str::to_owned)
                                    }
                                    _ => None,
                                }
                                .unwrap_or_else(|| raw.provenance.layer.clone()),
                            },
                            style,
                            paint,
                            colour_ignored: if !components.stroke_paint {
                                own_colour
                            } else {
                                match leaf_paint {
                                    Some(LeafPaint::Unresolved) => true,
                                    Some(LeafPaint::Colour(_)) => paint.is_none(),
                                    _ => false,
                                }
                            },
                            bad_style,
                            viewport: window.map(|k| windows[k].0.handle),
                        }
                    });
                    if let Some(k) = window
                        && done.geometry.geometry().is_some()
                    {
                        through[k] += 1;
                    }
                    let key = keyed
                        .then(|| {
                            entity_key(
                                window.map(|k| windows[k].0.handle),
                                &raw.provenance,
                                generator,
                                0,
                            )
                        })
                        .filter(|_| done.geometry.geometry().is_some());
                    #[cfg(feature = "pvec-raster-thumbnail")]
                    let ink = ink_layers.as_ref().map(|layers| {
                        match (pending.is_some(), raw.style.lineweight.present()) {
                            (true, _) => INK_HIDDEN,
                            (false, Some(SourceLineweight::Hundredths(h))) => (*h).min(2000),
                            _ => layers
                                .get(raw.provenance.layer.as_str())
                                .copied()
                                .unwrap_or(INK_UNSET),
                        }
                    });
                    #[cfg(not(feature = "pvec-raster-thumbnail"))]
                    let ink: Option<u16> = None;
                    let outcome = Outcome {
                        id,
                        key,
                        handle: raw.provenance.handle.map(|h| h.get()),
                        viewport: window.map(|k| windows[k].0.handle.get()),
                        done,
                        diagnostic,
                        side,
                        ink,
                    };
                    if tx.send(outcome).is_err() {
                        stop = true;
                        break;
                    }
                    sent.fetch_add(1, Ordering::Release);
                }
                match pending {
                    Some(Body::Text(lines)) => texts.extend(carried_ids.into_iter().zip(lines)),
                    Some(Body::Runs(parts)) => {
                        let mut ids = carried_ids.into_iter();
                        for (n, part) in parts {
                            let mine: Vec<EntityId> = ids.by_ref().take(n).collect();
                            match part {
                                Body::Text(lines) => texts.extend(mine.into_iter().zip(lines)),
                                Body::Fill(mut f) => {
                                    let mask = std::mem::take(&mut mask_here);
                                    f.background = mask;
                                    f.paper = mask && mask_paper;
                                    fills.push((mine, f));
                                }
                                Body::Runs(_) => {}
                            }
                        }
                    }
                    Some(Body::Fill(mut f)) => {
                        f.background = raw.provenance.class_name == "WIPEOUT";
                        f.paper = f.background;
                        if self.plot_mode
                            && raw.provenance.handle.is_some_and(|h| h.get() >> 61 == 1)
                        {
                            f.background = true;
                            if self.monochrome {
                                f.rgba &= 0xFF;
                            }
                        }
                        if let (Some(t), Some(LeafPaint::Colour(SourceColour::Aci(aci)))) = (
                            table.filter(|_| !f.background),
                            paint_for(&raw.provenance, &raw.style),
                        ) {
                            let [r, g, b, a] = f.rgba.to_be_bytes();
                            let [r, g, b] = t.resolve_color(aci).map_or([r, g, b], |c| {
                                c.map(|v| (v * 255.0).round().clamp(0.0, 255.0) as u8)
                            });
                            let s = f64::from(t.resolve_screening(aci));
                            let [r, g, b] = [r, g, b]
                                .map(|c| (255.0 - (255.0 - f64::from(c)) * s).round() as u8);
                            f.rgba = u32::from_be_bytes([r, g, b, a]);
                        }
                        fills.push((carried_ids, f));
                    }
                    None => {}
                }
                if stop {
                    break;
                }
            }
            drop(tx);
            let consumed = consumer.join().expect("the consumer thread does not panic");
            failure.map_or(Ok(consumed), Err)
        })?;
        let mut links: Vec<PendingLink> = Vec::new();
        if *hyperlinks {
            let base = provider.hyperlink_base();
            let mut written: BTreeMap<u64, Vec<EntityId>> = BTreeMap::new();
            for (id, side) in &consumed.sides.rows {
                if let Some(h) = side.handle() {
                    written.entry(h).or_default().push(*id);
                }
            }
            let mut capped = 0u64;
            for (handle, entities) in written {
                let Some(link) = provider.hyperlink(crate::cad::ItemHandle::new(handle)) else {
                    continue;
                };
                if link.uri.trim().is_empty() {
                    continue;
                }
                match hyperlink::target(&link.uri, &base) {
                    Ok(_) if links.len() >= hyperlink::MAX_PER_PAGE => capped += 1,
                    Ok(uri) => {
                        let mut description = link.description;
                        let mut end = description.len().min(hyperlink::MAX_DESCRIPTION);
                        while !description.is_char_boundary(end) {
                            end -= 1;
                        }
                        description.truncate(end);
                        links.push(PendingLink {
                            uri,
                            description,
                            entities,
                        });
                    }
                    Err(why) => {
                        let note = format!("hyperlink-refused {why}");
                        if !picture_notes.contains(&note) {
                            picture_notes.push(note);
                        }
                    }
                }
            }
            if capped > 0 {
                picture_notes.push(format!("hyperlinks-capped {capped}"));
            }
        }
        let encountered = next_id;
        if ole_off > 0 {
            picture_notes.push(format!("ole-previews-off {ole_off}"));
        }
        if let Some(set) = &font_set {
            picture_notes.extend(set.notes().iter().cloned());
        }
        for n in shape_ctx.notes {
            if !picture_notes.contains(&n) {
                picture_notes.push(n);
            }
        }
        for n in self
            .xref_note
            .lock()
            .expect("the xref note is not poisoned")
            .notes
            .iter()
        {
            if !picture_notes.contains(n) {
                picture_notes.push(n.clone());
            }
        }
        let sheet = sheet.map(|mut s| {
            let layout = s.summary.layout.clone();
            for note in picture_notes
                .into_iter()
                .chain(provider.sheet_notes(&layout))
            {
                if !s.summary.notes.contains(&note) {
                    s.summary.notes.push(note);
                }
            }
            for (key, n) in ["outside", "crossing", "cut", "pieces"]
                .into_iter()
                .zip(clipped)
            {
                s.summary.clip.insert(key.to_owned(), n);
            }
            s.summary.viewports = windows
                .iter()
                .zip(&through)
                .map(|((v, w), n)| {
                    let (status, reason) = match w {
                        Window::Paper => ("paper-view", None),
                        Window::Dropped(why) => (*why, None),
                        Window::Refused(why) => ("refused", Some((*why).to_owned())),
                        Window::Drawn { .. } => ("drawn", None),
                    };
                    let rect = match w {
                        Window::Drawn { rect, .. } => Some(rect.map(|v| format!("{v}"))),
                        _ => None,
                    };
                    SheetViewport {
                        handle: v.handle.get(),
                        id: v.id,
                        status: status.to_owned(),
                        reason,
                        scale: rect.is_some().then(|| scale_of(v)),
                        paper_box: rect,
                        entities: *n,
                        border: no_plot
                            .contains(&v.layer.to_ascii_lowercase())
                            .then(|| "no-plot-layer".to_owned()),
                    }
                })
                .chain(unreported.iter().map(|h| SheetViewport {
                    handle: *h,
                    status: "refused".into(),
                    reason: Some("not-reported".into()),
                    ..SheetViewport::default()
                }))
                .collect();
            s
        });
        let xref_note = self
            .xref_note
            .lock()
            .expect("the xref note is not poisoned");
        let xrefs = XrefSummary {
            unresolved: flat
                .skipped
                .iter()
                .filter(|s| s.reason == SkipReason::ExternalReference)
                .map(|s| UnresolvedXrefRow {
                    name: s.block_name.clone(),
                    path: String::new(),
                    resolved_path: None,
                    path_refusal: None,
                })
                .collect(),
            resolved: xref_note.resolved.iter().cloned().collect(),
            unattached: xref_note.unattached.clone(),
            notes: xref_note.notes.clone(),
        };
        let mut diagnostics = consumed.diagnostics;
        for name in &xref_note.unattached {
            diagnostics.push(Diagnostic::new(
                DiagnosticCode::XrefNotAttached,
                "xref-not-attached",
                format!(
                    "a drawing was supplied for xref {name}, and no xref block of that name exists"
                ),
            ));
        }
        let wall_source = if walls.is_empty() && !lines.is_empty() {
            walls = lines;
            "geometry"
        } else {
            "layers"
        };
        Ok(Classified {
            geometries: consumed.geometries,
            opened: consumed.opened,
            stored: consumed.stored,
            classes: consumed.classes,
            rows: consumed.rows,
            tally: consumed.tally,
            encountered,
            view: ViewSummary::from_report(&view.report),
            xrefs,
            diagnostics,
            peak_queue_depth: consumed.peak,
            sides: consumed.sides,
            inks: consumed.inks,
            keys: consumed.keys,
            links,
            walls,
            wall_source,
            labels,
            texts,
            fills,
            annotation_counts,
            rasters,
            paint: paint_rank.map(|_| PaintRanks {
                ids: id_rank,
                rasters: raster_rank,
            }),
            sheet,
            geodata,
            notes: geodata_notes,
        })
    }

    fn run<P: DwgProvider>(
        self,
        provider: &P,
        unit: SourceUnit,
    ) -> Result<PvecConversionOutput, PvecConvertError> {
        self.run_converted(provider, unit).map(Converted::full)
    }

    fn run_converted<P: DwgProvider>(
        mut self,
        provider: &P,
        unit: SourceUnit,
    ) -> Result<Converted, PvecConvertError> {
        self.arm();
        let cancel = self.cancel.clone();
        self.run_armed(provider, unit)
            .map_err(|e| e.settled(&cancel))
    }

    fn run_armed<P: DwgProvider>(
        self,
        provider: &P,
        unit: SourceUnit,
    ) -> Result<Converted, PvecConvertError> {
        if let Some(dir) = &self.images
            && let Some(e) = references::collect(provider, Some(dir), None, false).first_error()
        {
            return Err(PvecConvertError::PlotFile(e.clone()));
        }
        #[cfg_attr(
            not(feature = "pvec-raster-thumbnail"),
            allow(unused_mut, unused_variables)
        )]
        let Classified {
            mut geometries,
            opened: streamed,
            stored,
            classes,
            mut rows,
            mut tally,
            encountered,
            view,
            xrefs,
            diagnostics,
            peak_queue_depth,
            mut sides,
            mut inks,
            keys,
            links,
            walls,
            wall_source,
            labels,
            texts,
            fills,
            annotation_counts,
            rasters,
            paint,
            sheet,
            geodata,
            notes: geodata_notes,
        } = self.classify(provider, Some(unit))?;
        if self.empty_sheet_ok
            && !rasters.is_empty()
            && geometries.iter().all(|(_, g)| g.geometry().is_none())
            && let Some([x0, y0, x1, y1]) = sheet.as_ref().and_then(|s| s.frame)
            && let Ok(line) =
                Normalized2DGeometry::polyline(&[[x0, y0], [x1, y1]], FidelityClass::SupportedExact)
        {
            let id = EntityId::at(
                geometries
                    .iter()
                    .map(|(id, _)| id.get() + 1)
                    .max()
                    .unwrap_or(0),
            );
            geometries.push((id, line));
            #[cfg(feature = "pvec-raster-thumbnail")]
            if !inks.is_empty() {
                inks.push(INK_UNSET);
            }
            sides.push(
                id,
                Side {
                    stub: ProvenanceStub {
                        handle: None,
                        class_name: String::new(),
                        block_path: crate::pvec::InstancePath::root(),
                        layer: "0".to_owned(),
                    },
                    style: LineStyleComponent::new(id, None, None, false).ok(),
                    paint: None,
                    colour_ignored: false,
                    bad_style: false,
                    viewport: None,
                },
            );
        }
        #[cfg(feature = "pvec-raster-thumbnail")]
        let thumbnail_width = self.thumbnail_width;
        #[cfg(feature = "pvec-raster-thumbnail")]
        let thumbnail_style = self.thumbnail_style;
        #[cfg(feature = "pvec-raster-thumbnail")]
        let thumbnail_supersample = self.thumbnail_supersample;
        #[cfg(feature = "pvec-raster-thumbnail")]
        let thumbnail_only = self.thumbnail_only;
        let (ask_texts, ask_fills) = (self.texts, self.fills);
        let params = if self.revision.is_some() {
            Some(self.canonical_params()?)
        } else {
            None
        };
        let identity = self.identity.clone();
        let identity_embed = self.identity_embed;
        let id_map_out = self.id_map_out.clone();
        let identity_seed = self.identity_seed;
        let mut revision = self.revision.clone();
        let Self {
            dest,
            leaves,
            producer_version,
            spill,
            cancel,
            gate,
            calibration,
            observer,
            components: select,
            regions,
            ..
        } = self;
        let (unit, area, calibration, sheet) = match sheet {
            Some(s) => (
                s.unit.unwrap_or(unit),
                s.frame,
                calibration.or(s.calibration),
                Some(s.summary),
            ),
            None => (unit, None, calibration.or(geodata), None),
        };
        if let (Some(r), Some(mut params)) = (revision.as_mut(), params) {
            params.insert("unit".to_owned(), format!("{unit:?}"));
            let text: String = params.iter().map(|(k, v)| format!("{k}={v}\n")).collect();
            r.producer_params = Sha256::digest(text.as_bytes()).into();
        }
        let tell = |event: EngineEvent| {
            if let Some(o) = &observer {
                o.on_event(event);
            }
        };

        let write_error = |e: WriteError| match e {
            WriteError::Cancelled => PvecConvertError::Cancelled,
            other => PvecConvertError::Write(other),
        };
        let weak_keys = keys.iter().filter(|(_, k)| k.weak).count();
        let id_map: std::cell::RefCell<Option<Vec<u8>>> = std::cell::RefCell::new(None);
        let slim = self.plot_mode || !self.keep_rows;
        let seal = |written: Option<(&BoundsReport, u64, u64)>,
                    refused: &[(EntityId, String)],
                    components: Option<ComponentsSummary>,
                    found: Option<RegionsSummary>|
         -> Result<(ConversionReport, FidelityReport), PvecConvertError> {
            for (id, rule) in refused {
                let from = &classes[stored
                    .iter()
                    .find(|(s, _)| s == id)
                    .expect("a refused entity was written from a stored classification")
                    .1 as usize];
                let to = Classification::refused(ReasonCode::PvecCannotStore, from.source_class());
                tally.reclassify(from, &to);
                rows.refuse(*id, &to, format!("PVec's writer refused it ({rule})"));
            }
            let fidelity = tally.finish(encountered).map_err(PvecConvertError::Tally)?;
            if let Some((_, entities, bytes)) = written {
                tell(EngineEvent::ConversionArtifactWritten { entities, bytes });
            }
            let mut report = rows
                .finish(
                    encountered,
                    view,
                    xrefs,
                    BoundsSplit {
                        exact: written.map_or(0, |(b, ..)| b.exact_count() as u64),
                        hull_upper_bound: written.map_or(0, |(b, ..)| b.hull_count() as u64),
                    },
                )
                .map_err(PvecConvertError::Report)?;
            report.capabilities = Some(gate.summary());
            report.diagnostics = diagnostics;
            report.components = components;
            report.regions = found;
            report.sheet = sheet.clone();
            if let (Some(previous), Some(map)) = (&identity, id_map.borrow().as_deref()) {
                report.identity = Some(
                    identity_summary(
                        previous.as_ref().map(|(_, m)| m.as_slice()),
                        map,
                        weak_keys as u64,
                        spill.is_none(),
                    )
                    .map_err(PvecConvertError::Write)?,
                );
            }
            if slim {
                let before = report.diagnostics.len();
                report.diagnostics.retain(|d| {
                    !matches!(
                        d.code,
                        DiagnosticCode::EntityRequiresCapability
                            | DiagnosticCode::EntityUnsupported
                            | DiagnosticCode::EntityIgnoredByPolicy
                            | DiagnosticCode::InsertNotExpanded
                    )
                });
                report.diagnostics.shrink_to_fit();
                report.rows_dropped = Some(RowsDropped {
                    entities: report.totals.encountered,
                    diagnostics: (before - report.diagnostics.len()) as u64,
                });
                report.entities = Vec::new();
            }
            Ok((report, fidelity))
        };
        let config = WriteConfig {
            unit,
            leaves,
            producer_version,
        };
        let open_area = rasters.iter().fold(area, |acc, r| {
            let [x0, y0, x1, y1] = r.visible_box.map(f64::from);
            let [a, b, c, d, tx, ty] = r.pixel_to_source;
            [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
                .iter()
                .map(|p| [a * p[0] + b * p[1] + tx, c * p[0] + d * p[1] + ty])
                .fold(acc, |acc, q| {
                    Some(acc.map_or([q[0], q[1], q[0], q[1]], |b| {
                        [
                            b[0].min(q[0]),
                            b[1].min(q[1]),
                            b[2].max(q[0]),
                            b[3].max(q[1]),
                        ]
                    }))
                })
        });
        let mut chunk = 0u64;
        let mut on_chunk = |entities: u64, bytes: u64| {
            chunk += 1;
            tell(EngineEvent::ConversionChunkWritten {
                chunk,
                entities,
                bytes,
            });
        };
        let hatch_backgrounds: std::cell::RefCell<std::collections::BTreeSet<u32>> =
            std::cell::RefCell::new(std::collections::BTreeSet::new());
        let text_faces: std::cell::RefCell<BTreeMap<u32, TextFace>> =
            std::cell::RefCell::new(BTreeMap::new());
        let hatch_patterns: std::cell::RefCell<BTreeMap<u32, Vec<PlacedPatternLine>>> =
            std::cell::RefCell::new(BTreeMap::new());
        let written_links: std::cell::RefCell<Vec<EntityLink>> =
            std::cell::RefCell::new(Vec::new());
        let id_keys: BTreeMap<EntityId, Vec<u8>> = {
            let mut sorted: Vec<&(EntityId, EntityKey)> = keys.iter().collect();
            sorted.sort_by_key(|(id, _)| *id);
            let mut next_part: BTreeMap<&[u8], u32> = BTreeMap::new();
            sorted
                .into_iter()
                .map(|(id, key)| {
                    let part = next_part.entry(&key.bytes).or_insert(0);
                    let mut bytes = key.bytes.clone();
                    let end = bytes.len() - 4;
                    bytes[end..].copy_from_slice(&part.to_le_bytes());
                    *part += 1;
                    (*id, bytes)
                })
                .collect()
        };
        let seed = identity_seed
            .or_else(|| revision.as_ref().map(|r| r.source_digest))
            .unwrap_or([0u8; 32]);
        let open = |geometries: Vec<(EntityId, Normalized2DGeometry)>,
                    streamed: Option<Result<OpenArtifact, WriteError>>,
                    spill: Option<&SpillConfig>,
                    on_chunk: &mut dyn FnMut(u64, u64)|
         -> Result<
            (
                OpenArtifact,
                Option<ComponentsSummary>,
                Option<RegionsSummary>,
            ),
            PvecConvertError,
        > {
            let opened = match spill {
                Some(_) if streamed.is_some() => {
                    streamed.expect("a streamed open was just checked")
                }
                Some(spill)
                    if config.leaves.is_some() && open_area.is_none() && identity.is_none() =>
                {
                    open_streamed(
                        &config,
                        geometries.into_iter().map(Ok::<_, NormalizeError>),
                        spill,
                        &cancel,
                        on_chunk,
                    )
                }
                _ => {
                    let opened = match &identity {
                        Some(previous) => open_geometry_keyed(
                            &config,
                            geometries.iter().map(|(id, g)| (*id, g)),
                            open_area,
                            &KeyedInput {
                                scheme: SCHEME_DWG_HANDLE,
                                keys: &id_keys,
                                seed: &seed,
                                previous: previous
                                    .as_ref()
                                    .map(|(b, m)| (b.as_slice(), m.as_slice())),
                                embed: identity_embed,
                            },
                            spill,
                            &cancel,
                            on_chunk,
                        ),
                        None => open_geometry(
                            &config,
                            geometries.iter().map(|(id, g)| (*id, g)),
                            Vec::new(),
                            open_area,
                            spill,
                            &cancel,
                            on_chunk,
                        ),
                    };
                    drop(geometries);
                    opened
                }
            };
            let mut open = opened.map_err(write_error)?;
            if let Some(c) = &calibration {
                open.calibration(c).map_err(write_error)?;
            }
            if let Some(r) = &revision {
                open.source_revision(r).map_err(write_error)?;
            }
            if !rasters.is_empty() {
                open.rasters(&rasters).map_err(PvecConvertError::Rasters)?;
            }
            if select == StreamSelection::NONE && regions.is_none() {
                return Ok((open, None, None));
            }
            let mut streams = Vec::new();
            let mut summary = None;
            if select != StreamSelection::NONE {
                let layers = if select.layer {
                    provider
                        .layers()
                        .map_err(|e| PvecConvertError::View(e.into()))?
                } else {
                    Vec::new()
                };
                let owned: Vec<(ProvenanceStub, Option<LineStyleComponent>)> = sides
                    .rows
                    .iter()
                    .map(|(id, s)| (sides.stub(s), sides.style_of(*id, s)))
                    .collect();
                let rows: Vec<ComponentSource<'_>> = sides
                    .rows
                    .iter()
                    .zip(&owned)
                    .map(|((id, s), (stub, style))| ComponentSource {
                        id: *id,
                        stub,
                        style: style.as_ref(),
                        viewport: s.viewport().map(crate::cad::ItemHandle::new),
                        paint: s.paint(),
                    })
                    .collect();
                let built = build_streams(select, &open.source_ids, &layers, &rows)
                    .map_err(PvecConvertError::Components)?;
                let kept: BTreeSet<EntityId> = open.source_ids.iter().copied().collect();
                let kept_sides = || {
                    sides
                        .rows
                        .iter()
                        .filter(|(id, _)| kept.contains(id))
                        .map(|(_, s)| s)
                };
                let mut made = ComponentsSummary {
                    streams: built.names.iter().map(|n| (*n).to_owned()).collect(),
                    dropped: BTreeMap::new(),
                    colours_ignored: kept_sides()
                        .filter(|s| s.flags & COLOUR_IGNORED != 0)
                        .count() as u64,
                    annotations: annotation_counts.clone(),
                    texts: ask_texts && select.line_style,
                    fills: ask_fills && select.line_style,
                };
                let style_bad = kept_sides().filter(|s| s.flags & BAD_STYLE != 0).count() as u64;
                for d in &built.dropped {
                    *made
                        .dropped
                        .entry(format!("{}.{}", d.stream, d.reason))
                        .or_default() += 1;
                }
                if style_bad > 0 {
                    made.dropped
                        .insert("line-style.bad-style".to_owned(), style_bad);
                }
                streams = built.streams;
                let (carried, dropped, patterns, anchors) =
                    annotation_streams(&texts, &fills, &open.source_ids)
                        .map_err(PvecConvertError::Components)?;
                *hatch_patterns.borrow_mut() = patterns;
                *text_faces.borrow_mut() =
                    crate::pvec::components::text_faces(&texts, &open.source_ids);
                *hatch_backgrounds.borrow_mut() = anchors.2.clone();
                let place: BTreeMap<EntityId, u32> = open
                    .source_ids
                    .iter()
                    .enumerate()
                    .map(|(n, id)| (*id, u32::try_from(n).unwrap_or(u32::MAX)))
                    .collect();
                *written_links.borrow_mut() = links
                    .iter()
                    .filter_map(|l| {
                        let entities: Vec<u32> = l
                            .entities
                            .iter()
                            .filter_map(|id| place.get(id).copied())
                            .collect();
                        (!entities.is_empty()).then(|| EntityLink {
                            uri: l.uri.clone(),
                            description: l.description.clone(),
                            entities,
                        })
                    })
                    .collect();
                let mut records: BTreeMap<u32, pvec_components::EntityLink> = BTreeMap::new();
                let mut bad_uri = 0u64;
                for l in written_links.borrow().iter() {
                    if l.uri.bytes().any(|b| b <= b' ' || b == 0x7f) {
                        bad_uri += 1;
                        continue;
                    }
                    for n in &l.entities {
                        if let Ok(entity) = pvec_entity::EntityId::new(*n) {
                            records.insert(
                                *n,
                                pvec_components::EntityLink {
                                    entity,
                                    uri: l.uri.clone(),
                                    description: l.description.clone(),
                                },
                            );
                        }
                    }
                }
                if bad_uri > 0 {
                    made.dropped
                        .insert("entity_link.bad-uri".to_owned(), bad_uri);
                }
                if !records.is_empty() {
                    streams.push(
                        pvec_components::EntityLinkStream {
                            links: records.into_values().collect(),
                        }
                        .into_stream(&pvec_capabilities::Registry::v1())
                        .map_err(|e| {
                            PvecConvertError::Components(ComponentsError::Refused(e.to_string()))
                        })?,
                    );
                }
                streams.extend(carried);
                if let (Some(p), true) = (&paint, select.line_style) {
                    let visible: BTreeMap<EntityId, bool> = sides
                        .rows
                        .iter()
                        .map(|(id, s)| (*id, sides.visible(s)))
                        .collect();
                    let order = paint_order_stream(
                        &open.source_ids,
                        &fills,
                        &anchors,
                        &p.rasters,
                        |id| visible.get(&id).copied().unwrap_or(false),
                        |id| {
                            usize::try_from(id.get())
                                .ok()
                                .and_then(|n| p.ids.get(n))
                                .copied()
                                .unwrap_or(0)
                        },
                    )
                    .map_err(PvecConvertError::Components)?;
                    streams.extend(order);
                }
                for d in &dropped {
                    *made
                        .dropped
                        .entry(format!("{}.{}", d.stream, d.reason))
                        .or_default() += 1;
                }
                summary = Some(made);
            }
            let mut found = None;
            if let Some(config) = &regions {
                let mut report = RegionsSummary {
                    wall_source: Some(wall_source.to_owned()),
                    ..Default::default()
                };
                match derive_regions(&walls, &labels, &[], config) {
                    Err(e) => report.refused = Some(e.reason_code().to_owned()),
                    Ok(derived) => {
                        report.rooms = derived.report.rooms;
                        report.corridors = derived.report.corridors;
                        report.gaps_closed = derived.report.gaps_closed;
                        report.unlabelled = derived.report.unlabelled;
                        report.labelled =
                            derived.regions.iter().filter(|r| r.label.is_some()).count() as u64;
                        let class = semantic_stream(&derived, &open.source_ids)
                            .map_err(PvecConvertError::Components)?;
                        for d in &class.dropped {
                            *report.dropped.entry(d.reason.to_owned()).or_default() += 1;
                        }
                        report.written = (derived.regions.len() - class.dropped.len()) as u64;
                        streams.extend(class.stream);
                    }
                }
                found = Some(report);
            }
            open.components(streams, &cancel).map_err(write_error)?;
            Ok((open, summary, found))
        };
        let write_report = |sealed: &(ConversionReport, FidelityReport, u64),
                            out: &mut dyn std::io::Write| {
            sealed.0.write_json(out).map_err(std::io::Error::other)
        };
        let publish_error = |e: StreamedPublishError<PvecConvertError>| match e {
            StreamedPublishError::Produce(e) => e,
            StreamedPublishError::Publish(PublishError::Cancelled) => PvecConvertError::Cancelled,
            StreamedPublishError::Publish(other) => PvecConvertError::Publish(other),
        };
        #[cfg(feature = "pvec-raster-thumbnail")]
        let thumbnail_request = thumbnail_width.map(|width_px| {
            let paper = sheet.as_ref().is_some_and(|s| s.frame == "paper");
            crate::pvec::thumbnail::Request {
                width_px,
                margin: if paper { 0.0 } else { 0.02 },
                mm_per_unit: crate::pvec::writer::metres_per_unit(unit)
                    .ok()
                    .map(|m| m * 1000.0)
                    .filter(|_| paper),
                area,
                frame_area: open_area,
                ceiling: Some(
                    self.view_profile
                        .limits
                        .max_allocation_bytes
                        .saturating_sub(self.carried),
                ),
                style: thumbnail_style,
                supersample: thumbnail_supersample,
            }
        });
        #[cfg(feature = "pvec-raster-thumbnail")]
        let drawable = geometries.iter().any(|(_, g)| g.geometry().is_some());
        #[cfg(feature = "pvec-raster-thumbnail")]
        let early = thumbnail_request
            .as_ref()
            .filter(|_| spill.is_none())
            .map(|request| {
                crate::pvec::thumbnail::from_geometries(
                    request,
                    &crate::pvec::thumbnail::Scene {
                        texts: &texts,
                        fills: &fills,
                    },
                    &geometries,
                    &inks,
                    &cancel,
                )
            });
        #[cfg(feature = "pvec-raster-thumbnail")]
        let early = match early {
            Some(drawn) if thumbnail_only && drawable => {
                let (png, stats) = drawn.map_err(thumbnail_failure)?;
                return Ok(Converted::Thumbnail(png, stats));
            }
            other => other,
        };
        #[cfg(feature = "pvec-raster-thumbnail")]
        let thumbnail_blank = thumbnail_width.is_some();
        #[cfg(not(feature = "pvec-raster-thumbnail"))]
        let thumbnail_blank = false;
        let blank_paper = (thumbnail_blank || self.empty_sheet_ok) && area.is_some();
        let published = match &spill {
            None => match open(geometries, None, None, &mut on_chunk) {
                Err(PvecConvertError::Write(WriteError::NoGeometry)) if blank_paper => {
                    seal(None, &[], None, None).map(|(report, fidelity)| (report, fidelity, 0))
                }
                Err(PvecConvertError::Write(WriteError::AllRefused(refused))) => {
                    seal(None, &refused, None, None).and_then(|(report, fidelity)| {
                        Err(PvecConvertError::NothingStorable {
                            report: Box::new(report),
                            fidelity: Box::new(fidelity),
                        })
                    })
                }
                opened => opened.and_then(|(open, summary, found)| {
                    let artifact = if identity.is_some() {
                        let (artifact, map) = open.finish_keyed().map_err(write_error)?;
                        *id_map.borrow_mut() = Some(map);
                        artifact
                    } else {
                        open.finish().map_err(write_error)?
                    };
                    publish_streamed_with(
                        dest,
                        &cancel,
                        &mut |_| {},
                        |out| {
                            out.write_all(&artifact.bytes)
                                .map_err(|e| PvecConvertError::Publish(PublishError::Io(e)))?;
                            let (report, fidelity) = seal(
                                Some((
                                    &artifact.bounds,
                                    artifact.written,
                                    artifact.bytes.len() as u64,
                                )),
                                &artifact.refused,
                                summary,
                                found,
                            )?;
                            Ok((report, fidelity, artifact.written))
                        },
                        write_report,
                    )
                    .map_err(publish_error)
                }),
            },
            Some(spill) => publish_streamed_with(
                dest,
                &cancel,
                &mut |_| {},
                |out| {
                    let (open, summary, found) =
                        match open(geometries, streamed, Some(spill), &mut on_chunk) {
                            Err(PvecConvertError::Write(WriteError::AllRefused(refused))) => {
                                let (report, fidelity) = seal(None, &refused, None, None)?;
                                return Err(PvecConvertError::NothingStorable {
                                    report: Box::new(report),
                                    fidelity: Box::new(fidelity),
                                });
                            }
                            opened => opened?,
                        };
                    let mut spilled_map = Vec::new();
                    let artifact = open
                        .seal_into(
                            &cancel,
                            &mut on_chunk,
                            out,
                            identity.is_some().then_some(&mut spilled_map),
                        )
                        .map_err(write_error)?;
                    if identity.is_some() {
                        *id_map.borrow_mut() = Some(spilled_map);
                    }
                    tell(EngineEvent::ConversionSpoolSpilled {
                        bytes: artifact.length,
                    });
                    let (report, fidelity) = seal(
                        Some((&artifact.bounds, artifact.written, artifact.length)),
                        &artifact.refused,
                        summary,
                        found,
                    )?;
                    Ok((report, fidelity, artifact.written))
                },
                write_report,
            )
            .map_err(publish_error),
        };
        let (report, fidelity, written) = published?;
        if written > 0 || !blank_paper {
            tell(EngineEvent::ConversionPublished);
        }
        #[cfg(feature = "pvec-raster-thumbnail")]
        let (thumbnail, thumbnail_stats) = {
            let drawn = match (early, &thumbnail_request) {
                (Some(drawn), _) => Some(drawn),
                (None, Some(request)) if written == 0 => {
                    Some(crate::pvec::thumbnail::from_geometries(
                        request,
                        &crate::pvec::thumbnail::Scene::default(),
                        &[],
                        &[],
                        &cancel,
                    ))
                }
                (None, Some(request)) => Some(crate::pvec::thumbnail::from_artifact(
                    dest, request, &cancel,
                )),
                (None, None) => None,
            };
            match drawn.transpose().map_err(thumbnail_failure)? {
                Some((png, stats)) => (Some(png), Some(stats)),
                None => (None, None),
            }
        };
        #[cfg(feature = "pvec-raster-thumbnail")]
        let (thumbnail, thumbnail_stats) = match (thumbnail_only, thumbnail, thumbnail_stats) {
            (true, Some(png), Some(stats)) => return Ok(Converted::Thumbnail(png, stats)),
            (_, png, stats) => (png, stats),
        };
        let id_map = id_map.into_inner();
        if let (Some(path), Some(map)) = (&id_map_out, &id_map) {
            std::fs::write(path, map)
                .map_err(|e| PvecConvertError::Publish(PublishError::Io(e)))?;
        }
        Ok(Converted::Full(Box::new(PvecConversionOutput {
            artifact: dest.to_path_buf(),
            report,
            fidelity,
            written,
            peak_queue_depth,
            hatch_patterns: hatch_patterns.into_inner(),
            text_faces: text_faces.into_inner(),
            hatch_backgrounds: hatch_backgrounds.into_inner(),
            links: written_links.into_inner(),
            notes: {
                let mut notes = geodata_notes;
                if weak_keys > 0 {
                    notes.push(format!("identity: {weak_keys} keys are weak (no handle)"));
                }
                notes
            },
            id_map,
            #[cfg(feature = "pvec-raster-thumbnail")]
            thumbnail,
            #[cfg(feature = "pvec-raster-thumbnail")]
            thumbnail_stats,
        })))
    }
}

struct PendingLink {
    uri: String,
    description: String,
    entities: Vec<EntityId>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntityLink {
    pub uri: String,
    pub description: String,
    pub entities: Vec<u32>,
}

struct Classified {
    keys: Vec<(EntityId, EntityKey)>,
    geometries: Vec<(EntityId, Normalized2DGeometry)>,
    opened: Option<Result<OpenArtifact, WriteError>>,
    stored: Vec<(EntityId, u32)>,
    classes: Vec<Classification>,
    rows: ReportBuilder,
    tally: Tally,
    encountered: u64,
    view: ViewSummary,
    xrefs: XrefSummary,
    diagnostics: Vec<Diagnostic>,
    peak_queue_depth: u32,
    sides: SideTable,
    inks: Vec<u16>,
    links: Vec<PendingLink>,
    walls: Vec<WallEdge>,
    wall_source: &'static str,
    labels: Vec<RoomLabel>,
    texts: Vec<(EntityId, TextBody)>,
    fills: Vec<(Vec<EntityId>, FillBody)>,
    annotation_counts: BTreeMap<String, u64>,
    rasters: Vec<crate::raster_pvec::pyramid::RasterPyramid>,
    paint: Option<PaintRanks>,
    sheet: Option<Sheet>,
    geodata: Option<Calibration>,
    notes: Vec<String>,
}

struct PaintRanks {
    ids: Vec<u32>,
    rasters: Vec<u32>,
}

fn plot_scale_record(
    [n, d]: [f64; 2],
    paper_unit: SourceUnit,
    sheet_unit: SourceUnit,
    unit: Option<SourceUnit>,
    single_scale: Option<&str>,
    caller_calibration: bool,
    summary: &mut SheetSummary,
) -> Option<Calibration> {
    let sized = |v: f64| v.is_finite() && v > 0.0;
    let mut written = None;
    if caller_calibration {
        summary.notes.push("caller-calibration".into());
    } else if !(sized(n) && sized(d)) {
        summary.notes.push("scale-zero".into());
    } else {
        let integral = |v: f64| (1.0..9.0e15).contains(&v).then_some(v as u64);
        let at = |v: f64, k: f64| {
            let r = (v * k).round();
            if r / k == v { integral(r) } else { None }
        };
        let exact = [1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6]
            .into_iter()
            .find_map(|k| Some((at(n, k)?, at(d, k)?)));
        let uncertain = exact.is_none();
        let ratio =
            exact.or_else(|| Some((integral((n * 1e6).round())?, integral((d * 1e6).round())?)));
        let reduced = ratio.and_then(|(a, b)| {
            let (mut x, mut y) = (a, b);
            while y != 0 {
                (x, y) = (y, x % y);
            }
            Some((u32::try_from(a / x).ok()?, u32::try_from(b / x).ok()?))
        });
        let paper = metres_per_unit(paper_unit).ok();
        let along = if paper_unit == sheet_unit {
            Some(1.0)
        } else {
            paper
                .zip(metres_per_unit(sheet_unit).ok())
                .map(|(p, s)| s / p)
        };
        let drawing = unit
            .filter(|u| u.is_physical())
            .and_then(|u| metres_per_unit(u).ok())
            .or(metres_per_unit(sheet_unit).ok());
        let claim = reduced
            .zip(paper)
            .zip(along)
            .map(|(((num, den), paper), along)| {
                let raw = n / d;
                let mut note = if uncertain {
                    format!("plot scale {n}:{d} as stored, written as {num}:{den}")
                } else {
                    format!("plot scale {num}:{den}")
                };
                if let Some(one) = &single_scale {
                    note.push_str(&format!("; viewport {one}"));
                }
                ScaleClaim {
                    metres_per_source_unit: drawing.unwrap_or(paper * along) * f64::from(den)
                        / f64::from(num)
                        * along,
                    provenance: ScaleProvenance::PlanScale {
                        numerator: num,
                        denominator: den,
                        paper_metres_per_unit: paper,
                    },
                    uncertainty: uncertain
                        .then(|| (f64::from(num) / f64::from(den) - raw).abs() / raw),
                    note: if note.len() <= 255 {
                        note
                    } else {
                        format!("plot scale written as {num}:{den}")
                    },
                }
            });
        match claim.map(|c| Calibration::new(Some(c), None, None)) {
            Some(Ok(c)) => {
                if uncertain {
                    summary.notes.push("scale-not-reduced".into());
                }
                summary.calibration = if uncertain {
                    "plot-scale-uncertain".into()
                } else {
                    "plot-scale".into()
                };
                summary.scale = reduced.map(|(a, b)| format!("{a}:{b}"));
                written = Some(c);
            }
            _ => summary.notes.push("scale-refused".into()),
        }
    }
    written
}

struct Sheet {
    summary: SheetSummary,
    frame: Option<[f64; 4]>,
    unit: Option<SourceUnit>,
    calibration: Option<Calibration>,
    drop_widths: bool,
    place: Option<Place>,
    flip: bool,
    per_unit: f64,
}

#[derive(Clone, Copy)]
struct Place {
    margin: [f64; 4],
    size: [f64; 2],
    corner: [f64; 2],
}

#[derive(Default)]
struct SideTable {
    rows: Vec<(EntityId, SlimSide)>,
    names: Vec<String>,
    named: HashMap<String, u32>,
    styles: Vec<LineStyleComponent>,
}

struct SlimSide {
    handle: u64,
    insert: u64,
    viewport: u64,
    paint: u32,
    layer: u32,
    style: u32,
    flags: u8,
}

const NO_STYLE: u32 = u32::MAX;
const HAS_HANDLE: u8 = 1;
const HAS_INSERT: u8 = 2;
const HAS_VIEWPORT: u8 = 4;
const HAS_PAINT: u8 = 8;
const COLOUR_IGNORED: u8 = 16;
const BAD_STYLE: u8 = 32;

impl SlimSide {
    fn has(&self, flag: u8) -> Option<()> {
        (self.flags & flag != 0).then_some(())
    }

    fn handle(&self) -> Option<u64> {
        self.has(HAS_HANDLE).map(|()| self.handle)
    }

    fn insert(&self) -> Option<u64> {
        self.has(HAS_INSERT).map(|()| self.insert)
    }

    fn viewport(&self) -> Option<u64> {
        self.has(HAS_VIEWPORT).map(|()| self.viewport)
    }

    fn paint(&self) -> Option<u32> {
        self.has(HAS_PAINT).map(|()| self.paint)
    }
}

impl SideTable {
    fn push(&mut self, id: EntityId, side: Side) {
        let layer = match self.named.get(side.stub.layer.as_str()) {
            Some(&i) => i,
            None => {
                let i = u32::try_from(self.names.len()).unwrap_or(u32::MAX);
                self.names.push(side.stub.layer.clone());
                self.named.insert(side.stub.layer.clone(), i);
                i
            }
        };
        let style = match &side.style {
            None => NO_STYLE,
            Some(s) => {
                let at = self.styles.iter().position(|k| {
                    k.width == s.width
                        && k.dash == s.dash
                        && k.visible == s.visible
                        && k.name == s.name
                });
                let at = at.unwrap_or_else(|| {
                    self.styles.push(s.clone());
                    self.styles.len() - 1
                });
                u32::try_from(at).unwrap_or(NO_STYLE)
            }
        };
        let handle = side.stub.handle.map(|h| h.get());
        let insert = side
            .stub
            .block_path
            .steps()
            .first()
            .map(|s| s.insert_handle.get());
        let viewport = side.viewport.map(|h| h.get());
        let flag = |on: bool, flag: u8| if on { flag } else { 0 };
        self.rows.push((
            id,
            SlimSide {
                handle: handle.unwrap_or(0),
                insert: insert.unwrap_or(0),
                viewport: viewport.unwrap_or(0),
                paint: side.paint.unwrap_or(0),
                layer,
                style,
                flags: flag(handle.is_some(), HAS_HANDLE)
                    | flag(insert.is_some(), HAS_INSERT)
                    | flag(viewport.is_some(), HAS_VIEWPORT)
                    | flag(side.paint.is_some(), HAS_PAINT)
                    | flag(side.colour_ignored, COLOUR_IGNORED)
                    | flag(side.bad_style, BAD_STYLE),
            },
        ));
    }

    fn stub(&self, s: &SlimSide) -> ProvenanceStub {
        ProvenanceStub {
            handle: s.handle().map(crate::cad::ItemHandle::new),
            class_name: String::new(),
            block_path: s
                .insert()
                .map_or_else(crate::pvec::InstancePath::root, |h| {
                    crate::pvec::InstancePath::root()
                        .child(String::new(), crate::cad::ItemHandle::new(h))
                }),
            layer: self.names[s.layer as usize].clone(),
        }
    }

    fn style_of(&self, id: EntityId, s: &SlimSide) -> Option<LineStyleComponent> {
        self.styles.get(s.style as usize).map(|k| {
            let mut k = k.clone();
            k.entity = id;
            k
        })
    }

    fn visible(&self, s: &SlimSide) -> bool {
        self.styles.get(s.style as usize).is_none_or(|k| k.visible)
    }
}

struct Side {
    stub: ProvenanceStub,
    style: Option<LineStyleComponent>,
    paint: Option<u32>,
    colour_ignored: bool,
    bad_style: bool,
    viewport: Option<crate::cad::ItemHandle>,
}

fn paper_view(v: &ViewportEntity) -> bool {
    v.id == 1 && v.center == v.view_center && v.height == v.view_height
}

enum ViewportClass {
    Paper,
    Dropped(&'static str),
    Refused(&'static str),
    Drawn(Option<Vec<[f64; 2]>>),
}

fn viewport_class(v: &ViewportEntity) -> ViewportClass {
    let finite = [v.width, v.height, v.view_height, v.center[0], v.center[1]]
        .into_iter()
        .chain(v.view_center)
        .chain(v.view_target)
        .all(f64::is_finite);
    if paper_view(v) {
        ViewportClass::Paper
    } else if !v.visible {
        ViewportClass::Dropped("off")
    } else if v.hide_plot {
        ViewportClass::Dropped("hide-plot")
    } else if !{
        const LEAN: f64 = 1e-9;
        let [x, y, z] = v.view_direction;
        z > 0.0 && x.abs() / z <= LEAN && y.abs() / z <= LEAN
    } {
        ViewportClass::Refused("non-plan")
    } else if v.perspective {
        ViewportClass::Refused("perspective")
    } else if !(finite && v.view_height > 0.0 && v.height > 0.0 && v.width > 0.0) {
        ViewportClass::Refused("view-height")
    } else if !{
        const NOISE: f64 = 1e-9;
        let t = v.twist.rem_euclid(std::f64::consts::TAU);
        t.min(std::f64::consts::TAU - t) <= NOISE
    } {
        ViewportClass::Refused("twist")
    } else {
        match &v.clip {
            ViewportClip::Rectangle(_) => ViewportClass::Drawn(None),
            ViewportClip::Polygon(vs) if vs.iter().any(|q| q.bulge != 0.0) => {
                ViewportClass::Refused("clip-bulge")
            }
            ViewportClip::Polygon(vs)
                if vs.len() < 3 || !vs.iter().all(|q| q.x.is_finite() && q.y.is_finite()) =>
            {
                ViewportClass::Refused("clip-polygon")
            }
            ViewportClip::Polygon(vs) => {
                ViewportClass::Drawn(Some(vs.iter().map(|q| [q.x, q.y]).collect()))
            }
            ViewportClip::Circle(_) => ViewportClass::Refused("clip-circle"),
            ViewportClip::Ellipse(_) => ViewportClass::Refused("clip-ellipse"),
            ViewportClip::Spline(_) => ViewportClass::Refused("clip-spline"),
            _ => ViewportClass::Refused("clip-other"),
        }
    }
}

enum Window {
    Paper,
    Dropped(&'static str),
    Refused(&'static str),
    Drawn {
        map: [f64; 6],
        rect: [f64; 4],
        ring: Option<Vec<[f64; 2]>>,
    },
}

fn text_mask(text: &Annotation, scale: f64, colour: Option<u32>) -> Option<Annotation> {
    let Annotation::Text {
        position,
        height,
        rotation,
        content,
        normal,
        width_factor,
        anchor,
        block_width,
        line_spacing,
        ..
    } = text
    else {
        return None;
    };
    let lines = content.split('\n').collect::<Vec<_>>();
    let widest = lines
        .iter()
        .map(|l| crate::pvec::dwg_acadrust::run_advance(l))
        .fold(0.0, f64::max)
        * height
        * width_factor;
    let width = if *block_width > 0.0 {
        *block_width
    } else {
        widest
    };
    let rows = lines.len() as f64;
    let tall = height + (rows - 1.0) * height * line_spacing * 5.0 / 3.0;
    let (x0, x1) = (-anchor.0 * width, (1.0 - anchor.0) * width);
    let (y0, y1) = match anchor.1 {
        TextAnchorV::Top => (-tall, 0.0),
        TextAnchorV::Middle => (-tall / 2.0, tall / 2.0),
        _ => (0.0, tall),
    };
    let (cx, cy) = ((x0 + x1) / 2.0, (y0 + y1) / 2.0);
    let (hw, hh) = ((x1 - x0) / 2.0 * scale, (y1 - y0) / 2.0 * scale);
    if !(hw > 0.0 && hh > 0.0 && hw.is_finite() && hh.is_finite()) {
        return None;
    }
    let (s, c) = rotation.sin_cos();
    let corner = |dx: f64, dy: f64| {
        let (x, y) = (cx + dx, cy + dy);
        RawVertex {
            x: position[0] + x * c - y * s,
            y: position[1] + x * s + y * c,
            bulge: 0.0,
        }
    };
    Some(Annotation::Fill {
        rings: vec![vec![
            corner(-hw, -hh),
            corner(hw, -hh),
            corner(hw, hh),
            corner(-hw, hh),
        ]],
        elevation: position[2],
        normal: *normal,
        pattern: None,
        rgba: colour.unwrap_or(0xFFFF_FFFF),
        unread_loops: 0,
        pattern_lines: Vec::new(),
    })
}

struct SortTables(BTreeMap<String, BTreeMap<crate::cad::ItemHandle, u64>>);

impl SortTables {
    fn new() -> Self {
        Self(BTreeMap::new())
    }

    fn rank<P: DwgProvider>(
        &mut self,
        provider: &P,
        scope: EntityScope,
        handle: Option<crate::cad::ItemHandle>,
    ) -> (u64, u64) {
        let name = match &scope {
            EntityScope::Layout(id) => format!("layout {}", id.0),
            EntityScope::BlockDefinition { name, .. } => format!("block {name}"),
        };
        let table = self
            .0
            .entry(name)
            .or_insert_with(|| provider.sort_handles(&scope).unwrap_or_default());
        let own = handle.map_or(0, crate::cad::ItemHandle::get);
        (
            handle.and_then(|h| table.get(&h).copied()).unwrap_or(own),
            own,
        )
    }
}

struct Outcome {
    id: EntityId,
    key: Option<EntityKey>,
    handle: Option<u64>,
    viewport: Option<u64>,
    done: Done,
    diagnostic: Option<Diagnostic>,
    side: Option<Side>,
    ink: Option<u16>,
}

struct Consumed {
    tally: Tally,
    rows: ReportBuilder,
    geometries: Vec<(EntityId, Normalized2DGeometry)>,
    opened: Option<Result<OpenArtifact, WriteError>>,
    stored: Vec<(EntityId, u32)>,
    classes: Vec<Classification>,
    diagnostics: Vec<Diagnostic>,
    sides: SideTable,
    inks: Vec<u16>,
    keys: Vec<(EntityId, EntityKey)>,
    peak: u32,
}

fn consume(
    rx: impl IntoIterator<Item = Outcome>,
    sent: &AtomicU64,
    observer: Option<&dyn EngineObserver>,
    counting: bool,
    stream: Option<(&WriteConfig, &SpillConfig, &CancelToken)>,
) -> Consumed {
    let mut out = Consumed {
        tally: Tally::new(),
        rows: if counting {
            ReportBuilder::counting()
        } else {
            ReportBuilder::new()
        },
        geometries: Vec::new(),
        opened: None,
        stored: Vec::new(),
        classes: Vec::new(),
        diagnostics: Vec::new(),
        sides: SideTable::default(),
        inks: Vec::new(),
        keys: Vec::new(),
        peak: 0,
    };
    let mut received = 0u64;
    let mut take = |outcome: Outcome| -> (EntityId, Normalized2DGeometry) {
        let Outcome {
            id,
            key,
            handle,
            viewport,
            done,
            diagnostic,
            side,
            ink,
        } = outcome;
        received += 1;
        let depth = sent.load(Ordering::Acquire).saturating_sub(received);
        out.peak = out.peak.max(u32::try_from(depth).unwrap_or(u32::MAX));
        out.tally.record(&done.classification);
        if let Some(d) = diagnostic {
            if let Some(o) = observer {
                o.on_event(diagnostic_event(&d));
            }
            out.diagnostics.push(d);
        }
        let mut row = EntityRow::new(
            id,
            &done.classification,
            handle,
            done.geometry
                .geometry()
                .and_then(|_| kind_of(&done.geometry))
                .map(|k| row_for(k).pvec_type),
            done.warnings,
        );
        row.viewport = viewport;
        out.rows.push(row);
        if let Some(side) = side {
            out.sides.push(id, side);
        }
        if let Some(ink) = ink {
            out.inks.push(ink);
        }
        if let Some(key) = key {
            out.keys.push((id, key));
        }
        if done.geometry.geometry().is_some() {
            let class = match out.classes.iter().position(|c| *c == done.classification) {
                Some(at) => at,
                None => {
                    out.classes.push(done.classification);
                    out.classes.len() - 1
                }
            };
            out.stored
                .push((id, u32::try_from(class).unwrap_or(u32::MAX)));
        }
        if received.is_multiple_of(BATCH as u64)
            && let Some(o) = observer
        {
            o.on_event(EngineEvent::ConversionBatchNormalized { entities: received });
        }
        (id, done.geometry)
    };
    let mut rx = rx.into_iter();
    let mut geometries = Vec::new();
    let opened = match stream {
        Some((config, spill, cancel)) => {
            let mut chunk = 0u64;
            let mut on_chunk = |entities: u64, bytes: u64| {
                chunk += 1;
                if let Some(o) = observer {
                    o.on_event(EngineEvent::ConversionChunkWritten {
                        chunk,
                        entities,
                        bytes,
                    });
                }
            };
            let opened = open_streamed(
                config,
                rx.by_ref().map(|o| Ok::<_, NormalizeError>(take(o))),
                spill,
                cancel,
                &mut on_chunk,
            );
            rx.for_each(drop);
            Some(opened)
        }
        None => {
            for outcome in rx {
                geometries.push(take(outcome));
            }
            None
        }
    };
    out.geometries = geometries;
    out.opened = opened;
    out
}

#[derive(Debug)]
struct Gate {
    name: &'static str,
    allowed: BTreeSet<CapabilityId>,
    exact_only: bool,
    policy: CapabilityPolicy,
    project_plan: bool,
}

impl Gate {
    fn of(profile: ConversionProfile) -> Self {
        Self {
            name: profile.name(),
            project_plan: false,
            allowed: profile.capabilities(),
            exact_only: profile.exact_only(),
            policy: profile.policy(),
        }
    }

    fn summary(&self) -> CapabilitySummary {
        CapabilitySummary {
            profile: self.name.to_owned(),
            policy: format!("{:?}", self.policy),
            exact_only: self.exact_only,
            allowed: self.allowed.iter().map(|c| c.get()).collect(),
        }
    }
}

enum Item<'a> {
    Leaf(&'a FlatEntity),
    Model(&'a ModelPass, usize),
    Excluded(&'a ExcludedEntity),
    Skipped(&'a SkippedInsert),
    Unplaced(&'a UnplacedLeaf),
}

struct Done {
    classification: Classification,
    geometry: Normalized2DGeometry,
    warnings: Vec<String>,
    solid: bool,
}

fn line_leaves<P: DwgProvider>(
    provider: &P,
    leaves: &[FlatEntity],
) -> (Vec<FlatEntity>, BTreeSet<LeafKey>) {
    let (mut lines, mut replaced) = (Vec::new(), BTreeSet::new());
    for f in leaves {
        let class = f.entity.provenance.class_name.as_str();
        if !matches!(f.entity.geometry, RawGeometry::Unmapped { .. })
            || !matches!(class, "LEADER" | "MULTILEADER" | "TOLERANCE" | "WIPEOUT")
        {
            continue;
        }
        let Some(handle) = f.entity.provenance.handle else {
            continue;
        };
        let drawn = provider.annotation_lines(handle);
        if class == "LEADER" && !drawn.is_empty() {
            replaced.insert(flat_key(f));
        }
        const MAX_LINES_PER_ENTITY: usize = 4096;
        lines.extend(
            drawn
                .into_iter()
                .take(MAX_LINES_PER_ENTITY)
                .map(|geometry| {
                    f.carrying(RawEntity {
                        geometry,
                        provenance: f.entity.provenance.clone(),
                        style: f.entity.style.clone(),
                    })
                }),
        );
    }
    (lines, replaced)
}

fn underlay_leaves<P: DwgProvider>(
    provider: &P,
    leaves: &[FlatEntity],
    dir: Option<&Path>,
    (texts, fills): (bool, bool),
    first_handle: u64,
) -> Underlays {
    let (mut lines, mut notes) = (Vec::new(), Vec::new());
    let mut out = Underlays::default();
    let mut next_handle = first_handle;
    let mut say = |note: String| {
        if !notes.contains(&note) {
            notes.push(note);
        }
    };
    const MAX_UNDERLAYS: usize = 64;
    const MAX_UNDERLAY_BYTES: u64 = 1 << 30;
    let (mut read, mut total) = (0usize, 0u64);
    for f in leaves {
        if !matches!(f.entity.geometry, RawGeometry::Unmapped { .. }) {
            continue;
        }
        if f.entity.provenance.class_name == "EXTENDED_ENTITY" {
            if let Some((kind, file)) = f
                .entity
                .provenance
                .handle
                .and_then(|h| provider.attachment(h))
            {
                let name = file.rsplit(['\\', '/']).next().unwrap_or_default();
                say(match kind {
                    AttachmentKind::PointCloud => format!("pointcloud-not-drawn {name}"),
                    AttachmentKind::CoordinationModel => {
                        format!("coordination-model-not-drawn {name}")
                    }
                });
            }
            continue;
        }
        if f.entity.provenance.class_name == "IMAGE"
            && let Some(frame) = f
                .entity
                .provenance
                .handle
                .and_then(|h| provider.image_frame(h))
                .filter(|i| i.frame_mode == 1 && i.visible && i.size[0] > 0.0 && i.size[1] > 0.0)
        {
            let corners: Vec<[f64; 2]> = match frame.clip.as_slice() {
                [] => vec![
                    [0.0, 0.0],
                    [frame.size[0], 0.0],
                    frame.size,
                    [0.0, frame.size[1]],
                ],
                [a, b] => {
                    let (x0, x1) = (a[0].min(b[0]) + 0.5, a[0].max(b[0]) + 0.5);
                    let (y0, y1) = (a[1].min(b[1]) + 0.5, a[1].max(b[1]) + 0.5);
                    vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
                }
                many => many.iter().map(|v| [v[0] + 0.5, v[1] + 0.5]).collect(),
            };
            let vertices: Vec<RawVertex> = corners
                .iter()
                .map(|c| {
                    let up = frame.size[1] - c[1];
                    RawVertex {
                        x: frame.insert[0] + c[0] * frame.u[0] + up * frame.v[0],
                        y: frame.insert[1] + c[0] * frame.u[1] + up * frame.v[1],
                        bulge: 0.0,
                    }
                })
                .collect();
            if vertices.len() >= 3 && vertices.iter().all(|v| v.x.is_finite() && v.y.is_finite()) {
                lines.push(f.carrying(RawEntity {
                    geometry: RawGeometry::Polyline {
                        vertices,
                        closed: true,
                        elevation: frame.insert[2],
                        normal: [0.0, 0.0, 1.0],
                    },
                    provenance: f.entity.provenance.clone(),
                    style: f.entity.style.clone(),
                }));
            }
        }
        if !matches!(
            f.entity.provenance.class_name.as_str(),
            "PDFUNDERLAY" | "DWFUNDERLAY" | "DGNUNDERLAY"
        ) {
            continue;
        }
        let Some(fact) = f
            .entity
            .provenance
            .handle
            .and_then(|h| provider.underlay(h))
            .filter(|u| u.on)
        else {
            continue;
        };
        let name = fact
            .file_name
            .rsplit(['\\', '/'])
            .next()
            .unwrap_or_default()
            .to_owned();
        match (fact.kind, fact.map) {
            (UnderlayKind::Dwf, _) => say(format!("underlay-dwf-not-drawn {name}")),
            (UnderlayKind::Dgn, _) => say(format!("underlay-dgn-not-drawn {name}")),
            (UnderlayKind::Pdf, _) if fact.unloaded => say(format!("underlay-not-found {name}")),
            (UnderlayKind::Pdf, None) => say(format!("underlay-not-drawn {name}")),
            (UnderlayKind::Pdf, Some(_)) if read >= MAX_UNDERLAYS || total > MAX_UNDERLAY_BYTES => {
                say(format!("underlay-over-limits {name}"));
            }
            (UnderlayKind::Pdf, Some(map)) => match underlay::draw(dir, &fact, map, texts, fills) {
                Ok(drawn) => {
                    read += 1;
                    total += drawn.bytes;
                    if drawn.left_out {
                        say(format!("underlay-content-not-drawn {name}"));
                    }
                    if drawn.layers {
                        say(format!("underlay-layers-not-applied {name}"));
                    }
                    let mut carrier = |out: &mut Underlays, class: &str, [r, g, b]: [u8; 3]| {
                        let mut provenance = f.entity.provenance.clone();
                        provenance.handle = Some(crate::cad::ItemHandle::new(next_handle));
                        provenance.class_name = class.to_owned();
                        let carried = f.carrying(RawEntity {
                            geometry: RawGeometry::Unmapped {
                                reason: "a part of a PDF underlay's page".to_owned(),
                            },
                            provenance,
                            style: EntityStyle {
                                colour: SourceFact::Present(SourceColour::True { r, g, b }),
                                ..f.entity.style.clone()
                            },
                        });
                        let key = flat_key(&carried);
                        if let Some(host) = f.entity.provenance.handle {
                            out.places
                                .insert(crate::cad::ItemHandle::new(next_handle), host);
                        }
                        out.carriers.push((
                            key.clone(),
                            flat_key(f),
                            SourceColour::True { r, g, b },
                        ));
                        next_handle += 1;
                        (carried, key, next_handle - 1)
                    };
                    let (normal, elevation) = ([0.0, 0.0, 1.0], fact.elevation);
                    for part in drawn.parts {
                        match part {
                            underlay::Part::Stroke(geometry, [r, g, b]) => {
                                out.lines.push(f.carrying(RawEntity {
                                    geometry,
                                    provenance: f.entity.provenance.clone(),
                                    style: EntityStyle {
                                        colour: SourceFact::Present(SourceColour::True { r, g, b }),
                                        ..f.entity.style.clone()
                                    },
                                }));
                            }
                            underlay::Part::Fill(fill) => {
                                let (leaf, _, handle) = carrier(
                                    &mut out,
                                    "HATCH",
                                    [fill.rgba[0], fill.rgba[1], fill.rgba[2]],
                                );
                                out.lines.push(leaf);
                                out.annotations.insert(
                                    handle,
                                    Annotation::Fill {
                                        rings: fill
                                            .rings
                                            .iter()
                                            .map(|r| {
                                                r.iter()
                                                    .map(|p| RawVertex {
                                                        x: p[0],
                                                        y: p[1],
                                                        bulge: 0.0,
                                                    })
                                                    .collect()
                                            })
                                            .collect(),
                                        elevation,
                                        normal,
                                        pattern: None,
                                        rgba: u32::from_be_bytes(fill.rgba),
                                        unread_loops: 0,
                                        pattern_lines: Vec::new(),
                                    },
                                );
                            }
                            underlay::Part::Text(text) => {
                                let (leaf, _, handle) = carrier(&mut out, "TEXT", text.rgb);
                                out.lines.push(leaf);
                                out.annotations.insert(
                                    handle,
                                    Annotation::Text {
                                        position: [text.at[0], text.at[1], elevation],
                                        height: text.height,
                                        rotation: text.rotation,
                                        content: text.content,
                                        normal,
                                        width_factor: 1.0,
                                        oblique: 0.0,
                                        anchor: (0.0, TextAnchorV::Baseline),
                                        fit: (text.length > 0.0).then_some((text.length, false)),
                                        block_width: 0.0,
                                        line_spacing: 1.0,
                                    },
                                );
                            }
                            underlay::Part::Picture(picture) => {
                                let Some(image) = ::image::RgbaImage::from_raw(
                                    picture.width,
                                    picture.height,
                                    picture.rgba,
                                ) else {
                                    say(format!("underlay-content-not-drawn {name}"));
                                    continue;
                                };
                                let mut png = std::io::Cursor::new(Vec::new());
                                if image.write_to(&mut png, ::image::ImageFormat::Png).is_err() {
                                    say(format!("underlay-content-not-drawn {name}"));
                                    continue;
                                }
                                let (leaf, key, _) = carrier(&mut out, UNDERLAY_IMAGE, [0, 0, 0]);
                                out.lines.push(leaf);
                                let frame = crate::pvec::ImageFrame {
                                    file_name: String::new(),
                                    insert: [picture.insert[0], picture.insert[1], elevation],
                                    u: [picture.u[0], picture.u[1], 0.0],
                                    v: [picture.v[0], picture.v[1], 0.0],
                                    size: [f64::from(picture.width), f64::from(picture.height)],
                                    visible: true,
                                    clip: picture.clip,
                                    clip_inverted: picture.clip_inverted,
                                    adjust: [50, 50, 0],
                                    transparent: false,
                                    loaded: true,
                                    frame_mode: 0,
                                };
                                out.pictures.insert(
                                    key,
                                    ole_preview::OleDrawn {
                                        lines: Vec::new(),
                                        elevation,
                                        runs: Vec::new(),
                                        picture: Some((frame, png.into_inner(), false)),
                                        notes: vec![format!("underlay-content-not-drawn {name}")],
                                    },
                                );
                            }
                        }
                    }
                }
                Err(underlay::Refused::OverLimits) => say(format!("underlay-over-limits {name}")),
                Err(underlay::Refused::NotFound) => say(format!("underlay-not-found {name}")),
                Err(underlay::Refused::Page) => {
                    say(format!("underlay-page-not-found {name} {}", fact.page));
                }
                Err(underlay::Refused::Unreadable) => say(format!("underlay-unreadable {name}")),
            },
        }
    }
    out.lines.extend(lines);
    out.notes = notes;
    out
}

const SHEET_UNDERLAY_HANDLES: u64 = 1 << 61;
const MODEL_UNDERLAY_HANDLES: u64 = (1 << 61) | (1 << 60);
const UNDERLAY_IMAGE: &str = "PDFUNDERLAY_IMAGE";

#[derive(Default)]
struct Underlays {
    lines: Vec<FlatEntity>,
    places: BTreeMap<crate::cad::ItemHandle, crate::cad::ItemHandle>,
    notes: Vec<String>,
    annotations: BTreeMap<u64, Annotation>,
    pictures: BTreeMap<LeafKey, ole_preview::OleDrawn>,
    carriers: Vec<(LeafKey, LeafKey, SourceColour)>,
}

enum Shape {
    Line([f64; 6]),
    Arc {
        center: [f64; 3],
        radius: f64,
        start: f64,
        end: f64,
    },
    Circle {
        center: [f64; 3],
        radius: f64,
    },
    Poly {
        vertices: Box<[RawVertex]>,
        closed: bool,
        elevation: f64,
    },
    Other(Box<RawGeometry>),
}

const UP: [u64; 3] = [0, 0, 0x3FF0_0000_0000_0000];

const BLOCK_OVERHEAD: u64 = 16;

fn geometry_heap(g: &RawGeometry) -> u64 {
    let n = |len: usize, each: usize| (len as u64).saturating_mul(each as u64) + BLOCK_OVERHEAD;
    match g {
        RawGeometry::Polyline { vertices, .. } => n(vertices.len(), size_of::<RawVertex>()),
        RawGeometry::Spline {
            control_points,
            knots,
            weights,
            ..
        } => {
            let each = |f: &SourceFact<Vec<f64>>| match f {
                SourceFact::Present(v) => n(v.len(), size_of::<f64>()),
                _ => 0,
            };
            n(control_points.len(), size_of::<[f64; 3]>()) + each(knots) + each(weights)
        }
        RawGeometry::Insert(r) => n(r.block_name.len(), 1),
        RawGeometry::Unmapped { reason } => n(reason.len(), 1),
        _ => 0,
    }
}

impl Shape {
    fn of(g: RawGeometry) -> Self {
        let up = |n: &[f64; 3]| n.map(f64::to_bits) == UP;
        match g {
            RawGeometry::Line { start, end } => {
                Self::Line([start[0], start[1], start[2], end[0], end[1], end[2]])
            }
            RawGeometry::Arc {
                center,
                radius,
                start_angle,
                end_angle,
                normal,
            } if up(&normal) => Self::Arc {
                center,
                radius,
                start: start_angle,
                end: end_angle,
            },
            RawGeometry::Circle {
                center,
                radius,
                normal,
            } if up(&normal) => Self::Circle { center, radius },
            RawGeometry::Polyline {
                vertices,
                closed,
                elevation,
                normal,
            } if up(&normal) => Self::Poly {
                vertices: vertices.into_boxed_slice(),
                closed,
                elevation,
            },
            other => Self::Other(Box::new(other)),
        }
    }

    fn geometry(&self) -> RawGeometry {
        let up = [0.0, 0.0, 1.0];
        match self {
            Self::Line([a, b, c, d, e, f]) => RawGeometry::Line {
                start: [*a, *b, *c],
                end: [*d, *e, *f],
            },
            Self::Arc {
                center,
                radius,
                start,
                end,
            } => RawGeometry::Arc {
                center: *center,
                radius: *radius,
                start_angle: *start,
                end_angle: *end,
                normal: up,
            },
            Self::Circle { center, radius } => RawGeometry::Circle {
                center: *center,
                radius: *radius,
                normal: up,
            },
            Self::Poly {
                vertices,
                closed,
                elevation,
            } => RawGeometry::Polyline {
                vertices: vertices.to_vec(),
                closed: *closed,
                elevation: *elevation,
                normal: up,
            },
            Self::Other(g) => (**g).clone(),
        }
    }

    fn heap(&self) -> u64 {
        match self {
            Self::Poly { vertices, .. } => {
                (vertices.len() as u64).saturating_mul(size_of::<RawVertex>() as u64)
                    + BLOCK_OVERHEAD
            }
            Self::Other(g) => size_of::<RawGeometry>() as u64 + BLOCK_OVERHEAD + geometry_heap(g),
            _ => 0,
        }
    }
}

struct Leaf {
    shape: Shape,
    handle: Option<crate::cad::ItemHandle>,
    path: u32,
    matrix: u32,
    style: u32,
    class: u32,
    layer: u32,
    edge_on: bool,
    eligible: bool,
}

struct Row {
    has_handle: bool,
    handle: u64,
    path: u32,
    class: u32,
    layer: u32,
    paint: LeafPaint,
}

impl Row {
    fn key(&self) -> (bool, u64, u32, u32) {
        (self.has_handle, self.handle, self.path, self.class)
    }
}

struct Decisions {
    rows: Vec<Row>,
    names: Vec<String>,
    named: HashMap<String, u32>,
    walks: HashMap<String, u32>,
}

const NOT_KEPT: u32 = u32::MAX;

impl Decisions {
    fn of_view(included: &[ViewedEntity]) -> Self {
        let mut decisions = Self {
            rows: Vec::with_capacity(included.len()),
            names: Vec::new(),
            named: HashMap::new(),
            walks: HashMap::new(),
        };
        for e in included {
            let p = &e.entity.provenance;
            let walk = p.block_path.to_string();
            let next = u32::try_from(decisions.walks.len()).unwrap_or(u32::MAX);
            let path = *decisions.walks.entry(walk).or_insert(next);
            let (class, layer) = (
                decisions.name(&p.class_name),
                decisions.name(&e.effective_layer),
            );
            decisions.rows.push(Row {
                has_handle: p.handle.is_some(),
                handle: p.handle.map_or(0, |h| h.get()),
                path,
                class,
                layer,
                paint: e.paint,
            });
        }
        decisions.rows.sort_by_key(Row::key);
        decisions.rows.shrink_to_fit();
        decisions
    }

    fn push(&mut self, key: &LeafKey, layer: u32, paint: LeafPaint) {
        let next = u32::try_from(self.walks.len()).unwrap_or(u32::MAX);
        let path = *self.walks.entry(key.1.clone()).or_insert(next);
        let class = self.name(&key.2);
        self.rows.push(Row {
            has_handle: key.0.is_some(),
            handle: key.0.unwrap_or(0),
            path,
            class,
            layer,
            paint,
        });
    }

    fn kept(&self, key: &LeafKey) -> bool {
        self.row(key).is_some_and(|r| r.layer != NOT_KEPT)
    }

    fn layer_name(&self, key: &LeafKey) -> Option<&str> {
        self.row(key)
            .filter(|r| r.layer != NOT_KEPT)
            .map(|r| self.names[r.layer as usize].as_str())
    }

    fn name(&mut self, s: &str) -> u32 {
        if let Some(&i) = self.named.get(s) {
            return i;
        }
        let i = u32::try_from(self.names.len()).unwrap_or(u32::MAX);
        self.names.push(s.to_owned());
        self.named.insert(s.to_owned(), i);
        i
    }

    fn row(&self, key: &LeafKey) -> Option<&Row> {
        let want = (
            key.0.is_some(),
            key.0.unwrap_or(0),
            *self.walks.get(key.1.as_str())?,
            *self.named.get(key.2.as_str())?,
        );
        let end = self.rows.partition_point(|r| r.key() <= want);
        end.checked_sub(1)
            .map(|i| &self.rows[i])
            .filter(|r| r.key() == want)
    }
}

pub(crate) struct ModelPass {
    key: ViewProfile,
    excluded: Vec<ExcludedEntity>,
    skipped: Vec<SkippedInsert>,
    unplaced: Vec<UnplacedLeaf>,
    leaves: Vec<Leaf>,
    boxes: Vec<[f32; 4]>,
    paths: Vec<crate::pvec::InstancePath>,
    matrices: Vec<[f64; 6]>,
    styles: Vec<EntityStyle>,
    decisions: Decisions,
    ole: BTreeMap<LeafKey, ole_preview::OleDrawn>,
    shape_notes: Vec<String>,
    deferred: Vec<FlatEntity>,
    texts: BTreeMap<u64, crate::pvec::Annotation>,
    notes: Vec<String>,
    places: BTreeMap<crate::cad::ItemHandle, crate::cad::ItemHandle>,
    proxy_classes: BTreeSet<String>,
    proxy_coloured: BTreeSet<String>,
    shown: usize,
    held: u64,
}

fn f32_floor(x: f64) -> f32 {
    let f = x as f32;
    if f64::from(f) > x { f.next_down() } else { f }
}
fn f32_ceil(x: f64) -> f32 {
    let f = x as f32;
    if f64::from(f) < x { f.next_up() } else { f }
}

fn as_budget(e: PvecConvertError, carried: u64, ceiling: u64, layout: &str) -> PvecConvertError {
    let observed = match &e {
        PvecConvertError::View(ViewProfileError::Limit(LimitError::Exceeded {
            limit: Limit::AllocationBytes,
            observed,
            ..
        }))
        | PvecConvertError::Flatten(FlattenError::Limit {
            limit: Limit::AllocationBytes,
            observed,
            ..
        }) => *observed,
        _ => return e,
    };
    PvecConvertError::AllocationBudget {
        stage: "model pass",
        layout: layout.to_owned(),
        observed: observed.saturating_add(carried),
        ceiling,
    }
}

impl ModelPass {
    #[allow(clippy::too_many_arguments)]
    fn build<P: DwgProvider>(
        provider: &P,
        ole_previews: bool,
        underlays: Option<&Path>,
        annotate: (bool, bool),
        fonts: Option<&Path>,
        key: ViewProfile,
        view_profile: &ViewProfile,
        model: &crate::pvec::LayoutState,
        source_name: &str,
        carried: u64,
        layout: &str,
    ) -> Result<Self, PvecConvertError> {
        let ceiling = view_profile.limits.max_allocation_bytes;
        let refused = |e| as_budget(e, carried, ceiling, layout);
        let view = key
            .apply(provider)
            .map_err(|e| refused(PvecConvertError::View(e)))?;
        let mut decisions = Decisions::of_view(&view.included);
        let excluded = view.excluded;
        drop(view.included);

        let mut bounds = FlattenBounds::from_profile(view_profile);
        bounds.limits.max_allocation_bytes = key.limits.max_allocation_bytes;
        let mut flat = BlockResolver::new(provider, bounds)
            .projecting(true)
            .flatten(
                &EntityScope::Layout(model.id),
                source_name,
                &model.name,
                &mut NoProvenance,
                &mut LineageStore::new(),
            )
            .map_err(|e| refused(PvecConvertError::Flatten(e)))?;
        let (mut lines, mut leader_lines) = line_leaves(provider, &flat.entities);
        let mut shape_ctx = shapes::ShapeCtx::new(fonts);
        let symbols = shapes::symbol_leaves(
            provider,
            &flat.entities,
            &mut shape_ctx,
            (!provider.paper_space_linetype_scaling()).then_some(1.0),
        );
        let deferred = symbols.deferred;
        let mut texts = symbols.texts;
        for (new, host) in &symbols.inherits {
            if let Some(r) = decisions.row(host) {
                let (path, layer, paint) = (r.path, r.layer, r.paint);
                let class = decisions.name("TEXT");
                decisions.rows.push(Row {
                    has_handle: true,
                    handle: new.0.unwrap_or(0),
                    path,
                    class,
                    layer,
                    paint,
                });
            }
        }
        decisions.rows.sort_by_key(Row::key);
        lines.extend(symbols.leaves);
        leader_lines.extend(symbols.replaced);
        let mut ole = BTreeMap::new();
        if ole_previews {
            let (ole_lines, drawn) = ole_leaves(provider, &flat.entities);
            lines.extend(ole_lines);
            ole = drawn;
        }
        let underlay = underlay_leaves(
            provider,
            &flat.entities,
            underlays,
            annotate,
            MODEL_UNDERLAY_HANDLES,
        );
        let notes = underlay.notes;
        let places = underlay.places;
        lines.extend(underlay.lines);
        texts.extend(underlay.annotations);
        for (new, host, colour) in &underlay.carriers {
            if let Some(r) = decisions.row(host) {
                let (path, layer) = (r.path, r.layer);
                let class = decisions.name(&new.2);
                decisions.rows.push(Row {
                    has_handle: true,
                    handle: new.0.unwrap_or(0),
                    path,
                    class,
                    layer,
                    paint: LeafPaint::Colour(*colour),
                });
            }
        }
        decisions.rows.sort_by_key(Row::key);
        ole.extend(underlay.pictures);
        let proxies = proxy_leaves(provider, &flat.entities);
        lines.extend(proxies.lines);
        ole.extend(proxies.rest);
        let mut proxy_classes = proxies.classes;
        proxy_classes.insert(UNDERLAY_IMAGE.to_owned());
        let proxy_coloured = proxies.coloured;
        let flattened = flat.entities.len();
        let total = flattened + lines.len();

        let mut leaves: Vec<Leaf> = Vec::with_capacity(total);
        let mut boxes: Vec<[f32; 4]> = Vec::with_capacity(total);
        let mut paths: Vec<crate::pvec::InstancePath> = Vec::new();
        let mut path_at: HashMap<crate::pvec::InstancePath, u32> = HashMap::new();
        let mut matrices: Vec<[f64; 6]> = Vec::new();
        let mut matrix_at: HashMap<[u64; 6], u32> = HashMap::new();
        let mut styles: Vec<EntityStyle> = Vec::new();
        let mut held = 0u64;
        let mut shown = 0usize;
        let at = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
        let all = std::mem::take(&mut flat.entities)
            .into_iter()
            .chain(lines)
            .enumerate();
        for (n, f) in all {
            let kept = decisions.row(&flat_key(&f)).is_some();
            let unmapped = matches!(f.entity.geometry, RawGeometry::Unmapped { .. });
            let eligible = kept && !(unmapped && leader_lines.contains(&flat_key(&f)));
            if kept && n < flattened {
                shown += 1;
            }
            debug_assert!(f.lineage_handle().is_none());
            boxes.push(leaf_box(&f).map_or([f32::NAN; 4], |b| {
                [
                    f32_floor(b[0]),
                    f32_floor(b[1]),
                    f32_ceil(b[2]),
                    f32_ceil(b[3]),
                ]
            }));
            let (matrix, edge_on) = (f.matrix(), f.edge_on());
            let RawEntity {
                geometry,
                provenance,
                style,
            } = f.entity;
            let ProvenanceStub {
                handle,
                class_name,
                block_path,
                layer,
            } = provenance;
            let path = match path_at.get(&block_path) {
                Some(&i) => i,
                None => {
                    let i = at(paths.len());
                    path_at.insert(block_path.clone(), i);
                    paths.push(block_path);
                    i
                }
            };
            let matrix = *matrix_at
                .entry(matrix.map(f64::to_bits))
                .or_insert_with(|| {
                    matrices.push(matrix);
                    at(matrices.len() - 1)
                });
            let style = match styles
                .iter()
                .rposition(|s| same_style(s, &style))
                .filter(|_| styles.len() < 4096)
            {
                Some(i) => at(i),
                None => {
                    styles.push(style);
                    at(styles.len() - 1)
                }
            };
            let shape = Shape::of(geometry);
            held += shape.heap();
            leaves.push(Leaf {
                shape,
                handle,
                path,
                matrix,
                style,
                class: decisions.name(&class_name),
                layer: decisions.name(&layer),
                edge_on,
                eligible,
            });
        }
        drop((path_at, matrix_at));
        paths.shrink_to_fit();
        matrices.shrink_to_fit();
        styles.shrink_to_fit();
        let stub = |s: &str| (s.len() as u64) + BLOCK_OVERHEAD + size_of::<String>() as u64;
        held += (leaves.len() * size_of::<Leaf>()) as u64
            + (boxes.len() * size_of::<[f32; 4]>()) as u64
            + (decisions.rows.len() * size_of::<Row>()) as u64
            + (matrices.len() * size_of::<[f64; 6]>()) as u64
            + (styles.len() * size_of::<EntityStyle>()) as u64
            + paths
                .iter()
                .map(|p| {
                    size_of::<crate::pvec::InstancePath>() as u64
                        + p.steps()
                            .iter()
                            .map(|s| {
                                stub(&s.block_name) + size_of::<crate::pvec::InstancePath>() as u64
                            })
                            .sum::<u64>()
                })
                .sum::<u64>()
            + decisions.names.iter().map(|s| 2 * stub(s)).sum::<u64>()
            + decisions.walks.keys().map(|s| stub(s) + 8).sum::<u64>()
            + excluded
                .iter()
                .map(|x| {
                    size_of::<ExcludedEntity>() as u64
                        + stub(&x.class_name)
                        + stub(&x.layer)
                        + x.block_path.depth() as u64 * 64
                })
                .sum::<u64>()
            + (flat.skipped.len() * size_of::<SkippedInsert>()) as u64
            + flat
                .unplaced
                .iter()
                .map(|u| {
                    size_of::<UnplacedLeaf>() as u64
                        + geometry_heap(&u.entity.geometry)
                        + u.entity.provenance.block_path.depth() as u64 * 64
                })
                .sum::<u64>();
        Ok(Self {
            key,
            excluded,
            skipped: flat.skipped,
            unplaced: flat.unplaced,
            leaves,
            boxes,
            paths,
            matrices,
            styles,
            decisions,
            ole,
            shape_notes: shape_ctx.notes,
            deferred,
            texts,
            notes,
            places,
            proxy_classes,
            proxy_coloured,
            shown,
            held,
        })
    }

    fn len(&self) -> usize {
        self.leaves.len()
    }

    fn eligible(&self, i: usize) -> bool {
        self.leaves[i].eligible
    }

    fn bounds(&self, i: usize) -> Option<[f64; 4]> {
        let b = self.boxes[i].map(f64::from);
        b.iter().all(|v| v.is_finite()).then_some(b)
    }

    fn path_of(&self, i: usize) -> &crate::pvec::InstancePath {
        &self.paths[self.leaves[i].path as usize]
    }

    fn handle_of(&self, i: usize) -> Option<crate::cad::ItemHandle> {
        self.leaves[i].handle
    }

    fn paths(&self) -> &[crate::pvec::InstancePath] {
        &self.paths
    }

    fn layer_of(&self, key: &LeafKey) -> Option<&str> {
        self.decisions
            .row(key)
            .map(|r| self.decisions.names[r.layer as usize].as_str())
    }

    fn paint_of(&self, key: &LeafKey) -> Option<&LeafPaint> {
        self.decisions.row(key).map(|r| &r.paint)
    }

    fn keeps(&self, key: &LeafKey) -> bool {
        self.decisions.row(key).is_some()
    }

    fn leaf(&self, i: usize) -> FlatEntity {
        let l = &self.leaves[i];
        let names = &self.decisions.names;
        FlatEntity::assembled(
            RawEntity {
                geometry: l.shape.geometry(),
                provenance: ProvenanceStub {
                    handle: l.handle,
                    class_name: names[l.class as usize].clone(),
                    block_path: self.paths[l.path as usize].clone(),
                    layer: names[l.layer as usize].clone(),
                },
                style: self.styles[l.style as usize].clone(),
            },
            self.matrices[l.matrix as usize],
            l.edge_on,
        )
    }
}

fn same_style(a: &EntityStyle, b: &EntityStyle) -> bool {
    a.colour == b.colour && a.lineweight == b.lineweight && a.linetype == b.linetype
}

const OPENED_BYTES_PER_SOURCE_BYTE: u64 = 30;

fn leaf_box(f: &FlatEntity) -> Option<[f64; 4]> {
    if f.edge_on() {
        return None;
    }
    let up = |n: &[f64; 3]| n[0].abs() < 1e-9 && n[1].abs() < 1e-9 && n[2] > 0.0;
    let around = |c: &[f64; 3], r: f64| [c[0] - r, c[1] - r, c[0] + r, c[1] + r];
    let of = |points: &mut dyn Iterator<Item = [f64; 2]>| {
        points.fold(
            [
                f64::INFINITY,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
            ],
            |b, p| {
                [
                    b[0].min(p[0]),
                    b[1].min(p[1]),
                    b[2].max(p[0]),
                    b[3].max(p[1]),
                ]
            },
        )
    };
    let local = match &f.entity.geometry {
        RawGeometry::Line { start, end } => {
            of(&mut [[start[0], start[1]], [end[0], end[1]]].into_iter())
        }
        RawGeometry::Polyline {
            vertices,
            closed,
            normal,
            ..
        } if up(normal) && !vertices.is_empty() => {
            let b = of(&mut vertices.iter().map(|v| [v.x, v.y]));
            let n = vertices.len();
            let mut grow = 0.0f64;
            for i in 0..if *closed { n } else { n - 1 } {
                let (p, q) = (&vertices[i], &vertices[(i + 1) % n]);
                let c = (q.x - p.x).hypot(q.y - p.y);
                let bulge = p.bulge.abs();
                grow = grow.max(if bulge <= 1.0 {
                    bulge * c / 2.0
                } else {
                    c * (1.0 + bulge * bulge) / (2.0 * bulge)
                });
            }
            [b[0] - grow, b[1] - grow, b[2] + grow, b[3] + grow]
        }
        RawGeometry::Arc {
            center,
            radius,
            normal,
            ..
        }
        | RawGeometry::Circle {
            center,
            radius,
            normal,
        } if up(normal) => around(center, radius.abs()),
        RawGeometry::Ellipse {
            center,
            major_axis,
            minor_ratio,
            normal,
            ..
        } if up(normal) => around(
            center,
            major_axis[0].hypot(major_axis[1]) * minor_ratio.abs().max(1.0),
        ),
        RawGeometry::Spline {
            control_points,
            weights,
            ..
        } if !control_points.is_empty()
            && match weights {
                SourceFact::Absent => true,
                SourceFact::Present(w) => w.iter().all(|x| *x > 0.0),
                _ => false,
            } =>
        {
            of(&mut control_points.iter().map(|c| [c[0], c[1]]))
        }
        _ => return None,
    };
    if !local.iter().all(|v| v.is_finite()) {
        return None;
    }
    let corners = [
        f.map_point([local[0], local[1], 0.0]),
        f.map_point([local[2], local[1], 0.0]),
        f.map_point([local[0], local[3], 0.0]),
        f.map_point([local[2], local[3], 0.0]),
    ];
    let b = of(&mut corners.into_iter());
    b.iter().all(|v| v.is_finite()).then_some(b)
}

fn grown(rect: [f64; 4]) -> [f64; 4] {
    let m = 0.05 * (rect[2] - rect[0]).max(rect[3] - rect[1]) + 25.0;
    [rect[0] - m, rect[1] - m, rect[2] + m, rect[3] + m]
}

fn meets(b: [f64; 4], map: &[f64; 6], rect: [f64; 4]) -> bool {
    let [p, q, r, s, u, v] = *map;
    let at = |x: f64, y: f64| [p * x + q * y + u, r * x + s * y + v];
    let c = [
        at(b[0], b[1]),
        at(b[2], b[1]),
        at(b[0], b[3]),
        at(b[2], b[3]),
    ];
    let lo = |k: usize| c.iter().map(|p| p[k]).fold(f64::INFINITY, f64::min);
    let hi = |k: usize| c.iter().map(|p| p[k]).fold(f64::NEG_INFINITY, f64::max);
    !(hi(0) < rect[0] || lo(0) > rect[2] || hi(1) < rect[1] || lo(1) > rect[3])
}

fn ole_leaves<P: DwgProvider>(
    provider: &P,
    leaves: &[FlatEntity],
) -> (Vec<FlatEntity>, BTreeMap<LeafKey, ole_preview::OleDrawn>) {
    let (mut lines, mut drawn) = (Vec::new(), BTreeMap::new());
    for f in leaves {
        if f.entity.provenance.class_name != "OLE2FRAME"
            || !matches!(f.entity.geometry, RawGeometry::Unmapped { .. })
        {
            continue;
        }
        let Some(frame) = f
            .entity
            .provenance
            .handle
            .and_then(|h| provider.ole_frame(h))
        else {
            continue;
        };
        const MAX_FRAMES: usize = 256;
        let mut made = if drawn.len() < MAX_FRAMES {
            ole_preview::draw(frame)
        } else {
            ole_preview::OleDrawn {
                lines: Vec::new(),
                elevation: 0.0,
                runs: Vec::new(),
                picture: None,
                notes: vec![
                    "OLE2FRAME: not drawn, the conversion already drew its limit of frames"
                        .to_owned(),
                ],
            }
        };
        for points in std::mem::take(&mut made.lines) {
            lines.push(
                f.carrying(RawEntity {
                    geometry: RawGeometry::Polyline {
                        vertices: points
                            .iter()
                            .map(|p| RawVertex {
                                x: p[0],
                                y: p[1],
                                bulge: 0.0,
                            })
                            .collect(),
                        closed: false,
                        elevation: made.elevation,
                        normal: [0.0, 0.0, 1.0],
                    },
                    provenance: f.entity.provenance.clone(),
                    style: f.entity.style.clone(),
                }),
            );
        }
        drawn.insert(flat_key(f), made);
    }
    (lines, drawn)
}

struct ProxyLeaves {
    lines: Vec<FlatEntity>,
    rest: BTreeMap<LeafKey, ole_preview::OleDrawn>,
    classes: BTreeSet<String>,
    coloured: BTreeSet<String>,
    drawn: BTreeMap<String, u64>,
}

fn proxy_leaves<P: DwgProvider>(provider: &P, leaves: &[FlatEntity]) -> ProxyLeaves {
    const MAX_STROKES: usize = 1 << 18;
    let mut out = ProxyLeaves {
        lines: Vec::new(),
        rest: BTreeMap::new(),
        classes: BTreeSet::new(),
        coloured: BTreeSet::new(),
        drawn: BTreeMap::new(),
    };
    for f in leaves {
        let p = &f.entity.provenance;
        if !matches!(f.entity.geometry, RawGeometry::Unmapped { .. }) {
            continue;
        }
        let Some(mut made) = p.handle.and_then(|h| provider.proxy_graphics(h)) else {
            continue;
        };
        let mut notes = std::mem::take(&mut made.notes);
        let room = MAX_STROKES.saturating_sub(out.lines.len());
        if made.strokes.len() > room {
            made.strokes.truncate(room);
            notes.push(format!("proxy-graphics-missing {}", p.class_name));
        }
        if !made.strokes.is_empty() || !made.runs.is_empty() {
            *out.drawn.entry(made.class.clone()).or_default() += 1;
        }
        out.classes.insert(p.class_name.clone());
        for s in made.strokes {
            let mut style = f.entity.style.clone();
            if let Some(c) = s.colour {
                style.colour = SourceFact::Present(c);
                out.coloured.insert(p.class_name.clone());
            }
            if let Some(w) = s.lineweight {
                style.lineweight = SourceFact::Present(SourceLineweight::Hundredths(w));
            }
            out.lines.push(f.carrying(RawEntity {
                geometry: RawGeometry::Polyline {
                    vertices: s.vertices,
                    closed: s.closed,
                    elevation: 0.0,
                    normal: [0.0, 0.0, 1.0],
                },
                provenance: p.clone(),
                style,
            }));
        }
        out.rest.insert(
            flat_key(f),
            ole_preview::OleDrawn {
                lines: Vec::new(),
                elevation: 0.0,
                runs: made.runs,
                picture: None,
                notes,
            },
        );
    }
    out
}

type LeafKey = (Option<u64>, String, String);

fn flat_key(f: &FlatEntity) -> LeafKey {
    leaf_key_of(&f.entity.provenance)
}

fn leaf_key_of(p: &ProvenanceStub) -> (Option<u64>, String, String) {
    (
        p.handle.map(|h| h.get()),
        p.block_path.to_string(),
        p.class_name.clone(),
    )
}

fn paint_word(c: SourceColour) -> Option<u32> {
    let (r, g, b) = match c {
        SourceColour::Aci(7) => (0, 0, 0),
        SourceColour::Aci(i) => acadrust::Color::Index(i).rgb()?,
        SourceColour::True { r, g, b } => (r, g, b),
        _ => return None,
    };
    Some(u32::from_be_bytes([r, g, b, 255]))
}

fn stub(
    handle: Option<u64>,
    class_name: &str,
    block_path: crate::pvec::InstancePath,
    layer: &str,
    why: &str,
) -> RawEntity {
    RawEntity {
        style: EntityStyle::absent(),
        geometry: RawGeometry::Unmapped {
            reason: why.to_owned(),
        },
        provenance: ProvenanceStub {
            handle: handle.map(crate::cad::ItemHandle::new),
            class_name: class_name.to_owned(),
            block_path,
            layer: layer.to_owned(),
        },
    }
}

fn without_geometry(classification: Classification, warnings: Vec<String>) -> Done {
    let geometry = Normalized2DGeometry::without_geometry(classification.class())
        .expect("a refusing class carries no geometry");
    Done {
        classification,
        geometry,
        warnings,
        solid: false,
    }
}

fn classify_item(
    item: &Item<'_>,
    raw: &RawEntity,
    gate: &Gate,
    viewport: Option<crate::cad::ItemHandle>,
) -> Result<Done, PvecConvertError> {
    let class = raw.provenance.class_name.as_str();
    Ok(match item {
        Item::Model(..) => {
            unreachable!("a model leaf is put back together before it is classified")
        }
        Item::Excluded(x) => without_geometry(x.reason.classification(class), Vec::new()),
        Item::Skipped(s) => {
            let reason = match s.reason {
                SkipReason::NormalNotZ => ReasonCode::ExtrusionNotApplied,
                _ => ReasonCode::UnresolvedBlock,
            };
            without_geometry(
                Classification::refused(reason, "INSERT"),
                vec![format!("INSERT of `{}`: {}", s.block_name, s.reason.code())],
            )
        }
        Item::Unplaced(u) => without_geometry(
            Classification::refused(ReasonCode::ExtrusionNotApplied, class),
            vec![format!(
                "{class}: in a block out of the plan's plane, {}",
                u.why
            )],
        ),
        Item::Leaf(f) => classify_leaf(f, gate, viewport)?,
    })
}

fn classify_leaf(
    f: &FlatEntity,
    gate: &Gate,
    viewport: Option<crate::cad::ItemHandle>,
) -> Result<Done, PvecConvertError> {
    let class = f.entity.provenance.class_name.as_str();
    let flattened = match &f.entity.geometry {
        RawGeometry::Line { start, end } if gate.project_plan && start[2] != end[2] => {
            Some(RawEntity {
                geometry: RawGeometry::Line {
                    start: [start[0], start[1], 0.0],
                    end: [end[0], end[1], 0.0],
                },
                ..f.entity.clone()
            })
        }
        _ => None,
    };
    let subject = flattened.as_ref().unwrap_or(&f.entity);
    let mut skipped = 0usize;
    let basic = match dwg_basic::extract(subject) {
        Ok(b) => b,
        Err(BasicError::NotBasic) => return classify_spline_leaf(f, gate, viewport),
        Err(BasicError::CoincidentVertices { index }) if gate.project_plan => {
            let refused = |e: BasicError| {
                Ok(without_geometry(
                    e.classification(class),
                    vec![e.warning(class)],
                ))
            };
            let RawGeometry::Polyline {
                vertices, closed, ..
            } = &subject.geometry
            else {
                return refused(BasicError::CoincidentVertices { index });
            };
            let same = |a: &RawVertex, b: &RawVertex| match (
                Point2::checked(a.x, a.y),
                Point2::checked(b.x, b.y),
            ) {
                (Ok(p), Ok(q)) => Polyline::new(vec![p, q]).is_err(),
                _ => false,
            };
            let mut kept: Vec<RawVertex> = Vec::with_capacity(vertices.len());
            for v in vertices {
                match kept.last_mut() {
                    Some(last) if same(last, v) => {
                        *last = *v;
                        skipped += 1;
                    }
                    _ => kept.push(*v),
                }
            }
            if *closed && kept.len() > 2 && same(&kept[kept.len() - 1], &kept[0]) {
                kept.pop();
                skipped += 1;
            }
            if kept.len() < 2 {
                return refused(BasicError::CoincidentVertices { index });
            }
            let mut next = subject.clone();
            if let RawGeometry::Polyline { vertices, .. } = &mut next.geometry {
                *vertices = kept;
            }
            match dwg_basic::extract(&next) {
                Ok(b) => b,
                Err(e) => return refused(e),
            }
        }
        Err(e) => {
            return Ok(without_geometry(
                e.classification(class),
                vec![e.warning(class)],
            ));
        }
    };
    let fidelity = if f.edge_on() {
        FidelityClass::SupportedEquivalent
    } else {
        basic.classification.class()
    };
    let record = match Normalized2DGeometry::from_curve(basic.curve, fidelity) {
        Ok(r) => r,
        Err(e) => {
            return Ok(without_geometry(
                Classification::refused(ReasonCode::DegenerateGeometry, class),
                vec![format!("{class}: {e}")],
            ));
        }
    };
    let mut done = promote_leaf(f, record, gate, viewport)?;
    if skipped > 0 && done.geometry.geometry().is_some() {
        done.warnings.push(format!(
            "{class}: {skipped} repeated vertices skipped, as a plotter does"
        ));
    }
    if f.edge_on() && done.geometry.geometry().is_some() {
        done.warnings.push(format!(
            "{class}: in a block in a vertical plane, seen edge on and drawn as the segment it covers"
        ));
    }
    Ok(done)
}

fn promote_leaf(
    f: &FlatEntity,
    record: Normalized2DGeometry,
    gate: &Gate,
    viewport: Option<crate::cad::ItemHandle>,
) -> Result<Done, PvecConvertError> {
    let class = f.entity.provenance.class_name.as_str();
    let path = &f.entity.provenance.block_path;
    let prov = &f.entity.provenance;
    let step = match (path.steps().last(), viewport) {
        (Some(s), _) => s.clone(),
        (None, Some(v)) => crate::pvec::InstanceStep {
            block_name: "*VIEWPORT".into(),
            insert_handle: v,
            cell: None,
        },
        (None, None) if f.matrix() == [1.0, 0.0, 0.0, 1.0, 0.0, 0.0] => {
            return gated(record, prov, gate);
        }
        (None, None) => crate::pvec::InstanceStep {
            block_name: if f.matrix()[0] < 0.0 {
                "*PLOT_ROTATION"
            } else {
                "*PLOT_SCALE"
            }
            .into(),
            insert_handle: prov
                .handle
                .unwrap_or_else(|| crate::cad::ItemHandle::new(1)),
            cell: None,
        },
    };
    let composed = match ComposedTransform::identity().push_inner_coefficients(step, f.matrix()) {
        Ok(c) => c,
        Err(e) => {
            return Ok(without_geometry(
                e.classification(class),
                vec![e.to_string()],
            ));
        }
    };
    match promote(&record, &composed) {
        Ok(p) if p.record().geometry().is_some() => gated(p.record().clone(), prov, gate),
        Ok(p) => {
            let reason = p
                .reason()
                .map_or(ReasonCode::UnmappedSourceClass, |r| r.reason_code());
            Ok(without_geometry(
                Classification::refused(reason, class),
                Vec::new(),
            ))
        }
        Err(e) => Ok(without_geometry(
            Classification::refused(ReasonCode::UnmappedSourceClass, class),
            vec![format!("{class}: {e:?}")],
        )),
    }
}

fn is_dimension_class(class: &str) -> bool {
    class.starts_with("DIMENSION_") || matches!(class, "ARC_DIMENSION" | "LARGE_RADIAL_DIMENSION")
}

fn is_solid_class(class: &str) -> bool {
    matches!(class, "3DSOLID" | "BODY" | "REGION") || class.ends_with("SURFACE")
}

fn classify_spline_leaf(
    f: &FlatEntity,
    gate: &Gate,
    viewport: Option<crate::cad::ItemHandle>,
) -> Result<Done, PvecConvertError> {
    let class = f.entity.provenance.class_name.as_str();
    let spline = match dwg_spline::extract(&f.entity) {
        Ok(s) => s,
        Err(SplineError::NotSpline) => {
            return Ok(without_geometry(
                crate::pvec::classify_unmapped(&f.entity),
                Vec::new(),
            ));
        }
        Err(e) => {
            return Ok(without_geometry(
                e.classification(class),
                vec![format!("{class}: {e}")],
            ));
        }
    };
    let record = match Normalized2DGeometry::from_spline(&spline) {
        Ok(r) => r,
        Err(e) => {
            return Ok(without_geometry(
                Classification::refused(ReasonCode::DegenerateGeometry, class),
                vec![format!("{class}: {e}")],
            ));
        }
    };
    promote_leaf(f, record, gate, viewport)
}

fn gated(
    record: Normalized2DGeometry,
    prov: &ProvenanceStub,
    gate: &Gate,
) -> Result<Done, PvecConvertError> {
    let class = prov.class_name.as_str();
    let row = kind_of(&record).map(row_for);
    let capability = row.map(|r| {
        (
            CapabilityId::new(u32::from(r.capability.id)),
            r.capability.name,
        )
    });
    let equivalent = record.fidelity() == FidelityClass::SupportedEquivalent;
    if let Some((id, name)) = capability
        && (!gate.allowed.contains(&id) || (gate.exact_only && equivalent))
    {
        let mut warnings = Vec::new();
        match gate.policy {
            CapabilityPolicy::RejectInput => {
                return Err(PvecConvertError::CapabilityNotAllowed {
                    capability: id,
                    name,
                    source_class: class.to_owned(),
                    handle: prov.handle.map(|h| h.get()),
                    layer: prov.layer.clone(),
                    block_path: prov.block_path.to_string(),
                });
            }
            CapabilityPolicy::Downgrade => {
                warnings.push(format!(
                    "{class}: downgrade-unavailable: no exact weaker representation of {name}"
                ));
            }
            CapabilityPolicy::RejectEntity => {}
        }
        warnings.push(format!("{class}: needs capability {name} ({})", id.get()));
        return Ok(without_geometry(
            Classification::refused(ReasonCode::CapabilityNotAllowed, class),
            warnings,
        ));
    }
    let basis = if equivalent {
        Basis::Equivalent
    } else {
        Basis::Structural
    };
    Ok(Done {
        classification: Classification::supported(basis, class),
        geometry: record,
        warnings: Vec::new(),
        solid: false,
    })
}

fn entity_diagnostic(
    item: &Item<'_>,
    raw: &RawEntity,
    c: &Classification,
    layout: &str,
) -> Option<Diagnostic> {
    let code = match c.class() {
        FidelityClass::SupportedExact | FidelityClass::SupportedEquivalent => return None,
        _ if matches!(item, Item::Skipped(_)) => DiagnosticCode::InsertNotExpanded,
        FidelityClass::RequiresPVecCapability | FidelityClass::RequiresExtension => {
            DiagnosticCode::EntityRequiresCapability
        }
        FidelityClass::IgnoredByPolicy => DiagnosticCode::EntityIgnoredByPolicy,
        _ => DiagnosticCode::EntityUnsupported,
    };
    let id = c
        .reason()
        .map(|r| r.code())
        .or_else(|| c.policy_field())
        .unwrap_or("");
    let p = &raw.provenance;
    let mut d = Diagnostic::new(
        code,
        id,
        format!("{} {}: {id}", p.class_name, c.class().tag()),
    );
    d.layout = Some(layout.to_owned());
    d.handle = p.handle.map(|h| h.get());
    d.class = Some(p.class_name.clone());
    d.block_path = Some(p.block_path.to_string());
    d.layer = Some(p.layer.clone());
    Some(d)
}

fn diagnostic_event(d: &Diagnostic) -> EngineEvent {
    EngineEvent::ConversionDiagnostic {
        code: d.code.name().to_owned(),
        severity: format!("{:?}", d.severity).to_lowercase(),
        message_id: d.message_id.clone(),
        handle: d.handle,
        class: d.class.clone(),
        block_path: d.block_path.clone(),
        layer: d.layer.clone(),
    }
}

#[cfg(feature = "pvec-raster-thumbnail")]
fn thumbnail_failure(e: crate::pvec::thumbnail::ThumbnailError) -> PvecConvertError {
    match e {
        crate::pvec::thumbnail::ThumbnailError::Cancelled => PvecConvertError::Cancelled,
        crate::pvec::thumbnail::ThumbnailError::OverBudget { needed, ceiling } => {
            PvecConvertError::AllocationBudget {
                stage: "thumbnail",
                layout: String::new(),
                observed: needed,
                ceiling,
            }
        }
        other => PvecConvertError::Thumbnail(other),
    }
}

fn report_failure<T>(
    observer: Option<&dyn EngineObserver>,
    result: Result<T, PvecConvertError>,
) -> Result<T, PvecConvertError> {
    if let (Err(e), Some(o)) = (&result, observer) {
        o.on_event(diagnostic_event(&e.diagnostic()));
    }
    result
}

impl PvecConvertError {
    #[must_use]
    pub fn diagnostic(&self) -> Diagnostic {
        let d = |code, id: &str| Diagnostic::new(code, id, self.to_string());
        match self {
            PvecConvertError::Open(_) => d(DiagnosticCode::SourceOpenFailed, "open"),
            PvecConvertError::View(_) => d(DiagnosticCode::ViewFailed, "view"),
            PvecConvertError::Flatten(e) => {
                let (id, path) = match e {
                    FlattenError::BlockRecursionLimit { block_path, .. } => {
                        ("block-recursion", Some(block_path))
                    }
                    FlattenError::Limit { block_path, .. } => ("limit", Some(block_path)),
                    FlattenError::EntitiesPerBlock { block_path, .. } => {
                        ("entities-per-block", Some(block_path))
                    }
                    FlattenError::Compose(_) => ("compose", None),
                    _ => ("provider", None),
                };
                let mut out = d(DiagnosticCode::BlocksFailed, id);
                out.block_path = path.map(ToString::to_string);
                out
            }
            PvecConvertError::UnitRequired => d(DiagnosticCode::UnitRequired, "unit-required"),
            PvecConvertError::Write(_) | PvecConvertError::Components(_) => {
                d(DiagnosticCode::WriteFailed, "write")
            }
            PvecConvertError::Rasters(_) => d(DiagnosticCode::WriteFailed, "rasters"),
            PvecConvertError::NothingStorable { .. } => {
                d(DiagnosticCode::WriteFailed, "nothing-storable")
            }
            PvecConvertError::Tally(_) | PvecConvertError::Report(_) => {
                d(DiagnosticCode::ReportFailed, "report")
            }
            PvecConvertError::Publish(_) => d(DiagnosticCode::PublishFailed, "publish"),
            PvecConvertError::CapabilityNotAllowed {
                source_class,
                handle,
                layer,
                block_path,
                ..
            } => {
                let mut out = d(DiagnosticCode::CapabilityRejected, "capability-not-allowed");
                out.class = Some(source_class.clone());
                out.handle = *handle;
                out.layer = Some(layer.clone());
                out.block_path = Some(block_path.clone());
                out
            }
            #[cfg(feature = "pvec-raster-thumbnail")]
            PvecConvertError::Thumbnail(_) => d(DiagnosticCode::WriteFailed, "thumbnail"),
            PvecConvertError::Cancelled => d(DiagnosticCode::Cancelled, "cancelled"),
            PvecConvertError::Deadline => d(DiagnosticCode::Cancelled, "deadline"),
            PvecConvertError::PageRefused { .. } => d(DiagnosticCode::WriteFailed, "page-refused"),
            PvecConvertError::PlotFile(e) => d(DiagnosticCode::SourceOpenFailed, e.code()),
            PvecConvertError::AllocationBudget { .. } => {
                d(DiagnosticCode::BlocksFailed, "allocation-budget")
            }
        }
    }

    #[must_use]
    pub fn code(&self) -> &'static str {
        match self {
            PvecConvertError::Open(_) => "OPEN_FAILED",
            PvecConvertError::View(e) => match e {
                ViewProfileError::LayoutNotFound { .. } => "LAYOUT_NOT_FOUND",
                ViewProfileError::NoModelSpace { .. } => "NO_MODEL_SPACE",
                ViewProfileError::Limit(e) => e.code(),
                _ => "VIEW_FAILED",
            },
            PvecConvertError::Flatten(e) => match e {
                FlattenError::Limit { limit, .. } => limit.code(),
                FlattenError::BlockRecursionLimit { .. } => "BLOCK_CYCLE",
                _ => "FLATTEN_FAILED",
            },
            PvecConvertError::UnitRequired => "UNIT_REQUIRED",
            PvecConvertError::Write(_) => "WRITE_FAILED",
            PvecConvertError::NothingStorable { .. } => "NOTHING_STORABLE",
            PvecConvertError::Tally(_) => "TALLY_FAILED",
            PvecConvertError::Components(_) => "COMPONENTS_FAILED",
            PvecConvertError::Rasters(_) => "RASTERS_FAILED",
            PvecConvertError::Report(_) => "REPORT_FAILED",
            PvecConvertError::Publish(_) => "PUBLISH_FAILED",
            PvecConvertError::CapabilityNotAllowed { .. } => "CAPABILITY_NOT_ALLOWED",
            #[cfg(feature = "pvec-raster-thumbnail")]
            PvecConvertError::Thumbnail(_) => "THUMBNAIL_FAILED",
            PvecConvertError::Cancelled => "CANCELLED",
            PvecConvertError::Deadline => "DEADLINE",
            PvecConvertError::PageRefused { .. } => "PAGE_REFUSED",
            PvecConvertError::PlotFile(_) => "PLOT_FILE_REFUSED",
            PvecConvertError::AllocationBudget { .. } => Limit::AllocationBytes.code(),
        }
    }

    fn settled(self, cancel: &CancelToken) -> Self {
        match self {
            PvecConvertError::Cancelled if cancel.deadline_passed() => PvecConvertError::Deadline,
            other => other,
        }
    }
}

pub(super) fn read_revision<'s>(
    source: CadSource<'s>,
    kind: u16,
    revision: &mut SourceRevision,
) -> std::io::Result<std::borrow::Cow<'s, [u8]>> {
    let bytes = match source {
        CadSource::Path(p) => std::borrow::Cow::Owned(std::fs::read(p)?),
        CadSource::Bytes(b) => std::borrow::Cow::Borrowed(b),
    };
    revision.source_digest = Sha256::digest(&bytes).into();
    revision.source_length = bytes.len() as u64;
    revision.source_kind = kind;
    Ok(bytes)
}
