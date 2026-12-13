use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::dedupe::{DedupeStrategy, content_digest_for};
use crate::engine::EngineConfig;
use crate::geo::{GeoTransform, PixelOrigin};
use crate::pixel::PixelFormat;
use crate::planner::{Layout, PyramidPlan, TileCoord};
use crate::pmtiles::writer::{Writer, WriterOptions};
use crate::pmtiles::{
    Compression, GeoTransformMetadata, Header, LibviprsMetadata, Metadata, PmTilesError, TileType,
};
use crate::resume::{ResumeMode, RunLock};
use crate::sink::{EmissionOrder, SinkError, Tile, TileFormat, TileSink, encode_jpeg, encode_png};

const JOB_DIR_SUFFIX: &str = ".job";

pub fn tile_coord_to_zxy(coord: TileCoord) -> Result<(u8, u32, u32), PmTilesError> {
    let z = u8::try_from(coord.level).map_err(|_| PmTilesError::ZoomOutOfRange {
        zoom: u8::MAX,
        max: crate::pmtiles::tileid::MAX_ZOOM,
    })?;
    crate::pmtiles::zxy_to_tileid(z, coord.col, coord.row)?;
    Ok((z, coord.col, coord.row))
}

pub fn layout_is_zxy(layout: Layout) -> bool {
    matches!(layout, Layout::Xyz | Layout::Google)
}

enum WriterState {
    Pending,
    Open(Box<Writer<File>>),
    Done(Option<Header>),
}

pub struct PmTilesSink {
    out_path: PathBuf,
    job_dir: PathBuf,
    plan: PyramidPlan,
    tile_format: TileFormat,
    options: WriterOptions,
    writer: Mutex<WriterState>,
    engine_config: Mutex<Option<EngineConfig>>,
    geo_transform: Option<GeoTransformMetadata>,
    dedupe_strategy: Mutex<DedupeStrategy>,
    emission_order: EmissionOrder,
    lock: Mutex<Option<RunLock>>,
}

impl std::fmt::Debug for PmTilesSink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PmTilesSink")
            .field("out_path", &self.out_path)
            .field("tile_format", &self.tile_format)
            .field("layout", &self.plan.layout)
            .finish_non_exhaustive()
    }
}

impl PmTilesSink {
    pub fn builder(path: impl Into<PathBuf>) -> PmTilesSinkBuilder {
        PmTilesSinkBuilder {
            out_path: path.into(),
            plan: None,
            tile_format: TileFormat::Png,
            metadata: None,
            options: None,
            resume_mode: ResumeMode::Overwrite,
            ordered_emission: false,
            geo_transform: None,
        }
    }

    pub fn try_new(
        path: impl Into<PathBuf>,
        plan: PyramidPlan,
        tile_format: TileFormat,
    ) -> Result<Self, SinkError> {
        Self::builder(path)
            .plan(plan)
            .tile_format(tile_format)
            .build()
    }

    pub fn out_path(&self) -> &Path {
        &self.out_path
    }

    pub fn tile_format(&self) -> TileFormat {
        self.tile_format
    }

    pub fn job_dir(&self) -> &Path {
        &self.job_dir
    }

    pub fn published_header(&self) -> Option<Header> {
        match &*self.writer.lock().ok()? {
            WriterState::Done(Some(header)) => Some(*header),
            _ => None,
        }
    }

    fn encode(&self, tile: &Tile) -> Result<Vec<u8>, SinkError> {
        match self.tile_format {
            TileFormat::Png => encode_png(&tile.raster),
            TileFormat::Jpeg { quality } => encode_jpeg(
                &tile.raster,
                quality,
                crate::sink::background_from(&self.engine_config),
            ),
            TileFormat::Webp => crate::sink::encode_webp(&tile.raster),
            TileFormat::Raw => Err(SinkError::PmTiles(PmTilesError::UnsupportedTileFormat {
                format: "raw",
            })),
        }
    }

    fn lock_writer(&self) -> Result<std::sync::MutexGuard<'_, WriterState>, SinkError> {
        self.writer
            .lock()
            .map_err(|e| SinkError::Other(format!("pmtiles writer mutex poisoned: {e}")))
    }

    fn metadata_for(&self, pixel_format: PixelFormat) -> Metadata {
        let mut metadata = self.options.metadata.clone();
        let config = self
            .engine_config
            .lock()
            .map(|guard| guard.clone())
            .unwrap_or_default();

        let generation = crate::manifest::GenerationSettings {
            tile_size: self.plan.tile_size,
            overlap: self.plan.overlap,
            layout: self.plan.layout,
            format: self.tile_format,
            concurrency: config.as_ref().map_or(0, |c| c.concurrency),
            background_rgb: config
                .as_ref()
                .map_or([255, 255, 255], |c| c.background_rgb),
            blank_strategy: config
                .as_ref()
                .map_or(crate::engine::BlankTileStrategy::Emit, |c| {
                    c.blank_tile_strategy
                }),
            centre: self.plan.centre,
            skip_blanks: config.as_ref().is_some_and(|c| c.skip_blanks),
        };
        let source = crate::manifest::SourceMetadata {
            width: self.plan.image_width,
            height: self.plan.image_height,
            pixel_format,
            bytes_hash: config.as_ref().and_then(|c| c.source_content_hash.clone()),
        };

        let mut vnd = LibviprsMetadata::new(source, generation);
        vnd.geo_transform = self.geo_transform;
        metadata.vnd_libviprs = Some(vnd);
        if metadata.name.is_none() {
            metadata.name = self
                .out_path
                .file_stem()
                .map(|stem| stem.to_string_lossy().into_owned());
        }
        metadata
    }

    fn with_writer<T>(
        &self,
        pixel_format: PixelFormat,
        body: impl FnOnce(&mut Writer<File>) -> Result<T, PmTilesError>,
    ) -> Result<T, SinkError> {
        let mut guard = self.lock_writer()?;
        if matches!(&*guard, WriterState::Pending) {
            let mut options = self.options.clone();
            options.metadata = self.metadata_for(pixel_format);
            let writer = Writer::create(&self.out_path, options).map_err(SinkError::PmTiles)?;
            *guard = WriterState::Open(Box::new(writer));
        }
        match &mut *guard {
            WriterState::Open(writer) => body(writer).map_err(SinkError::PmTiles),
            WriterState::Done(_) => Err(SinkError::Unsupported(
                "the PMTiles sink is already finished".to_string(),
            )),
            WriterState::Pending => unreachable!("just opened above"),
        }
    }
}

impl Drop for PmTilesSink {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.lock.lock() {
            drop(guard.take());
        }
        let _ = std::fs::remove_dir(&self.job_dir);
    }
}

#[derive(Debug, Clone)]
pub struct PmTilesSinkBuilder {
    out_path: PathBuf,
    plan: Option<PyramidPlan>,
    tile_format: TileFormat,
    metadata: Option<Metadata>,
    options: Option<WriterOptions>,
    resume_mode: ResumeMode,
    ordered_emission: bool,
    geo_transform: Option<GeoTransformMetadata>,
}

impl PmTilesSinkBuilder {
    pub fn geo_transform(mut self, transform: GeoTransform, pixel_origin: PixelOrigin) -> Self {
        self.geo_transform = Some(GeoTransformMetadata::new(transform, pixel_origin));
        self
    }

    pub fn plan(mut self, plan: PyramidPlan) -> Self {
        self.plan = Some(plan);
        self
    }

    pub fn tile_format(mut self, tile_format: TileFormat) -> Self {
        self.tile_format = tile_format;
        self
    }

    pub fn metadata(mut self, metadata: Metadata) -> Self {
        self.metadata = Some(metadata);
        self
    }

    pub fn writer_options(mut self, options: WriterOptions) -> Self {
        self.options = Some(options);
        self
    }

    pub fn resume_mode(mut self, mode: ResumeMode) -> Self {
        self.resume_mode = mode;
        self
    }

    pub fn ordered_emission(mut self, ordered: bool) -> Self {
        self.ordered_emission = ordered;
        self
    }

    pub fn build(self) -> Result<PmTilesSink, SinkError> {
        let plan = self
            .plan
            .ok_or(SinkError::MissingField("PmTilesSinkBuilder::plan"))?;

        match self.resume_mode {
            ResumeMode::Overwrite | ResumeMode::Verify => {}
            ResumeMode::Resume => {
                return Err(SinkError::UnsupportedResumeMode {
                    mode: self.resume_mode,
                });
            }
        }
        if let Some(geo) = &self.geo_transform
            && let Some(i) = geo.coefficients.iter().position(|c| !c.is_finite())
        {
            return Err(SinkError::Unsupported(format!(
                "geo transform coefficient {i} is {}, and the metadata is JSON, which \
                 cannot hold a non-finite number",
                geo.coefficients[i]
            )));
        }
        if !layout_is_zxy(plan.layout) {
            return Err(SinkError::Unsupported(format!(
                "{:?} layout is not addressed by (z, x, y), so it has no PMTiles \
                 tile ids; use Layout::Xyz or Layout::Google",
                plan.layout
            )));
        }
        let tile_type =
            TileType::try_from_tile_format(self.tile_format).map_err(SinkError::PmTiles)?;

        let mut options = self.options.unwrap_or_default();
        options.tile_type = tile_type;
        options.tile_compression = Compression::None;
        if let Some(metadata) = self.metadata {
            options.metadata = metadata;
        }

        let mut job_dir = self.out_path.clone().into_os_string();
        job_dir.push(JOB_DIR_SUFFIX);
        let job_dir = PathBuf::from(job_dir);
        let lock = RunLock::acquire(&job_dir).map_err(SinkError::RunLock)?;

        Ok(PmTilesSink {
            out_path: self.out_path,
            job_dir,
            plan,
            tile_format: self.tile_format,
            options,
            geo_transform: self.geo_transform,
            writer: Mutex::new(WriterState::Pending),
            engine_config: Mutex::new(None),
            dedupe_strategy: Mutex::new(DedupeStrategy::default()),
            emission_order: if self.ordered_emission {
                EmissionOrder::TileId
            } else {
                EmissionOrder::Cascade
            },
            lock: Mutex::new(Some(lock)),
        })
    }
}

impl TileSink for PmTilesSink {
    fn write_tile(&self, tile: &Tile) -> Result<(), SinkError> {
        if self
            .plan
            .tile_path(tile.coord, self.tile_format.extension())
            .is_none()
        {
            return Err(SinkError::InvalidCoord { coord: tile.coord });
        }
        let (z, x, y) = tile_coord_to_zxy(tile.coord).map_err(SinkError::PmTiles)?;

        let bytes = self.encode(tile)?;

        let strategy = {
            let guard = self
                .dedupe_strategy
                .lock()
                .map_err(|e| SinkError::Other(format!("pmtiles dedupe mutex poisoned: {e}")))?;
            *guard
        };
        let digest = content_digest_for(strategy, &bytes).1;

        self.with_writer(tile.raster.format(), |writer| {
            writer.add_tile(z, x, y, &bytes, digest)
        })
    }

    fn finish(&self) -> Result<(), SinkError> {
        let mut guard = self.lock_writer()?;
        let writer = match std::mem::replace(&mut *guard, WriterState::Done(None)) {
            WriterState::Open(writer) => *writer,
            WriterState::Pending => {
                let mut options = self.options.clone();
                options.metadata = self.metadata_for(PixelFormat::Rgb8);
                Writer::create(&self.out_path, options).map_err(SinkError::PmTiles)?
            }
            WriterState::Done(_) => {
                return Err(SinkError::Unsupported(
                    "the PMTiles sink is already finished".to_string(),
                ));
            }
        };

        let finished = writer.finish().map_err(SinkError::PmTiles)?;
        *guard = WriterState::Done(Some(finished.header));
        Ok(())
    }

    fn content_format(&self) -> Option<TileFormat> {
        Some(self.tile_format)
    }

    fn checkpoint_root(&self) -> Option<&Path> {
        None
    }

    fn open_pyramid_reader(
        &self,
    ) -> Result<Option<Box<dyn crate::pyramid_reader::PyramidReader>>, SinkError> {
        let reader = crate::pyramid_reader::PmTilesPyramidReader::try_open(&self.out_path)
            .map_err(SinkError::PyramidRead)?;
        Ok(Some(Box::new(reader)))
    }

    fn sync_pending(&self) -> Result<(), SinkError> {
        let mut guard = self.lock_writer()?;
        match &mut *guard {
            WriterState::Open(writer) => writer.sync_pending().map_err(SinkError::PmTiles),
            WriterState::Pending | WriterState::Done(_) => Ok(()),
        }
    }

    fn record_engine_config(&self, config: &EngineConfig) {
        if let Ok(mut guard) = self.engine_config.lock() {
            *guard = Some(config.clone());
        }
        if let Ok(mut guard) = self.dedupe_strategy.lock() {
            *guard = config.dedupe_strategy.unwrap_or_default();
        }
    }

    fn check_resume_mode(&self, mode: ResumeMode) -> Result<(), SinkError> {
        match mode {
            ResumeMode::Overwrite | ResumeMode::Verify => Ok(()),
            ResumeMode::Resume => Err(SinkError::UnsupportedResumeMode { mode }),
        }
    }

    fn seed_completed_tile(&self, _tile: &Tile) -> Result<(), SinkError> {
        Err(SinkError::UnsupportedResumeMode {
            mode: ResumeMode::Resume,
        })
    }

    fn emission_order(&self) -> EmissionOrder {
        self.emission_order
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planner::PyramidPlanner;
    use crate::raster::Raster;

    fn plan() -> PyramidPlan {
        PyramidPlanner::new(512, 512, 256, 0, Layout::Xyz)
            .expect("a square plan is valid")
            .plan()
    }

    fn tile(coord: TileCoord) -> Tile {
        Tile {
            coord,
            raster: Raster::new(8, 8, PixelFormat::Rgb8, vec![3u8; 8 * 8 * 3])
                .expect("a small raster"),
            blank: false,
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn a_poisoned_writer_lock_is_a_typed_error_not_a_panic() {
        let dir = tempfile::tempdir().expect("tempdir");
        let sink = PmTilesSink::builder(dir.path().join("poison.pmtiles"))
            .plan(plan())
            .build()
            .expect("the sink builds");

        let died = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = sink.writer.lock().expect("the lock is clean here");
            panic!("a writer thread died mid-archive");
        }));
        assert!(died.is_err(), "the control: the helper really did panic");

        let coord = TileCoord {
            level: 0,
            col: 0,
            row: 0,
        };
        match sink.write_tile(&tile(coord)) {
            Err(SinkError::Other(message)) => assert!(
                message.contains("poisoned"),
                "the error must name the poison, got {message}"
            ),
            other => panic!("a poisoned lock must be a typed error, got {other:?}"),
        }
        match sink.finish() {
            Err(SinkError::Other(message)) => assert!(message.contains("poisoned")),
            other => panic!("finish must refuse a poisoned lock too, got {other:?}"),
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn finishing_without_a_single_tile_publishes_nothing() {
        let dir = tempfile::tempdir().expect("tempdir");
        let out = dir.path().join("empty.pmtiles");
        let sink = PmTilesSink::builder(&out)
            .plan(plan())
            .build()
            .expect("the sink builds");

        assert!(sink.finish().is_err(), "an empty archive has no encoding");
        assert!(
            !out.exists(),
            "a refused finalise must leave nothing wearing the archive's name"
        );
        assert_eq!(sink.published_header(), None);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn dropping_a_sink_mid_run_leaves_no_archive() {
        let dir = tempfile::tempdir().expect("tempdir");
        let out = dir.path().join("abandoned.pmtiles");
        {
            let sink = PmTilesSink::builder(&out)
                .plan(plan())
                .build()
                .expect("the sink builds");
            for col in 0..2 {
                let coord = TileCoord {
                    level: 9,
                    col,
                    row: 0,
                };
                sink.write_tile(&tile(coord)).expect("the sink takes it");
            }
        }
        assert!(!out.exists(), "an abandoned run publishes nothing");
        assert!(
            !dir.path().join("abandoned.pmtiles.job").exists(),
            "and it takes its sidecar with it"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn the_published_header_is_available_without_reopening_the_archive() {
        let dir = tempfile::tempdir().expect("tempdir");
        let out = dir.path().join("header.pmtiles");
        let sink = PmTilesSink::builder(&out)
            .plan(plan())
            .build()
            .expect("the sink builds");

        assert_eq!(sink.published_header(), None, "nothing is published yet");
        for col in 0..2 {
            sink.write_tile(&tile(TileCoord {
                level: 9,
                col,
                row: 0,
            }))
            .expect("the sink takes it");
        }
        sink.finish().expect("the archive publishes");

        let header = sink
            .published_header()
            .expect("a published archive has a header");
        assert_eq!(header.tile_type, TileType::Png);
        assert_eq!(header.addressed_tiles_count, 2);
        assert_eq!(
            header.tile_contents_count, 1,
            "two identical tiles are one payload, on the default strategy"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn a_coordinate_outside_the_plan_is_refused() {
        let dir = tempfile::tempdir().expect("tempdir");
        let sink = PmTilesSink::builder(dir.path().join("coord.pmtiles"))
            .plan(plan())
            .build()
            .expect("the sink builds");

        let coord = TileCoord {
            level: 9,
            col: 4_000,
            row: 0,
        };
        match sink.write_tile(&tile(coord)) {
            Err(SinkError::InvalidCoord { coord: got }) => assert_eq!(got, coord),
            other => panic!("an impossible coordinate must be refused, got {other:?}"),
        }
    }

    #[test]
    fn a_level_above_the_zoom_ceiling_is_refused() {
        for level in [32u32, 256, u32::MAX] {
            let coord = TileCoord {
                level,
                col: 0,
                row: 0,
            };
            assert!(
                tile_coord_to_zxy(coord).is_err(),
                "level {level} is not addressable and must not be masked into one that is"
            );
        }
        assert_eq!(
            tile_coord_to_zxy(TileCoord {
                level: 31,
                col: 0,
                row: 0
            })
            .expect("zoom 31 is addressable"),
            (31, 0, 0)
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn the_archive_records_the_source_digest_from_the_engine_config() {
        use crate::pmtiles::header::HEADER_BYTES;

        let dir = tempfile::tempdir().expect("tempdir");
        let src = Raster::new(512, 512, PixelFormat::Rgb8, {
            (0..512 * 512 * 3).map(|i| (i % 251) as u8).collect()
        })
        .expect("a gradient raster");

        let bytes_hash = |name: &str, config: crate::engine::EngineConfig| {
            let out = dir.path().join(name);
            let sink = PmTilesSink::builder(&out)
                .plan(plan())
                .build()
                .expect("the sink builds");
            crate::engine::generate_pyramid_observed(
                &src,
                &plan(),
                &sink,
                &config,
                &crate::observe::NoopObserver,
            )
            .expect("the run succeeds");
            let bytes = std::fs::read(&out).expect("the archive is readable");
            let header = Header::try_decode(&bytes[..HEADER_BYTES]).expect("a v3 header");
            let start = header.metadata_offset as usize;
            let end = start + header.metadata_length as usize;
            let raw = header
                .internal_compression
                .decompress(&bytes[start..end], 1 << 22)
                .expect("the metadata decompresses");
            let v: serde_json::Value = serde_json::from_slice(&raw).expect("JSON metadata");
            v["vnd.libviprs"]["source"]["bytes_hash"]
                .as_str()
                .map(str::to_owned)
        };

        let hashed = crate::engine::EngineConfig {
            source_content_hash: Some("abc123".to_string()),
            ..Default::default()
        };
        assert_eq!(
            bytes_hash("hashed.pmtiles", hashed).as_deref(),
            Some("abc123"),
            "the archive must carry the digest the run was given"
        );
        assert_eq!(
            bytes_hash("plain.pmtiles", crate::engine::EngineConfig::default()),
            None,
            "the control: no digest given, none recorded"
        );
    }
}
