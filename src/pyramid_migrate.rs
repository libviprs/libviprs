use std::path::{Path, PathBuf};

use crate::planner::PyramidPlan;
use crate::pmtiles::writer::{Writer, WriterOptions};
use crate::pmtiles::{Compression, PmTilesError, TileType};
use crate::pyramid_reader::{DirectoryPyramidReader, PyramidReadError, PyramidReader};
use crate::resume::ResumeMode;
use crate::sink::{SinkError, TileFormat};
use crate::sink_pmtiles::{layout_is_zxy, tile_coord_to_zxy};

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum MigrateError {
    #[error("reading the source pyramid failed: {0}")]
    Read(#[from] PyramidReadError),
    #[error("{0}")]
    Refused(#[from] SinkError),
    #[error("writing the archive failed: {0}")]
    Write(#[from] PmTilesError),
}

#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct MigrateOptions {
    pub tile_format: Option<TileFormat>,
    pub resume_mode: ResumeMode,
    pub writer: WriterOptions,
}

impl Default for MigrateOptions {
    fn default() -> Self {
        Self {
            tile_format: None,
            resume_mode: ResumeMode::Overwrite,
            writer: WriterOptions::default(),
        }
    }
}

impl MigrateOptions {
    pub fn with_tile_format(mut self, format: TileFormat) -> Self {
        self.tile_format = Some(format);
        self
    }

    pub fn with_resume_mode(mut self, mode: ResumeMode) -> Self {
        self.resume_mode = mode;
        self
    }

    pub fn with_writer(mut self, writer: WriterOptions) -> Self {
        self.writer = writer;
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct MigrateReport {
    pub coords_visited: u64,
    pub tiles_written: u64,
    pub tiles_absent: u64,
    pub distinct_payloads: u64,
    pub spilled_run_count: usize,
    pub tile_format: TileFormat,
    pub out_path: PathBuf,
}

pub fn migrate_to_pmtiles(
    reader: &dyn PyramidReader,
    plan: &PyramidPlan,
    out: impl AsRef<Path>,
    options: MigrateOptions,
) -> Result<MigrateReport, MigrateError> {
    let out = out.as_ref();

    if !matches!(options.resume_mode, ResumeMode::Overwrite) {
        return Err(SinkError::UnsupportedResumeMode {
            mode: options.resume_mode,
        }
        .into());
    }
    if !layout_is_zxy(plan.layout) {
        return Err(SinkError::Unsupported(format!(
            "{:?} layout is not addressed by (z, x, y), so it has no PMTiles \
             tile ids; use Layout::Xyz or Layout::Google",
            plan.layout
        ))
        .into());
    }
    let tile_format = options
        .tile_format
        .or_else(|| reader.tile_format())
        .ok_or(SinkError::MissingField("MigrateOptions::tile_format"))?;
    let tile_type = TileType::from_tile_format(tile_format).map_err(SinkError::PmTiles)?;

    let mut writer_options = options.writer;
    writer_options.tile_type = tile_type;
    writer_options.tile_compression = Compression::None;

    let mut writer = Writer::create(out, writer_options)?;

    let mut coords_visited = 0u64;
    let mut tiles_written = 0u64;
    let mut tiles_absent = 0u64;
    for coord in plan.tile_coords() {
        coords_visited += 1;
        let Some(bytes) = reader.tile(coord)? else {
            tiles_absent += 1;
            continue;
        };
        let (z, x, y) = tile_coord_to_zxy(coord).map_err(SinkError::PmTiles)?;
        writer.add_tile(z, x, y, &bytes)?;
        tiles_written += 1;
    }

    let distinct_payloads = writer.staged_payload_count() as u64;
    let spilled_run_count = writer.spilled_run_count();
    writer.finish()?;

    Ok(MigrateReport {
        coords_visited,
        tiles_written,
        tiles_absent,
        distinct_payloads,
        spilled_run_count,
        tile_format,
        out_path: out.to_path_buf(),
    })
}

pub fn migrate_directory_to_pmtiles(
    reader: &DirectoryPyramidReader,
    out: impl AsRef<Path>,
    options: MigrateOptions,
) -> Result<MigrateReport, MigrateError> {
    migrate_to_pmtiles(reader, reader.plan(), out, options)
}
