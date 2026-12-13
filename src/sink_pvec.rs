use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use pvec_facade::PvecWriter;
use pvec_facade::unstable::{RasterId, TileIn};
use thiserror::Error;

use crate::engine::EngineConfig;
use crate::engine::is_blank_tile;
use crate::planner::PyramidPlan;
use crate::raster_pvec::container::{RasterWriteError, placement};
use crate::raster_pvec::pyramid::{RasterPyramid, RasterPyramidOptions, cut_tile};
use crate::raster_pvec::tiles::check_tile_len;
use crate::sink::{SinkError, Tile, TileFormat, TileSink};

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum PvecSinkError {
    #[error("PVec's writer refused the artifact")]
    Pvec(#[source] pvec_facade::PvecError),
    #[error("publishing the artifact failed")]
    Io(#[source] std::io::Error),
}

pub struct PvecSink {
    writer: Mutex<PvecWriter>,
    plan: PyramidPlan,
    format: TileFormat,
    bilevel: Option<u8>,
    skip_blanks: bool,
    config: Mutex<Option<EngineConfig>>,
    stored: AtomicU64,
    dropped: AtomicU64,
}

impl PvecSink {
    pub fn new(
        mut writer: PvecWriter,
        pyramid: &RasterPyramid,
        options: &RasterPyramidOptions,
    ) -> Result<Self, RasterWriteError> {
        writer
            .rasters(&[placement(pyramid)?])
            .map_err(RasterWriteError::Pvec)?;
        Ok(Self {
            writer: Mutex::new(writer),
            plan: pyramid.plan.clone(),
            format: options.tile_format,
            bilevel: options.bilevel_threshold,
            skip_blanks: options.skip_blanks,
            config: Mutex::new(None),
            stored: AtomicU64::new(0),
            dropped: AtomicU64::new(0),
        })
    }

    #[must_use]
    pub fn stored_tiles(&self) -> u64 {
        self.stored.load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn dropped_padding_tiles(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn into_writer(self) -> PvecWriter {
        self.writer
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub fn finish_to(self, dest: &Path, staging: &Path) -> Result<(), PvecSinkError> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let staged = staging.join(format!(
            ".pvec-sink-{}-{}.tmp",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let writer = self.into_writer();
        let published = (|| -> Result<(), PvecSinkError> {
            let file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&staged)
                .map_err(PvecSinkError::Io)?;
            let mut out = std::io::BufWriter::new(file);
            writer.finish_to(&mut out).map_err(PvecSinkError::Pvec)?;
            let file = out
                .into_inner()
                .map_err(|e| PvecSinkError::Io(e.into_error()))?;
            file.sync_all().map_err(PvecSinkError::Io)?;
            drop(file);
            std::fs::rename(&staged, dest).map_err(PvecSinkError::Io)
        })();
        if published.is_err() {
            let _ = std::fs::remove_file(&staged);
        }
        published
    }
}

impl TileSink for PvecSink {
    fn write_tile(&self, tile: &Tile) -> Result<(), SinkError> {
        if self.skip_blanks && is_blank_tile(&tile.raster) {
            return Ok(());
        }
        let Some(bytes) = cut_tile(&self.plan, self.format, &self.config, self.bilevel, tile)?
        else {
            self.dropped.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        };
        check_tile_len(self.plan.tile_size, bytes.len())
            .map_err(|e| SinkError::Other(e.to_string()))?;
        let c = tile.coord;
        let tile = TileIn {
            level: c.level,
            col: c.col,
            row: c.row,
            bytes,
        };
        let id = RasterId::new(0).expect("0 is a valid RasterId");
        crate::poison::recover(&self.writer)
            .raster_tiles(id, vec![tile])
            .map_err(|e| SinkError::Other(format!("PVec's writer refused a tile: {e}")))?;
        self.stored.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn record_engine_config(&self, config: &EngineConfig) {
        *crate::poison::recover(&self.config) = Some(config.clone());
    }
}
