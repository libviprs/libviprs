use std::path::{Path, PathBuf};

use crate::planner::{Layout, PyramidPlan, TileCoord};
use crate::sink::TileFormat;

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum PyramidReadError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("pmtiles error: {0}")]
    PmTiles(#[from] crate::pmtiles::PmTilesError),
    #[error("the pyramid does not describe itself: {0}")]
    NoDescription(String),
    #[error("{path} is not {expected}")]
    NotAPyramid { path: PathBuf, expected: String },
    #[error(
        "the pyramid is structurally damaged ({} finding(s)); the first is: {}",
        .findings.len(),
        .findings.first().map(ToString::to_string).unwrap_or_else(|| "(none recorded)".to_string())
    )]
    StructuralDefects {
        findings: Vec<crate::pmtiles::validate::Finding>,
    },
    #[error("this pyramid cannot count the tiles it addresses: {0}")]
    NotCountable(String),
    #[error(
        "this archive was written by libviprs {libviprs_version} and this build \
         ({}) cannot parse what it recorded: {source}",
        env!("CARGO_PKG_VERSION")
    )]
    MetadataFromANewerLibviprs {
        libviprs_version: String,
        #[source]
        source: crate::pmtiles::PmTilesError,
    },
}

#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct PyramidDescription {
    pub min_level: u32,
    pub max_level: u32,
    pub tile_size: Option<u32>,
    pub layout: Option<Layout>,
    pub format: Option<TileFormat>,
    pub source_width: Option<u32>,
    pub source_height: Option<u32>,
    pub overlap: Option<u32>,
}

impl PyramidDescription {
    pub fn new(min_level: u32, max_level: u32) -> Self {
        Self {
            min_level,
            max_level,
            tile_size: None,
            layout: None,
            format: None,
            source_width: None,
            source_height: None,
            overlap: None,
        }
    }

    #[must_use]
    pub fn with_tile_size(mut self, tile_size: u32) -> Self {
        self.tile_size = Some(tile_size);
        self
    }

    #[must_use]
    pub fn with_layout(mut self, layout: Layout) -> Self {
        self.layout = Some(layout);
        self
    }

    #[must_use]
    pub fn with_format(mut self, format: TileFormat) -> Self {
        self.format = Some(format);
        self
    }

    #[must_use]
    pub fn with_source_size(mut self, width: u32, height: u32) -> Self {
        self.source_width = Some(width);
        self.source_height = Some(height);
        self
    }

    #[must_use]
    pub fn with_overlap(mut self, overlap: u32) -> Self {
        self.overlap = Some(overlap);
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct StructuralSummary {
    pub addressed_tiles: Option<u64>,
    pub offsets_bounded: bool,
}

impl StructuralSummary {
    pub fn new() -> Self {
        Self {
            addressed_tiles: None,
            offsets_bounded: false,
        }
    }

    #[must_use]
    pub fn with_addressed_tiles(mut self, addressed_tiles: u64) -> Self {
        self.addressed_tiles = Some(addressed_tiles);
        self
    }

    #[must_use]
    pub fn with_offsets_bounded(mut self, offsets_bounded: bool) -> Self {
        self.offsets_bounded = offsets_bounded;
        self
    }
}

impl Default for StructuralSummary {
    fn default() -> Self {
        Self::new()
    }
}

pub trait PyramidReader: Send + Sync {
    fn describe(&self) -> Result<PyramidDescription, PyramidReadError>;

    fn structural_summary(&self) -> Result<StructuralSummary, PyramidReadError> {
        Ok(StructuralSummary::new())
    }

    #[deprecated(
        since = "0.5.0",
        note = "nothing calls this; implement `PyramidReader::structural_summary` instead, \
                which answers the same check and the addressed count from one walk"
    )]
    fn self_check(&self) -> Result<(), PyramidReadError> {
        self.structural_summary().map(|_| ())
    }

    fn addressed_tiles(&self) -> Result<u64, PyramidReadError> {
        self.structural_summary()?.addressed_tiles.ok_or_else(|| {
            PyramidReadError::NotCountable(
                "this pyramid cannot count the coordinates it addresses".to_string(),
            )
        })
    }

    fn tile(&self, coord: TileCoord) -> Result<Option<Vec<u8>>, PyramidReadError>;

    fn tile_len(&self, coord: TileCoord) -> Result<Option<u64>, PyramidReadError> {
        Ok(self.tile(coord)?.map(|bytes| bytes.len() as u64))
    }

    fn tile_format(&self) -> Option<TileFormat> {
        None
    }
}

#[derive(Debug)]
pub struct DirectoryPyramidReader {
    base_dir: PathBuf,
    plan: PyramidPlan,
    format: TileFormat,
}

impl DirectoryPyramidReader {
    pub fn try_open(
        base_dir: impl Into<PathBuf>,
        plan: PyramidPlan,
        format: TileFormat,
    ) -> Result<Self, PyramidReadError> {
        let base_dir = base_dir.into();
        if !base_dir.is_dir() {
            return Err(PyramidReadError::NotAPyramid {
                path: base_dir,
                expected: "a directory of tiles".to_string(),
            });
        }
        Ok(Self {
            base_dir,
            plan,
            format,
        })
    }

    pub fn base_dir(&self) -> &Path {
        &self.base_dir
    }

    pub fn plan(&self) -> &PyramidPlan {
        &self.plan
    }
}

impl PyramidReader for DirectoryPyramidReader {
    fn describe(&self) -> Result<PyramidDescription, PyramidReadError> {
        let mut levels = self.plan.levels.iter().map(|level| level.level);
        let first = levels
            .next()
            .ok_or_else(|| PyramidReadError::NoDescription("the plan has no levels".to_string()))?;
        let (min_level, max_level) = levels.fold((first, first), |(lo, hi), level| {
            (lo.min(level), hi.max(level))
        });

        Ok(PyramidDescription {
            min_level,
            max_level,
            tile_size: Some(self.plan.tile_size),
            layout: Some(self.plan.layout),
            format: Some(self.format),
            source_width: Some(self.plan.image_width),
            source_height: Some(self.plan.image_height),
            overlap: Some(self.plan.overlap),
        })
    }

    fn tile(&self, coord: TileCoord) -> Result<Option<Vec<u8>>, PyramidReadError> {
        let Some(relative) = self.plan.tile_path(coord, self.format.extension()) else {
            return Ok(None);
        };
        match std::fs::read(self.base_dir.join(relative)) {
            Ok(bytes) => Ok(Some(bytes)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(PyramidReadError::Io(e)),
        }
    }

    fn tile_len(&self, coord: TileCoord) -> Result<Option<u64>, PyramidReadError> {
        let Some(relative) = self.plan.tile_path(coord, self.format.extension()) else {
            return Ok(None);
        };
        match std::fs::metadata(self.base_dir.join(relative)) {
            Ok(metadata) => Ok(Some(metadata.len())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(PyramidReadError::Io(e)),
        }
    }

    fn tile_format(&self) -> Option<TileFormat> {
        Some(self.format)
    }
}

#[derive(Debug)]
pub struct PmTilesPyramidReader<R: crate::pmtiles::RangeReader = crate::pmtiles::FileRangeReader> {
    reader: crate::pmtiles::Reader<R>,
}

impl PmTilesPyramidReader<crate::pmtiles::FileRangeReader> {
    pub fn try_open(path: impl AsRef<Path>) -> Result<Self, PyramidReadError> {
        Ok(Self {
            reader: crate::pmtiles::Reader::open(path)?,
        })
    }
}

#[cfg(feature = "object-store-sink")]
#[cfg_attr(docsrs, doc(cfg(feature = "object-store-sink")))]
impl PmTilesPyramidReader<crate::pmtiles::ObjectStoreRangeReader> {
    pub fn try_from_object_store(
        store: std::sync::Arc<dyn crate::sink_object_store::ObjectStore>,
        key: impl Into<String>,
    ) -> Result<Self, PyramidReadError> {
        Ok(Self {
            reader: crate::pmtiles::Reader::new(crate::pmtiles::ObjectStoreRangeReader::new(
                store, key,
            ))?,
        })
    }
}

impl<R: crate::pmtiles::RangeReader> PmTilesPyramidReader<R> {
    pub fn from_reader(reader: crate::pmtiles::Reader<R>) -> Self {
        Self { reader }
    }

    pub fn reader(&self) -> &crate::pmtiles::Reader<R> {
        &self.reader
    }

    fn structural_report(&self) -> Result<crate::pmtiles::validate::Report, PyramidReadError> {
        let report = crate::pmtiles::validate::validate(
            self.reader.source(),
            &crate::pmtiles::validate::ValidationLimits::default(),
        )?;
        if report.is_valid() {
            return Ok(report);
        }
        Err(PyramidReadError::StructuralDefects {
            findings: report.findings.clone(),
        })
    }

    fn generation(&self) -> Option<crate::manifest::GenerationSettings> {
        self.reader
            .metadata()
            .ok()?
            .vnd_libviprs
            .as_ref()?
            .generation
            .clone()
    }

    fn source(&self) -> Option<crate::manifest::SourceMetadata> {
        self.reader
            .metadata()
            .ok()?
            .vnd_libviprs
            .as_ref()?
            .source
            .clone()
    }

    fn version_gap(
        &self,
        parse_failure: crate::pmtiles::PmTilesError,
    ) -> Result<(), PyramidReadError> {
        let Ok(bytes) = self.reader.metadata_json() else {
            return Ok(());
        };
        let Ok(value) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
            return Ok(());
        };
        let Some(vnd) = value.get(crate::pmtiles::metadata::LIBVIPRS_METADATA_KEY) else {
            return Ok(());
        };
        let libviprs_version = vnd
            .get("libviprs_version")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("(unrecorded)")
            .to_string();
        Err(PyramidReadError::MetadataFromANewerLibviprs {
            libviprs_version,
            source: parse_failure,
        })
    }
}

impl<R: crate::pmtiles::RangeReader> PyramidReader for PmTilesPyramidReader<R> {
    fn structural_summary(&self) -> Result<StructuralSummary, PyramidReadError> {
        let report = self.structural_report()?;
        Ok(StructuralSummary::new()
            .with_addressed_tiles(report.addressed_tiles)
            .with_offsets_bounded(
                self.reader.archive_size().is_some() && self.reader.source().is_local_file(),
            ))
    }

    fn describe(&self) -> Result<PyramidDescription, PyramidReadError> {
        let header = self.reader.header();
        if let Err(parse_failure) = self.reader.metadata() {
            self.version_gap(parse_failure)?;
        }
        let generation = self.generation();
        let source = self.source();
        Ok(PyramidDescription {
            min_level: u32::from(header.min_zoom),
            max_level: u32::from(header.max_zoom),
            tile_size: generation.as_ref().map(|g| g.tile_size),
            layout: generation.as_ref().map(|g| g.layout),
            format: self.tile_format(),
            source_width: source.as_ref().map(|s| s.width),
            source_height: source.as_ref().map(|s| s.height),
            overlap: generation.as_ref().map(|g| g.overlap),
        })
    }

    fn tile(&self, coord: TileCoord) -> Result<Option<Vec<u8>>, PyramidReadError> {
        let Ok((z, x, y)) = crate::sink_pmtiles::tile_coord_to_zxy(coord) else {
            return Ok(None);
        };
        Ok(self.reader.get_tile(z, x, y)?)
    }

    fn tile_len(&self, coord: TileCoord) -> Result<Option<u64>, PyramidReadError> {
        let Ok((z, x, y)) = crate::sink_pmtiles::tile_coord_to_zxy(coord) else {
            return Ok(None);
        };
        Ok(self
            .reader
            .tile_span(z, x, y)?
            .map(|(_offset, length)| u64::from(length)))
    }

    fn tile_format(&self) -> Option<TileFormat> {
        if let Some(generation) = self.generation() {
            return Some(generation.format);
        }
        match self.reader.tile_format() {
            crate::pmtiles::TileType::Png => Some(TileFormat::Png),
            crate::pmtiles::TileType::Webp => Some(TileFormat::Webp),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planner::PyramidPlanner;

    fn plan() -> PyramidPlan {
        PyramidPlanner::new(512, 512, 256, 0, Layout::Xyz)
            .expect("a square plan is valid")
            .plan()
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn opening_a_path_that_is_not_a_directory_is_refused() {
        let dir = tempfile::tempdir().expect("tempdir");
        let file = dir.path().join("not-a-tree");
        std::fs::write(&file, b"x").expect("write");

        for candidate in [file, dir.path().join("absent")] {
            match DirectoryPyramidReader::try_open(&candidate, plan(), TileFormat::Png) {
                Err(PyramidReadError::NotAPyramid { .. }) => {}
                other => panic!("{} must be refused, got {other:?}", candidate.display()),
            }
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn a_missing_tile_and_an_impossible_coordinate_are_both_absent() {
        let dir = tempfile::tempdir().expect("tempdir");
        let reader = DirectoryPyramidReader::try_open(dir.path(), plan(), TileFormat::Png)
            .expect("an empty directory is still a directory");

        let real = TileCoord {
            level: 0,
            col: 0,
            row: 0,
        };
        assert!(
            reader.plan().tile_path(real, "png").is_some(),
            "the positive control: this coordinate is one the plan has, so the \
             `None` below is about the file being missing"
        );
        assert_eq!(reader.tile(real).expect("absence is not an error"), None);

        let impossible = TileCoord {
            level: 99,
            col: 0,
            row: 0,
        };
        assert_eq!(reader.tile(impossible).expect("out of range"), None);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn a_reader_that_cannot_count_its_tiles_refuses_rather_than_guessing() {
        let dir = tempfile::tempdir().expect("tempdir");
        let reader = DirectoryPyramidReader::try_open(dir.path(), plan(), TileFormat::Png)
            .expect("an empty directory is still a directory");

        assert!(reader.describe().is_ok(), "it can still describe itself");
        assert!(
            reader.structural_summary().is_ok(),
            "a tree has no index to damage"
        );

        match reader.addressed_tiles() {
            Err(PyramidReadError::NotCountable(_)) => {}
            other => panic!("a reader that cannot count must say so, got {other:?}"),
        }

        assert!(
            !matches!(
                reader.addressed_tiles(),
                Err(PyramidReadError::NoDescription(_))
            ),
            "the count refusal must not borrow the variant that means \"I cannot describe myself\""
        );
    }
}
