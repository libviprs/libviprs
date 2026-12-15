use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use serde_json::{Value as Json, json};
use thiserror::Error;

use crate::cad::{CadDecoder, CadDrawing, CadError, CadView, DecodeReport, ViewKind};
use crate::pmtiles::validate::{ValidationLimits, validate};
use crate::pmtiles::{FileRangeReader, PmTilesError};
use crate::vector::archive::{LayerSchema, VectorArchive, VectorError};
use crate::vector::tiler::{
    TILER_METADATA_KEY, TilerConfig, TilerError, TilerReport, build_archive_from_view, report_view,
};

#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ViewSelector {
    #[default]
    Model,
    Index(u32),
    Name(String),
}

impl ViewSelector {
    #[must_use]
    pub fn parse(text: &str) -> Self {
        let text = text.trim();
        if text.is_empty() || text.eq_ignore_ascii_case("model") {
            return Self::Model;
        }
        match text.parse::<u32>() {
            Ok(n) => Self::Index(n),
            Err(_) => Self::Name(text.to_owned()),
        }
    }
}

impl FromStr for ViewSelector {
    type Err = std::convert::Infallible;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(Self::parse(s))
    }
}

impl fmt::Display for ViewSelector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Model => f.write_str("model"),
            Self::Index(n) => write!(f, "{n}"),
            Self::Name(n) => f.write_str(n),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Default)]
#[non_exhaustive]
pub struct ConvertOptions {
    pub tiler: TilerConfig,
    pub name: Option<String>,
}

impl ConvertOptions {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn with_tiler(mut self, tiler: TilerConfig) -> Self {
        self.tiler = tiler;
        self
    }

    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }
}

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ConvertError {
    #[error("the drawing has no Model Space view")]
    NoModelSpace,
    #[error("no view is named {name:?} (the drawing has: {})", .available.join(", "))]
    NoSuchViewName {
        name: String,
        available: Vec<String>,
    },
    #[error(
        "this build has no DWG provider: rebuild with the `dwg-acadrust` feature, or pass a decoder of your own such as the experimental `libviprs-dwg-acadsharp` one (an archive can still be inspected and validated without one)"
    )]
    ProviderNotBuilt,
    #[error(transparent)]
    Cad(#[from] CadError),
    #[error(transparent)]
    Tiler(#[from] TilerError),
    #[error(transparent)]
    Archive(#[from] VectorError),
    #[error(transparent)]
    PmTiles(#[from] PmTilesError),
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

impl ConvertError {
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        matches!(self, Self::Tiler(TilerError::Cancelled))
    }

    #[must_use]
    pub fn is_deadline(&self) -> bool {
        matches!(self, Self::Tiler(TilerError::DeadlineExceeded { .. }))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ProviderKind {
    Acadrust,
}

#[cfg_attr(not(feature = "dwg-acadrust"), allow(unused_variables))]
pub fn decoder_for(
    kind: ProviderKind,
    hardened: bool,
) -> Result<Box<dyn CadDecoder>, ConvertError> {
    match kind {
        #[cfg(feature = "dwg-acadrust")]
        ProviderKind::Acadrust => {
            use crate::cad::acadrust::AcadrustDecoder;
            Ok(Box::new(if hardened {
                AcadrustDecoder::hardened()
            } else {
                AcadrustDecoder::new()
            }))
        }
        #[allow(unreachable_patterns)]
        _ => Err(ConvertError::ProviderNotBuilt),
    }
}

pub fn default_decoder(hardened: bool) -> Result<Box<dyn CadDecoder>, ConvertError> {
    decoder_for(ProviderKind::Acadrust, hardened)
}

pub fn list_views(drawing: &dyn CadDrawing) -> Result<Vec<CadView>, ConvertError> {
    Ok(drawing.views()?)
}

pub fn select_view(
    drawing: &dyn CadDrawing,
    selector: &ViewSelector,
) -> Result<CadView, ConvertError> {
    let views = drawing.views()?;
    match selector {
        ViewSelector::Model => views
            .into_iter()
            .find(|v| v.kind() == ViewKind::Model)
            .ok_or(ConvertError::NoModelSpace),
        ViewSelector::Index(index) => {
            let count = views.len() as u32;
            views
                .into_iter()
                .find(|v| v.index() == *index)
                .ok_or(ConvertError::Cad(CadError::NoSuchView {
                    index: *index,
                    views: count,
                }))
        }
        ViewSelector::Name(name) => {
            let available: Vec<String> = views.iter().map(|v| v.name().to_owned()).collect();
            views
                .into_iter()
                .find(|v| v.name() == name)
                .ok_or(ConvertError::NoSuchViewName {
                    name: name.clone(),
                    available,
                })
        }
    }
}

pub const JSON_VERSION: u32 = 1;

#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Conversion {
    pub view: CadView,
    pub tiler: TilerReport,
    pub decode: DecodeReport,
    pub destination: Option<PathBuf>,
    pub bytes: Option<u64>,
}

impl Conversion {
    #[must_use]
    pub fn to_json(&self) -> Json {
        let t = &self.tiler;
        let counts: serde_json::Map<String, Json> = self
            .decode
            .counts()
            .iter()
            .map(|(kind, n)| (kind.name().to_owned(), json!(n)))
            .collect();
        let diagnostics: Vec<Json> = self
            .decode
            .diagnostics()
            .iter()
            .map(|d| {
                json!({
                    "code": d.code().get(),
                    "name": d.code().name(),
                    "severity": d.severity().to_string(),
                    "message": d.message(),
                })
            })
            .chain(t.diagnostics.iter().map(|d| {
                json!({
                    "code": d.code().get(),
                    "name": d.code().name(),
                    "severity": d.severity().to_string(),
                    "message": d.message(),
                })
            }))
            .collect();
        json!({
            "v": JSON_VERSION,
            "view": view_json(&self.view),
            "destination": self.destination.as_ref().map(|p| p.display().to_string()),
            "bytes": self.bytes,
            "decode": {
                "complete": self.decode.is_complete(),
                "has_errors": self.decode.has_errors(),
                "primitives": counts,
                "diagnostics_dropped": self.decode.dropped_diagnostics(),
            },
            "tiles": {
                "written": t.tiles,
                "per_zoom": t.tiles_per_zoom,
                "points": t.points,
                "text": t.text,
                "largest_tile_bytes": t.largest_tile_bytes,
                "oversized": t.oversized_count,
                "world_side": t.world_side,
            },
            "fidelity": {
                "primitives": t.primitives,
                "drawable": t.drawable,
                "undrawable": t.undrawable,
                "culled_subpixel": t.culled_subpixel,
                "culled_text": t.culled_text,
                "culled_empty_text": t.culled_empty_text,
                "curves_capped": t.curves_capped,
                "dropped_for_point_budget": t.dropped_for_point_budget,
                "dropped_for_text_budget": t.dropped_for_text_budget,
                "text_truncated": t.text_truncated,
                "fonts_substituted": t.fonts_substituted,
                "glyphs_unavailable": t.glyphs_unavailable.iter()
                    .map(|(c, n)| (c.to_string(), *n))
                    .collect::<std::collections::BTreeMap<_, _>>(),
                "text_codes_ignored": t.text_codes_ignored.iter()
                    .map(|(c, n)| (c.to_string(), *n))
                    .collect::<std::collections::BTreeMap<_, _>>(),
            },
            "diagnostics": diagnostics,
            "diagnostics_dropped": t.dropped_diagnostics,
        })
    }
}

fn set_extents(view: &CadView) -> Option<[f64; 4]> {
    view.extents()
        .filter(|e| e.max_x() > e.min_x() || e.max_y() > e.min_y())
        .map(|e| [e.min_x(), e.min_y(), e.max_x(), e.max_y()])
}

#[must_use]
pub fn view_json(view: &CadView) -> Json {
    json!({
        "index": view.index(),
        "name": view.name(),
        "kind": match view.kind() {
            ViewKind::Model => "model",
            ViewKind::Layout => "layout",
            _ => "unknown",
        },
        "enabled": view.kind() == ViewKind::Model,
        "entities": view.entity_count(),
        "extents": set_extents(view),
    })
}

pub fn convert(
    drawing: &dyn CadDrawing,
    selector: &ViewSelector,
    dest: impl AsRef<Path>,
    options: &ConvertOptions,
) -> Result<Conversion, ConvertError> {
    let view = select_view(drawing, selector)?;
    let dest = dest.as_ref();
    let name = options.name.as_deref().unwrap_or_else(|| view.name());
    let (tiler, decode) =
        build_archive_from_view(drawing, view.index(), &options.tiler, dest, name)?;
    let bytes = std::fs::metadata(dest)?.len();
    Ok(Conversion {
        view,
        tiler,
        decode,
        destination: Some(dest.to_path_buf()),
        bytes: Some(bytes),
    })
}

pub fn report(
    drawing: &dyn CadDrawing,
    selector: &ViewSelector,
    options: &ConvertOptions,
) -> Result<Conversion, ConvertError> {
    let view = select_view(drawing, selector)?;
    let (tiler, decode) = report_view(drawing, view.index(), &options.tiler)?;
    Ok(Conversion {
        view,
        tiler,
        decode,
        destination: None,
        bytes: None,
    })
}

#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ArchiveInfo {
    pub name: Option<String>,
    pub tile_type: String,
    pub tile_compression: String,
    pub min_zoom: u8,
    pub max_zoom: u8,
    pub bounds: [f64; 4],
    pub tile_entries: u64,
    pub addressed_tiles: u64,
    pub tile_contents: u64,
    pub file_bytes: Option<u64>,
    pub layers: Vec<LayerSchema>,
    pub tiler: Option<Json>,
}

impl ArchiveInfo {
    #[must_use]
    pub fn to_json(&self) -> Json {
        json!({
            "v": JSON_VERSION,
            "name": self.name,
            "tile_type": self.tile_type,
            "tile_compression": self.tile_compression,
            "min_zoom": self.min_zoom,
            "max_zoom": self.max_zoom,
            "bounds": self.bounds,
            "tile_entries": self.tile_entries,
            "addressed_tiles": self.addressed_tiles,
            "tile_contents": self.tile_contents,
            "file_bytes": self.file_bytes,
            "layers": self.layers.iter().map(|l| json!({
                "id": l.id,
                "fields": l.fields.iter()
                    .map(|(k, v)| (k.clone(), v.name()))
                    .collect::<std::collections::BTreeMap<_, _>>(),
            })).collect::<Vec<_>>(),
            "tiler": self.tiler,
        })
    }
}

pub fn inspect(path: impl AsRef<Path>) -> Result<ArchiveInfo, ConvertError> {
    let archive = VectorArchive::try_open(path)?;
    let reader = archive.pmtiles();
    let header = reader.header();
    let (west, south, east, north) = reader.bounds();
    let metadata = reader.metadata()?;
    Ok(ArchiveInfo {
        name: metadata.name.clone(),
        tile_type: header.tile_type.to_string(),
        tile_compression: header.tile_compression.to_string(),
        min_zoom: header.min_zoom,
        max_zoom: header.max_zoom,
        bounds: [west, south, east, north],
        tile_entries: header.tile_entries_count,
        addressed_tiles: header.addressed_tiles_count,
        tile_contents: header.tile_contents_count,
        file_bytes: reader.archive_size(),
        layers: archive.layers().to_vec(),
        tiler: metadata.extra.get(TILER_METADATA_KEY).cloned(),
    })
}

#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct CheckReport {
    pub findings: Vec<String>,
    pub tile_entries: u64,
    pub addressed_tiles: u64,
}

impl CheckReport {
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.findings.is_empty()
    }

    #[must_use]
    pub fn to_json(&self) -> Json {
        json!({
            "v": JSON_VERSION,
            "valid": self.is_valid(),
            "findings": self.findings,
            "tile_entries": self.tile_entries,
            "addressed_tiles": self.addressed_tiles,
        })
    }
}

pub fn check(path: impl AsRef<Path>) -> Result<CheckReport, ConvertError> {
    let path = path.as_ref();
    let reader = FileRangeReader::open(path)?;
    let structural = validate(&reader, &ValidationLimits::default())?;
    let mut findings: Vec<String> = structural
        .findings
        .iter()
        .map(ToString::to_string)
        .collect();
    if structural.header.is_some()
        && findings.is_empty()
        && let Err(e) = VectorArchive::try_open(path)
    {
        findings.push(e.to_string());
    }
    Ok(CheckReport {
        findings,
        tile_entries: structural.tile_entries,
        addressed_tiles: structural.addressed_tiles,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vector::archive::{FieldType, LayerSchema};

    #[test]
    fn layer_field_types_are_spelled_as_tilejson_names() {
        let info = ArchiveInfo {
            name: None,
            tile_type: "mvt".into(),
            tile_compression: "gzip".into(),
            min_zoom: 0,
            max_zoom: 1,
            bounds: [0.0; 4],
            tile_entries: 0,
            addressed_tiles: 0,
            tile_contents: 0,
            file_bytes: None,
            layers: vec![
                LayerSchema::new("l")
                    .with_field("s", FieldType::String)
                    .with_field("n", FieldType::Number)
                    .with_field("b", FieldType::Boolean),
            ],
            tiler: None,
        };
        assert_eq!(
            info.to_json()["layers"][0]["fields"],
            json!({"b": "Boolean", "n": "Number", "s": "String"})
        );
    }

    #[test]
    fn the_version_is_one() {
        assert_eq!(JSON_VERSION, 1);
    }
}
