use std::collections::BTreeMap;
use std::io::{Seek, Write};
use std::path::Path;

use serde_json::{Map, Value as Json, json};
use thiserror::Error;

use crate::pmtiles::metadata::vector_layers_problem;
use crate::pmtiles::range::{FileRangeReader, RangeReader};
use crate::pmtiles::reader::Reader;
use crate::pmtiles::writer::{Finish, Writer, WriterOptions, content_hash};
use crate::pmtiles::{Compression, Metadata, PmTilesError, TileType};
use crate::vector::mvt::{self, DecodeLimits, MvtError, Tile};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldType {
    String,
    Number,
    Boolean,
}

impl FieldType {
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::String => "String",
            Self::Number => "Number",
            Self::Boolean => "Boolean",
        }
    }

    fn of(value: &mvt::Value) -> Self {
        match value {
            mvt::Value::String(_) => Self::String,
            mvt::Value::Bool(_) => Self::Boolean,
            _ => Self::Number,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerSchema {
    pub id: String,
    pub description: Option<String>,
    pub fields: BTreeMap<String, FieldType>,
    pub min_zoom: Option<u8>,
    pub max_zoom: Option<u8>,
}

impl LayerSchema {
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            description: None,
            fields: BTreeMap::new(),
            min_zoom: None,
            max_zoom: None,
        }
    }

    #[must_use]
    pub fn with_field(mut self, name: impl Into<String>, ty: FieldType) -> Self {
        self.fields.insert(name.into(), ty);
        self
    }

    fn to_json(&self) -> Json {
        let fields: Map<String, Json> = self
            .fields
            .iter()
            .map(|(k, v)| (k.clone(), json!(v.name())))
            .collect();
        let mut out = Map::new();
        out.insert("id".into(), json!(self.id));
        if let Some(d) = &self.description {
            out.insert("description".into(), json!(d));
        }
        out.insert("fields".into(), Json::Object(fields));
        if let Some(z) = self.min_zoom {
            out.insert("minzoom".into(), json!(z));
        }
        if let Some(z) = self.max_zoom {
            out.insert("maxzoom".into(), json!(z));
        }
        Json::Object(out)
    }

    fn from_json(value: &Json) -> Option<Self> {
        let obj = value.as_object()?;
        let fields = obj
            .get("fields")?
            .as_object()?
            .iter()
            .map(|(k, v)| {
                let ty = match v.as_str()? {
                    "Number" => FieldType::Number,
                    "Boolean" => FieldType::Boolean,
                    _ => FieldType::String,
                };
                Some((k.clone(), ty))
            })
            .collect::<Option<BTreeMap<_, _>>>()?;
        let zoom = |key| {
            obj.get(key)
                .and_then(Json::as_u64)
                .and_then(|z| u8::try_from(z).ok())
        };
        Some(Self {
            id: obj.get("id")?.as_str()?.to_owned(),
            description: obj
                .get("description")
                .and_then(Json::as_str)
                .map(str::to_owned),
            fields,
            min_zoom: zoom("minzoom"),
            max_zoom: zoom("maxzoom"),
        })
    }
}

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum VectorError {
    #[error(transparent)]
    PmTiles(#[from] PmTilesError),
    #[error(transparent)]
    Mvt(#[from] MvtError),
    #[error("the declared layers are not a valid vector_layers: {0}")]
    Schema(String),
    #[error("layer {layer:?} is not declared in vector_layers")]
    UndeclaredLayer { layer: String },
    #[error("layer {layer:?} property {field:?} is not declared as {found:?}")]
    UndeclaredField {
        layer: String,
        field: String,
        found: FieldType,
    },
    #[error("not a readable vector archive: {0}")]
    NotVector(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct VectorArchiveOptions {
    layers: Vec<LayerSchema>,
    name: Option<String>,
    description: Option<String>,
    attribution: Option<String>,
    bounds_degrees: Option<[f64; 4]>,
    center_degrees: Option<(f64, f64)>,
    center_zoom: Option<u8>,
    extra: Map<String, Json>,
}

impl VectorArchiveOptions {
    #[must_use]
    pub fn new(layers: Vec<LayerSchema>) -> Self {
        Self {
            layers,
            name: None,
            description: None,
            attribution: None,
            bounds_degrees: None,
            center_degrees: None,
            center_zoom: None,
            extra: Map::new(),
        }
    }

    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    #[must_use]
    pub fn with_description(mut self, d: impl Into<String>) -> Self {
        self.description = Some(d.into());
        self
    }

    #[must_use]
    pub fn with_attribution(mut self, a: impl Into<String>) -> Self {
        self.attribution = Some(a.into());
        self
    }

    #[must_use]
    pub fn with_bounds_degrees(mut self, bounds: [f64; 4]) -> Self {
        self.bounds_degrees = Some(bounds);
        self
    }

    #[must_use]
    pub fn with_center_degrees(mut self, lon: f64, lat: f64) -> Self {
        self.center_degrees = Some((lon, lat));
        self
    }

    #[must_use]
    pub fn with_center_zoom(mut self, zoom: u8) -> Self {
        self.center_zoom = Some(zoom);
        self
    }

    #[must_use]
    pub fn with_metadata_entry(mut self, key: impl Into<String>, value: Json) -> Self {
        let key = key.into();
        if key != "vector_layers" {
            self.extra.insert(key, value);
        }
        self
    }

    fn schema_json(&self) -> Result<Vec<Json>, VectorError> {
        let layers: Vec<Json> = self.layers.iter().map(LayerSchema::to_json).collect();
        let mut extra = Map::new();
        extra.insert("vector_layers".into(), Json::Array(layers.clone()));
        match vector_layers_problem(&extra) {
            None => Ok(layers),
            Some(p) => Err(VectorError::Schema(p)),
        }
    }

    fn writer_options(&self) -> Result<WriterOptions, VectorError> {
        let layers = self.schema_json()?;
        let mut metadata = Metadata::default();
        metadata.name.clone_from(&self.name);
        metadata.description.clone_from(&self.description);
        metadata.attribution.clone_from(&self.attribution);
        metadata.extra.clone_from(&self.extra);
        metadata
            .extra
            .insert("vector_layers".into(), Json::Array(layers));
        let mut options = WriterOptions::default()
            .with_tile_type(TileType::Mvt)
            .with_tile_compression(Compression::Gzip)
            .with_internal_compression(Compression::Gzip)
            .with_metadata(metadata);
        if let Some(b) = self.bounds_degrees {
            options = options.with_bounds_degrees(b);
        }
        if let Some((lon, lat)) = self.center_degrees {
            options = options.with_center_degrees(lon, lat);
        }
        if let Some(z) = self.center_zoom {
            options = options.with_center_zoom(Some(z));
        }
        Ok(options)
    }
}

pub(crate) fn gzip(bytes: &[u8]) -> Result<Vec<u8>, PmTilesError> {
    let mut enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    enc.write_all(bytes)?;
    Ok(enc.finish()?)
}

pub struct VectorArchiveWriter<W: Write + Seek> {
    inner: Writer<W>,
    schema: BTreeMap<String, LayerSchema>,
}

impl VectorArchiveWriter<std::fs::File> {
    pub fn create(
        path: impl AsRef<Path>,
        options: &VectorArchiveOptions,
    ) -> Result<Self, VectorError> {
        let schema = schema_map(options)?;
        let inner = Writer::create(path, options.writer_options()?)?;
        Ok(Self { inner, schema })
    }
}

fn schema_map(
    options: &VectorArchiveOptions,
) -> Result<BTreeMap<String, LayerSchema>, VectorError> {
    options.schema_json()?;
    Ok(options
        .layers
        .iter()
        .map(|l| (l.id.clone(), l.clone()))
        .collect())
}

impl<W: Write + Seek> VectorArchiveWriter<W> {
    pub fn try_new(
        out: W,
        scratch_dir: impl AsRef<Path>,
        options: &VectorArchiveOptions,
    ) -> Result<Self, VectorError> {
        let schema = schema_map(options)?;
        let inner = Writer::new(out, scratch_dir, options.writer_options()?)?;
        Ok(Self { inner, schema })
    }

    fn check_against_schema(&self, tile: &Tile) -> Result<(), VectorError> {
        for layer in &tile.layers {
            let Some(declared) = self.schema.get(&layer.name) else {
                return Err(VectorError::UndeclaredLayer {
                    layer: layer.name.clone(),
                });
            };
            for feature in &layer.features {
                for (key, value) in &feature.properties {
                    let ty = FieldType::of(value);
                    if declared.fields.get(key) != Some(&ty) {
                        return Err(VectorError::UndeclaredField {
                            layer: layer.name.clone(),
                            field: key.clone(),
                            found: ty,
                        });
                    }
                }
            }
        }
        Ok(())
    }

    pub fn add_tile(&mut self, z: u8, x: u32, y: u32, tile: &Tile) -> Result<bool, VectorError> {
        Ok(self.add_tile_sized(z, x, y, tile)?.is_some())
    }

    pub fn add_tile_sized(
        &mut self,
        z: u8,
        x: u32,
        y: u32,
        tile: &Tile,
    ) -> Result<Option<usize>, VectorError> {
        if tile.is_empty() {
            return Ok(None);
        }
        self.check_against_schema(tile)?;
        let stored = gzip(&tile.encode()?)?;
        let hash = content_hash(&stored);
        self.inner.add_tile_with_hash(z, x, y, &stored, hash)?;
        Ok(Some(stored.len()))
    }

    pub fn add_encoded_tile(
        &mut self,
        z: u8,
        x: u32,
        y: u32,
        mvt_bytes: &[u8],
    ) -> Result<bool, VectorError> {
        let tile = Tile::decode(mvt_bytes)?;
        if tile.is_empty() {
            return Ok(false);
        }
        self.check_against_schema(&tile)?;
        let stored = gzip(mvt_bytes)?;
        let hash = content_hash(&stored);
        self.inner.add_tile_with_hash(z, x, y, &stored, hash)?;
        Ok(true)
    }

    #[must_use]
    pub fn tile_count(&self) -> u64 {
        self.inner.tile_count()
    }

    pub fn finish(self) -> Result<Finish, VectorError> {
        Ok(self.inner.finish()?)
    }
}

pub struct VectorArchive<R: RangeReader> {
    reader: Reader<R>,
    layers: Vec<LayerSchema>,
    limits: DecodeLimits,
}

impl VectorArchive<FileRangeReader> {
    pub fn try_open(path: impl AsRef<Path>) -> Result<Self, VectorError> {
        Self::try_new(FileRangeReader::open(path)?)
    }
}

impl<R: RangeReader> VectorArchive<R> {
    pub fn try_new(source: R) -> Result<Self, VectorError> {
        let reader = Reader::new(source)?;
        let header = reader.header();
        if header.tile_type != TileType::Mvt {
            return Err(VectorError::NotVector(format!(
                "the tile type is {:?}, not MVT",
                header.tile_type
            )));
        }
        if !matches!(
            header.tile_compression,
            Compression::Gzip | Compression::None
        ) {
            return Err(VectorError::NotVector(format!(
                "tiles are compressed with {}, and only gzip is read",
                header.tile_compression
            )));
        }
        let metadata = reader.metadata()?;
        if let Some(problem) = vector_layers_problem(&metadata.extra) {
            return Err(VectorError::NotVector(problem));
        }
        let layers = metadata
            .extra
            .get("vector_layers")
            .and_then(Json::as_array)
            .map(|a| {
                a.iter()
                    .map(LayerSchema::from_json)
                    .collect::<Option<Vec<_>>>()
            })
            .and_then(|l| l)
            .ok_or_else(|| VectorError::NotVector("vector_layers is not readable".into()))?;
        Ok(Self {
            reader,
            layers,
            limits: DecodeLimits::default(),
        })
    }

    #[must_use]
    pub fn with_limits(mut self, limits: DecodeLimits) -> Self {
        self.limits = limits;
        self
    }

    #[must_use]
    pub fn layers(&self) -> &[LayerSchema] {
        &self.layers
    }

    #[must_use]
    pub fn pmtiles(&self) -> &Reader<R> {
        &self.reader
    }

    pub fn stored_tile(&self, z: u8, x: u32, y: u32) -> Result<Option<Vec<u8>>, VectorError> {
        Ok(self.reader.get_tile(z, x, y)?)
    }

    pub fn tile_bytes(&self, z: u8, x: u32, y: u32) -> Result<Option<Vec<u8>>, VectorError> {
        let Some(stored) = self.stored_tile(z, x, y)? else {
            return Ok(None);
        };
        Ok(Some(
            self.reader
                .header()
                .tile_compression
                .decompress(&stored, self.limits.max_bytes)?,
        ))
    }

    pub fn tile(&self, z: u8, x: u32, y: u32) -> Result<Option<Tile>, VectorError> {
        let Some(bytes) = self.tile_bytes(z, x, y)? else {
            return Ok(None);
        };
        Ok(Some(Tile::decode_with(&bytes, &self.limits)?))
    }
}
