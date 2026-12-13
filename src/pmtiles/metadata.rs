use serde::{Deserialize, Serialize};

use crate::geo::{GeoTransform, PixelOrigin};
use crate::manifest::{GenerationSettings, SourceMetadata};
use crate::pmtiles::PmTilesError;

pub const LIBVIPRS_META_VERSION: u32 = 1;

pub const LIBVIPRS_METADATA_KEY: &str = "vnd.libviprs";

pub const COORDINATE_CONVENTION: &str = "zxy";

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Metadata {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attribution: Option<String>,
    #[serde(rename = "type", default, skip_serializing_if = "Option::is_none")]
    pub tileset_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encoding: Option<String>,
    #[serde(
        rename = "vnd.libviprs",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub vnd_libviprs: Option<LibviprsMetadata>,
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

#[must_use]
pub fn vector_layers_problem(extra: &serde_json::Map<String, serde_json::Value>) -> Option<String> {
    use serde_json::Value;
    let Some(layers) = extra.get("vector_layers") else {
        return Some("the metadata has no vector_layers".into());
    };
    let Some(layers) = layers.as_array() else {
        return Some("vector_layers is not an array".into());
    };
    if layers.is_empty() {
        return Some("vector_layers is empty".into());
    }
    let mut seen = std::collections::BTreeSet::new();
    for (i, layer) in layers.iter().enumerate() {
        let Some(layer) = layer.as_object() else {
            return Some(format!("vector_layers[{i}] is not an object"));
        };
        let Some(id) = layer
            .get("id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        else {
            return Some(format!("vector_layers[{i}] has no string id"));
        };
        if !seen.insert(id) {
            return Some(format!("vector_layers repeats the id {id:?}"));
        }
        match layer.get("fields") {
            Some(Value::Object(fields)) => {
                if let Some((k, _)) = fields.iter().find(|(_, v)| !v.is_string()) {
                    return Some(format!("vector_layers[{i}].fields.{k} is not a string"));
                }
            }
            _ => return Some(format!("vector_layers[{i}] has no fields object")),
        }
        let zoom =
            |key: &str| -> Result<Option<u64>, String> {
                match layer.get(key) {
                    None => Ok(None),
                    Some(v) => v.as_u64().filter(|z| *z <= 30).map(Some).ok_or_else(|| {
                        format!("vector_layers[{i}].{key} is not an integer in 0..=30")
                    }),
                }
            };
        match (zoom("minzoom"), zoom("maxzoom")) {
            (Err(e), _) | (_, Err(e)) => return Some(e),
            (Ok(Some(lo)), Ok(Some(hi))) if lo > hi => {
                return Some(format!(
                    "vector_layers[{i}] has minzoom {lo} above maxzoom {hi}"
                ));
            }
            _ => {}
        }
    }
    None
}

impl Metadata {
    pub fn from_json(bytes: &[u8]) -> Result<Self, PmTilesError> {
        Ok(serde_json::from_slice(bytes)?)
    }

    pub fn to_json(&self) -> Result<Vec<u8>, PmTilesError> {
        Ok(serde_json::to_vec(self)?)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct GeoTransformMetadata {
    pub coefficients: [f64; 6],
    pub pixel_origin: PixelOrigin,
}

impl GeoTransformMetadata {
    #[must_use]
    pub fn new(transform: GeoTransform, pixel_origin: PixelOrigin) -> Self {
        let GeoTransform { a, b, c, d, e, f } = transform;
        Self {
            coefficients: [a, b, c, d, e, f],
            pixel_origin,
        }
    }

    #[must_use]
    pub fn transform(&self) -> GeoTransform {
        let [a, b, c, d, e, f] = self.coefficients;
        GeoTransform::new(a, b, c, d, e, f)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LibviprsMetadata {
    pub libviprs_meta_version: u32,
    pub libviprs_version: String,
    pub coordinate_convention: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<SourceMetadata>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generation: Option<GenerationSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geo_transform: Option<GeoTransformMetadata>,
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

impl Default for LibviprsMetadata {
    fn default() -> Self {
        Self {
            libviprs_meta_version: LIBVIPRS_META_VERSION,
            libviprs_version: env!("CARGO_PKG_VERSION").to_string(),
            coordinate_convention: COORDINATE_CONVENTION.to_string(),
            source: None,
            generation: None,
            geo_transform: None,
            extra: serde_json::Map::new(),
        }
    }
}

impl LibviprsMetadata {
    pub fn new(source: SourceMetadata, generation: GenerationSettings) -> Self {
        Self {
            source: Some(source),
            generation: Some(generation),
            ..Self::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::BlankTileStrategy;
    use crate::manifest::{GenerationSettings, SourceMetadata};
    use crate::pixel::PixelFormat;
    use crate::planner::Layout;
    use crate::sink::TileFormat;

    const ORACLE_METADATA: &str = concat!(
        r#"{"description":"libviprs EPIC F oracle golden, distinct 8x8 PNG per tile","#,
        r#""format":"png","maxzoom":"2","minzoom":"0","#,
        r#""name":"libviprs-oracle-raster","type":"baselayer","version":"1"}"#,
    );

    fn saturated() -> Metadata {
        Metadata {
            name: Some("drawing".to_string()),
            description: Some("a floor plan".to_string()),
            attribution: Some("Acme Surveying".to_string()),
            tileset_type: Some("overlay".to_string()),
            version: Some("2.3.4".to_string()),
            encoding: Some("terrarium".to_string()),
            vnd_libviprs: Some(LibviprsMetadata::new(
                SourceMetadata {
                    width: 4001,
                    height: 2999,
                    pixel_format: PixelFormat::Rgb8,
                    bytes_hash: Some("abc123".to_string()),
                },
                GenerationSettings {
                    tile_size: 512,
                    overlap: 1,
                    layout: Layout::Xyz,
                    format: TileFormat::Jpeg { quality: 83 },
                    concurrency: 7,
                    background_rgb: [1, 2, 3],
                    blank_strategy: BlankTileStrategy::PlaceholderWithTolerance {
                        max_channel_delta: 4,
                    },
                    centre: true,
                    skip_blanks: true,
                },
            )),
            ..Metadata::default()
        }
    }

    #[test]
    fn the_wire_shape_is_pinned_field_by_field() {
        let json = String::from_utf8(saturated().to_json().unwrap()).unwrap();
        let want = concat!(
            r#"{"name":"drawing","description":"a floor plan","#,
            r#""attribution":"Acme Surveying","type":"overlay","version":"2.3.4","#,
            r#""encoding":"terrarium","vnd.libviprs":{"libviprs_meta_version":1,"#,
            r#""libviprs_version":""#,
            env!("CARGO_PKG_VERSION"),
            r#"","coordinate_convention":"zxy","#,
            r#""source":{"width":4001,"height":2999,"pixel_format":"rgb8","bytes_hash":"abc123"},"#,
            r#""generation":{"tile_size":512,"overlap":1,"layout":"xyz","#,
            r#""format":{"kind":"jpeg","quality":83},"concurrency":7,"#,
            r#""background_rgb":[1,2,3],"#,
            r#""blank_strategy":{"kind":"placeholder_with_tolerance","tolerance":4},"#,
            r#""centre":true,"skip_blanks":true}}}"#,
        );
        assert_eq!(json, want);

        assert_eq!(Metadata::from_json(json.as_bytes()).unwrap(), saturated());
    }

    #[test]
    fn a_foreign_archive_s_keys_survive_a_read_and_a_write() {
        let meta =
            Metadata::from_json(ORACLE_METADATA.as_bytes()).expect("a real archive's metadata");
        assert_eq!(meta.name.as_deref(), Some("libviprs-oracle-raster"));
        assert_eq!(meta.tileset_type.as_deref(), Some("baselayer"));
        assert_eq!(meta.version.as_deref(), Some("1"));
        assert!(
            meta.vnd_libviprs.is_none(),
            "go-pmtiles wrote no libviprs namespace"
        );

        assert_eq!(
            meta.extra.len(),
            3,
            "extra holds {:?}",
            meta.extra.keys().collect::<Vec<_>>()
        );
        assert_eq!(meta.extra["format"], serde_json::json!("png"));
        assert_eq!(meta.extra["minzoom"], serde_json::json!("0"));
        assert_eq!(meta.extra["maxzoom"], serde_json::json!("2"));

        let round_tripped = Metadata::from_json(&meta.to_json().unwrap()).unwrap();
        assert_eq!(round_tripped, meta);
    }

    #[test]
    fn the_minimum_conformant_metadata_is_an_empty_object() {
        let meta = Metadata::from_json(b"{}").unwrap();
        assert_eq!(meta, Metadata::default());
        assert_eq!(meta.to_json().unwrap(), b"{}".to_vec());
    }

    #[test]
    fn the_namespaced_key_keeps_its_dotted_spelling() {
        let json = String::from_utf8(saturated().to_json().unwrap()).unwrap();
        assert!(json.contains(r#""vnd.libviprs":"#), "got {json}");
        assert!(
            !json.contains("vnd_libviprs"),
            "the field name leaked: {json}"
        );
        assert_eq!(LIBVIPRS_METADATA_KEY, "vnd.libviprs");

        let parsed = Metadata::from_json(json.as_bytes()).unwrap();
        assert!(parsed.vnd_libviprs.is_some());
        assert!(!parsed.extra.contains_key("vnd.libviprs"));
    }

    #[test]
    fn the_namespace_stamps_the_version_and_the_convention_without_being_asked() {
        let vnd = LibviprsMetadata::default();
        assert_eq!(vnd.libviprs_meta_version, LIBVIPRS_META_VERSION);
        assert_eq!(vnd.coordinate_convention, "zxy");
        assert_eq!(vnd.libviprs_version, env!("CARGO_PKG_VERSION"));
        assert_ne!(vnd.libviprs_meta_version, 0);
        assert!(!vnd.coordinate_convention.is_empty());
        assert!(!vnd.libviprs_version.is_empty());
    }

    #[test]
    fn something_that_is_not_a_json_object_is_refused() {
        let bad_inputs: [&[u8]; 6] = [b"[]", b"3", b"\"text\"", b"null", b"not json at all", b""];
        for bad in bad_inputs {
            assert!(
                matches!(Metadata::from_json(bad), Err(PmTilesError::Metadata(_))),
                "{:?} must be refused",
                String::from_utf8_lossy(bad)
            );
        }
        assert!(Metadata::from_json(b"{}").is_ok());
    }
    fn saturated_webp() -> Metadata {
        let mut meta = saturated();
        let vnd = meta
            .vnd_libviprs
            .as_mut()
            .expect("the saturated fixture carries the namespace");
        let generation = vnd
            .generation
            .as_mut()
            .expect("the saturated fixture carries generation settings");
        generation.format = TileFormat::Webp;
        meta
    }

    #[test]
    fn the_webp_wire_shape_is_pinned_too() {
        let json = String::from_utf8(saturated_webp().to_json().unwrap()).unwrap();
        assert!(
            json.contains(r#""format":{"kind":"webp"}"#),
            "webp must be a bare tag with no quality beside it, got: {json}"
        );
        assert!(
            !json.contains(r#""kind":"webp","quality""#),
            "TileFormat::Webp carries no quality field; the encoder is \
             lossless and has no knob for one to reach"
        );

        assert_eq!(
            Metadata::from_json(json.as_bytes()).unwrap(),
            saturated_webp(),
            "and it parses back to what it came from"
        );

        let jpeg = String::from_utf8(saturated().to_json().unwrap()).unwrap();
        assert_eq!(
            jpeg.replace(r#""format":{"kind":"jpeg","quality":83}"#, "FORMAT"),
            json.replace(r#""format":{"kind":"webp"}"#, "FORMAT"),
        );
    }
}
