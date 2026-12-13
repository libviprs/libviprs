use std::sync::{Arc, Mutex};

use crate::planner::{PyramidPlan, TileCoord};
use crate::raster::Raster;
use crate::sink::{
    BLANK_TILE_MARKER, SinkError, Tile, TileFormat, TileSink, background_from, encode_jpeg,
    encode_png,
};

pub trait ObjectStore: Send + Sync {
    fn put(&self, key: &str, bytes: &[u8]) -> Result<(), SinkError>;

    fn list(&self, prefix: &str) -> Result<Vec<String>, SinkError> {
        let _ = prefix;
        Err(SinkError::Unsupported(
            "list_objects: this ObjectStore backend does not implement a LIST \
             operation (ObjectStore::list is defaulted to refuse). A \
             listing-capable backend overrides it; write-only backends inherit \
             this loud failure. Do not treat this as an empty object set."
                .into(),
        ))
    }

    fn get_range(&self, key: &str, offset: u64, len: usize) -> Result<Vec<u8>, SinkError> {
        let _ = (key, offset, len);
        Err(SinkError::Unsupported(
            "get_range: this ObjectStore backend does not implement a ranged \
             READ (ObjectStore::get_range is defaulted to refuse). A \
             read-capable backend overrides it; write-only backends inherit \
             this loud failure."
                .into(),
        ))
    }

    fn size(&self, key: &str) -> Result<Option<u64>, SinkError> {
        let _ = key;
        Err(SinkError::Unsupported(
            "size: this ObjectStore backend does not implement a HEAD \
             (ObjectStore::size is defaulted to refuse). A read-capable \
             backend overrides it; write-only backends inherit this loud \
             failure. Do not default this to Ok(None): None is a legal \
             RangeReader answer and it costs the reader its section bounds \
             checks."
                .into(),
        ))
    }
}

#[derive(Debug, Clone)]
pub struct DirectoryObjectStore {
    root: std::path::PathBuf,
}

const STAGING_SUFFIX: &str = ".libviprs-part";

static STAGING_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn is_plain_segment(segment: &str) -> bool {
    if segment.is_empty() || segment.contains(['/', '\\', '\0']) {
        return false;
    }
    let mut parts = std::path::Path::new(segment).components();
    matches!(
        (parts.next(), parts.next()),
        (Some(std::path::Component::Normal(name)), None) if name == segment
    )
}

impl DirectoryObjectStore {
    pub fn new(root: impl Into<std::path::PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn for_bucket(root: impl AsRef<std::path::Path>, bucket: &str) -> Result<Self, SinkError> {
        if !is_plain_segment(bucket) {
            return Err(SinkError::Other(format!(
                "{bucket:?} is not a bucket name: a bucket is one plain name, \
                 such as \"tiles\", and the directory store refuses anything \
                 that would not sit directly under its root"
            )));
        }
        Ok(Self::new(root.as_ref().join(bucket)))
    }

    pub fn root(&self) -> &std::path::Path {
        &self.root
    }

    fn path_of(&self, key: &str) -> Result<std::path::PathBuf, SinkError> {
        let plain = !key.is_empty()
            && key
                .split('/')
                .all(|seg| is_plain_segment(seg) && !seg.ends_with(STAGING_SUFFIX));
        if !plain {
            return Err(SinkError::Other(format!(
                "object key {key:?} is not a plain relative path; the directory \
                 store refuses it rather than resolve it outside its root"
            )));
        }
        let mut walked = self.root.clone();
        for seg in key.split('/') {
            walked.push(seg);
            match std::fs::symlink_metadata(&walked) {
                Ok(meta) if meta.file_type().is_symlink() => {
                    return Err(SinkError::Other(format!(
                        "object key {key:?} crosses the symlink {}; the directory \
                         store does not follow links under its root",
                        walked.display()
                    )));
                }
                Ok(_) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => break,
                Err(e) => return Err(SinkError::Io(e)),
            }
        }
        Ok(self.root.join(key))
    }

    fn existing_object(&self, key: &str) -> Result<(std::path::PathBuf, u64), SinkError> {
        let path = self.path_of(key)?;
        let meta = std::fs::symlink_metadata(&path)?;
        if !meta.is_file() {
            return Err(SinkError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("{key:?} is a directory under the store, not an object"),
            )));
        }
        Ok((path, meta.len()))
    }

    fn put_with(
        &self,
        key: &str,
        write: impl FnOnce(&mut std::fs::File) -> std::io::Result<()>,
    ) -> Result<(), SinkError> {
        let path = self.path_of(key)?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let path = self.path_of(key)?;
        let seq = STAGING_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut staging = path.clone().into_os_string();
        staging.push(format!(".{}.{seq}{STAGING_SUFFIX}", std::process::id()));
        let staging = std::path::PathBuf::from(staging);

        let staged = (|| {
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&staging)?;
            write(&mut file)?;
            file.sync_all()
        })();
        if let Err(e) = staged {
            let _ = std::fs::remove_file(&staging);
            return Err(SinkError::Io(e));
        }
        if let Err(e) = std::fs::rename(&staging, &path) {
            let _ = std::fs::remove_file(&staging);
            return Err(SinkError::Io(e));
        }
        Ok(())
    }

    fn walk(&self, dir: &std::path::Path, out: &mut Vec<String>) -> Result<(), SinkError> {
        let entries = match std::fs::read_dir(dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(SinkError::Io(e)),
        };
        for entry in entries {
            let entry = entry?;
            let kind = entry.file_type()?;
            let path = entry.path();
            if kind.is_dir() {
                self.walk(&path, out)?;
            } else if kind.is_file() {
                let Ok(rel) = path.strip_prefix(&self.root) else {
                    continue;
                };
                let mut segments = Vec::new();
                for part in rel.components() {
                    match part.as_os_str().to_str() {
                        Some(seg) => segments.push(seg),
                        None => break,
                    }
                }
                if segments.len() != rel.components().count()
                    || segments.last().is_some_and(|s| s.ends_with(STAGING_SUFFIX))
                {
                    continue;
                }
                out.push(segments.join("/"));
            }
        }
        Ok(())
    }
}

impl ObjectStore for DirectoryObjectStore {
    fn put(&self, key: &str, bytes: &[u8]) -> Result<(), SinkError> {
        use std::io::Write;
        self.put_with(key, |file| file.write_all(bytes))
    }

    fn list(&self, prefix: &str) -> Result<Vec<String>, SinkError> {
        let mut keys = Vec::new();
        self.walk(&self.root, &mut keys)?;
        keys.retain(|k| k.starts_with(prefix));
        keys.sort();
        Ok(keys)
    }

    fn get_range(&self, key: &str, offset: u64, len: usize) -> Result<Vec<u8>, SinkError> {
        use std::io::{Read, Seek, SeekFrom};
        let (path, size) = self.existing_object(key)?;
        let in_bounds = u64::try_from(len)
            .ok()
            .and_then(|len| offset.checked_add(len))
            .is_some_and(|end| end <= size);
        if !in_bounds {
            return Err(SinkError::Other(format!(
                "range {offset}+{len} of {key:?} runs past the end of the \
                 {size}-byte object"
            )));
        }
        let mut file = std::fs::File::open(&path)?;
        file.seek(SeekFrom::Start(offset))?;
        let mut buf = Vec::new();
        buf.try_reserve_exact(len).map_err(|_| {
            SinkError::Other(format!("cannot allocate a {len}-byte range of {key:?}"))
        })?;
        file.take(len as u64).read_to_end(&mut buf)?;
        if buf.len() != len {
            return Err(SinkError::Other(format!(
                "range {offset}+{len} of {key:?} came back {} bytes short",
                len - buf.len()
            )));
        }
        Ok(buf)
    }

    fn size(&self, key: &str) -> Result<Option<u64>, SinkError> {
        let (_, size) = self.existing_object(key)?;
        Ok(Some(size))
    }
}

#[derive(Clone)]
#[non_exhaustive]
pub struct ObjectStoreConfig {
    pub endpoint: String,
    pub bucket: String,
    pub access_key: Option<String>,
    pub secret_key: Option<String>,
    pub key_prefix: String,
    pub image_name: String,
    pub multipart_threshold: usize,
    store: Option<Arc<dyn ObjectStore>>,
}

impl std::fmt::Debug for ObjectStoreConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ObjectStoreConfig")
            .field("endpoint", &self.endpoint)
            .field("bucket", &self.bucket)
            .field(
                "access_key",
                &self.access_key.as_ref().map(|_| "<redacted>"),
            )
            .field(
                "secret_key",
                &self.secret_key.as_ref().map(|_| "<redacted>"),
            )
            .field("key_prefix", &self.key_prefix)
            .field("image_name", &self.image_name)
            .field("multipart_threshold", &self.multipart_threshold)
            .field("store", &self.store.as_ref().map(|_| "<dyn ObjectStore>"))
            .finish()
    }
}

impl ObjectStoreConfig {
    pub fn s3(endpoint: impl Into<String>, bucket: impl Into<String>) -> Self {
        Self {
            endpoint: endpoint.into(),
            bucket: bucket.into(),
            access_key: None,
            secret_key: None,
            key_prefix: String::new(),
            image_name: "image".to_string(),
            multipart_threshold: 8 * 1024 * 1024,
            store: None,
        }
    }

    pub fn with_access_key(
        mut self,
        access_key: impl Into<String>,
        secret_key: impl Into<String>,
    ) -> Self {
        self.access_key = Some(access_key.into());
        self.secret_key = Some(secret_key.into());
        self
    }

    pub fn with_key_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.key_prefix = prefix.into();
        self
    }

    pub fn with_image_name(mut self, image_name: impl Into<String>) -> Self {
        self.image_name = image_name.into();
        self
    }

    pub fn with_multipart_threshold(mut self, threshold: usize) -> Self {
        self.multipart_threshold = threshold;
        self
    }

    pub fn with_object_store(mut self, store: Arc<dyn ObjectStore>) -> Self {
        self.store = Some(store);
        self
    }
}

pub fn deep_zoom_key(
    prefix: &str,
    image_name: &str,
    level: u32,
    x: u32,
    y: u32,
    ext: &str,
) -> String {
    let trimmed = prefix.trim_matches('/');
    if trimmed.is_empty() {
        format!("{image_name}_files/{level}/{x}_{y}.{ext}")
    } else {
        format!("{trimmed}/{image_name}_files/{level}/{x}_{y}.{ext}")
    }
}

fn xyz_key(prefix: &str, image_name: &str, z: u32, x: u32, y: u32, ext: &str) -> String {
    let trimmed = prefix.trim_matches('/');
    if trimmed.is_empty() {
        format!("{image_name}/{z}/{x}/{y}.{ext}")
    } else {
        format!("{trimmed}/{image_name}/{z}/{x}/{y}.{ext}")
    }
}

fn google_key(prefix: &str, image_name: &str, z: u32, x: u32, y: u32, ext: &str) -> String {
    let trimmed = prefix.trim_matches('/');
    if trimmed.is_empty() {
        format!("{image_name}/{z}/{y}/{x}.{ext}")
    } else {
        format!("{trimmed}/{image_name}/{z}/{y}/{x}.{ext}")
    }
}

fn encode_tile(
    raster: &Raster,
    format: TileFormat,
    background: [u8; 3],
) -> Result<Vec<u8>, SinkError> {
    match format {
        TileFormat::Raw => Ok(raster.data().to_vec()),
        TileFormat::Png => encode_png(raster),
        TileFormat::Jpeg { quality } => encode_jpeg(raster, quality, background),
        TileFormat::Webp => crate::sink::encode_webp(raster),
    }
}

#[non_exhaustive]
pub struct ObjectStoreSink {
    cfg: ObjectStoreConfig,
    plan: PyramidPlan,
    format: TileFormat,
    engine_config: Mutex<Option<crate::engine::EngineConfig>>,
}

impl std::fmt::Debug for ObjectStoreSink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ObjectStoreSink")
            .field("cfg", &self.cfg)
            .field("format", &self.format)
            .finish()
    }
}

impl ObjectStoreSink {
    pub fn new(
        cfg: ObjectStoreConfig,
        plan: PyramidPlan,
        format: TileFormat,
    ) -> Result<Self, SinkError> {
        if cfg.store.is_none() {
            return Err(SinkError::Other(
                "ObjectStoreSink: no backend attached. Call \
                 ObjectStoreConfig::with_object_store(Arc<dyn ObjectStore>) \
                 to inject an ObjectStore implementation."
                    .into(),
            ));
        }
        Ok(Self {
            cfg,
            plan,
            format,
            engine_config: Mutex::new(None),
        })
    }

    pub fn list_objects(&self) -> Result<Vec<String>, SinkError> {
        let store =
            self.cfg.store.as_ref().ok_or_else(|| {
                SinkError::Other("ObjectStoreSink: backend is not configured".into())
            })?;
        store.list(self.cfg.key_prefix.trim_matches('/'))
    }

    fn key_for(&self, coord: TileCoord) -> Option<String> {
        let level = self.plan.levels.get(coord.level as usize)?;
        if coord.col >= level.cols || coord.row >= level.rows {
            return None;
        }
        let ext = self.format.extension();
        let key = match self.plan.layout {
            crate::planner::Layout::DeepZoom => deep_zoom_key(
                &self.cfg.key_prefix,
                &self.cfg.image_name,
                coord.level,
                coord.col,
                coord.row,
                ext,
            ),
            crate::planner::Layout::Xyz => xyz_key(
                &self.cfg.key_prefix,
                &self.cfg.image_name,
                coord.level,
                coord.col,
                coord.row,
                ext,
            ),
            crate::planner::Layout::Google => google_key(
                &self.cfg.key_prefix,
                &self.cfg.image_name,
                coord.level,
                coord.col,
                coord.row,
                ext,
            ),
            crate::planner::Layout::Zoomify | crate::planner::Layout::Iiif => {
                let rel = self.plan.tile_path(coord, ext)?;
                let trimmed = self.cfg.key_prefix.trim_matches('/');
                if trimmed.is_empty() {
                    format!("{}/{rel}", self.cfg.image_name)
                } else {
                    format!("{trimmed}/{}/{rel}", self.cfg.image_name)
                }
            }
        };
        Some(key)
    }
}

impl TileSink for ObjectStoreSink {
    fn write_tile(&self, tile: &Tile) -> Result<(), SinkError> {
        let key = self
            .key_for(tile.coord)
            .ok_or_else(|| SinkError::Other(format!("invalid tile coord {:?}", tile.coord)))?;

        let payload: Vec<u8> = if tile.blank {
            vec![BLANK_TILE_MARKER]
        } else {
            encode_tile(
                &tile.raster,
                self.format,
                background_from(&self.engine_config),
            )?
        };

        let _ = self.cfg.multipart_threshold;

        let store =
            self.cfg.store.as_ref().ok_or_else(|| {
                SinkError::Other("ObjectStoreSink: backend is not configured".into())
            })?;
        store.put(&key, &payload)
    }

    fn record_engine_config(&self, config: &crate::engine::EngineConfig) {
        *crate::poison::recover(&self.engine_config) = Some(config.clone());
    }

    fn finish(&self) -> Result<(), SinkError> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pixel::PixelFormat;
    use crate::sink::color_type_for_format;

    #[test]
    fn deep_zoom_key_with_prefix() {
        assert_eq!(
            deep_zoom_key("pyramids/run-1", "output", 8, 3, 4, "png"),
            "pyramids/run-1/output_files/8/3_4.png"
        );
    }

    #[test]
    fn deep_zoom_key_without_prefix() {
        assert_eq!(
            deep_zoom_key("", "image", 0, 0, 0, "png"),
            "image_files/0/0_0.png"
        );
    }

    #[test]
    fn deep_zoom_key_trims_slashes() {
        let k = deep_zoom_key("/foo/bar/", "img", 1, 2, 3, "jpg");
        assert_eq!(k, "foo/bar/img_files/1/2_3.jpg");
        assert!(!k.contains("//"));
    }

    #[test]
    fn config_builder_sets_fields() {
        let cfg = ObjectStoreConfig::s3("http://localhost:9000", "bucket")
            .with_access_key("ak", "sk")
            .with_key_prefix("p")
            .with_image_name("img")
            .with_multipart_threshold(1024);
        assert_eq!(cfg.endpoint, "http://localhost:9000");
        assert_eq!(cfg.bucket, "bucket");
        assert_eq!(cfg.access_key.as_deref(), Some("ak"));
        assert_eq!(cfg.secret_key.as_deref(), Some("sk"));
        assert_eq!(cfg.key_prefix, "p");
        assert_eq!(cfg.image_name, "img");
        assert_eq!(cfg.multipart_threshold, 1024);
    }

    #[test]
    fn new_without_backend_mentions_with_object_store() {
        use crate::planner::{Layout, PyramidPlanner};
        let cfg = ObjectStoreConfig::s3("http://localhost:9000", "bucket");
        let plan = PyramidPlanner::new(256, 256, 256, 0, Layout::DeepZoom)
            .expect("planner params are valid")
            .plan();
        let err = ObjectStoreSink::new(cfg, plan, TileFormat::Png).unwrap_err();
        let msg = format!("{err:?}");
        assert!(
            msg.contains("with_object_store"),
            "error should point callers to the injection API: {msg}"
        );
    }

    #[derive(Default)]
    struct RecordingStore {
        puts: std::sync::Mutex<Vec<(String, Vec<u8>)>>,
    }

    impl RecordingStore {
        fn keys(&self) -> Vec<String> {
            self.puts
                .lock()
                .unwrap()
                .iter()
                .map(|(k, _)| k.clone())
                .collect()
        }
    }

    impl ObjectStore for RecordingStore {
        fn put(&self, key: &str, bytes: &[u8]) -> Result<(), SinkError> {
            self.puts
                .lock()
                .unwrap()
                .push((key.to_string(), bytes.to_vec()));
            Ok(())
        }
    }

    #[test]
    fn list_objects_is_unsupported_even_after_writes() {
        use crate::planner::{Layout, PyramidPlanner};
        use crate::sink::TileSink;

        let store = Arc::new(RecordingStore::default());
        let cfg = ObjectStoreConfig::s3("http://localhost:9000", "bucket")
            .with_object_store(store.clone());
        let plan = PyramidPlanner::new(256, 256, 256, 0, Layout::DeepZoom)
            .expect("planner params are valid")
            .plan();
        let sink = ObjectStoreSink::new(cfg, plan, TileFormat::Png)
            .expect("sink constructs once a backend is injected");

        let tile = Tile {
            coord: TileCoord::new(0, 0, 0),
            raster: Raster::zeroed(256, 256, PixelFormat::Rgb8).unwrap(),
            blank: false,
        };
        sink.write_tile(&tile).expect("tile upload succeeds");

        assert_eq!(
            store.keys().len(),
            1,
            "backend must have recorded exactly one put"
        );

        let err = sink
            .list_objects()
            .expect_err("list_objects must not report success while unimplemented");
        assert!(
            matches!(err, SinkError::Unsupported(_)),
            "expected SinkError::Unsupported, got {err:?}"
        );
        let msg = err.to_string();
        assert!(
            msg.contains("list_objects") && msg.contains("LIST"),
            "error must name the operation and the missing transport: {msg}"
        );
    }

    #[derive(Default)]
    struct ListingStore {
        puts: std::sync::Mutex<Vec<String>>,
        last_prefix: std::sync::Mutex<Option<String>>,
    }

    impl ObjectStore for ListingStore {
        fn put(&self, key: &str, _bytes: &[u8]) -> Result<(), SinkError> {
            self.puts.lock().unwrap().push(key.to_string());
            Ok(())
        }

        fn list(&self, prefix: &str) -> Result<Vec<String>, SinkError> {
            *self.last_prefix.lock().unwrap() = Some(prefix.to_string());
            Ok(self
                .puts
                .lock()
                .unwrap()
                .iter()
                .filter(|k| k.starts_with(prefix))
                .cloned()
                .collect())
        }
    }

    #[test]
    fn list_objects_delegates_to_overriding_backend() {
        use crate::planner::{Layout, PyramidPlanner};
        use crate::sink::TileSink;

        let store = Arc::new(ListingStore::default());
        let cfg = ObjectStoreConfig::s3("http://localhost:9000", "bucket")
            .with_key_prefix("/run-1/")
            .with_image_name("deleg")
            .with_object_store(store.clone());
        let plan = PyramidPlanner::new(256, 256, 256, 0, Layout::DeepZoom)
            .expect("planner params are valid")
            .plan();
        let sink = ObjectStoreSink::new(cfg, plan, TileFormat::Png)
            .expect("sink constructs once a backend is injected");

        let tile = Tile {
            coord: TileCoord::new(0, 0, 0),
            raster: Raster::zeroed(256, 256, PixelFormat::Rgb8).unwrap(),
            blank: false,
        };
        sink.write_tile(&tile).expect("tile upload succeeds");

        let listed = sink
            .list_objects()
            .expect("list_objects delegates to the overriding backend");
        assert_eq!(
            listed,
            vec!["run-1/deleg_files/0/0_0.png".to_string()],
            "list_objects must return the keys the backend holds"
        );

        assert_eq!(
            store.last_prefix.lock().unwrap().as_deref(),
            Some("run-1"),
            "list_objects must delegate with the write-path-trimmed key_prefix"
        );
    }

    #[test]
    fn default_trait_list_refuses_loud() {
        let store = RecordingStore::default();
        let err = ObjectStore::list(&store, "any-prefix")
            .expect_err("defaulted ObjectStore::list must refuse");
        assert!(
            matches!(err, SinkError::Unsupported(_)),
            "expected SinkError::Unsupported, got {err:?}"
        );
        let msg = err.to_string();
        assert!(
            msg.contains("list_objects") && msg.contains("LIST"),
            "default list error must name the operation and the missing transport: {msg}"
        );
    }

    #[test]
    fn the_object_store_sink_refuses_the_uint_carrier_by_name() {
        let n = |v: u16| core::num::NonZeroU16::new(v).unwrap();
        let u = PixelFormat::Uint32(n(1));
        let msg = color_type_for_format(u)
            .expect_err("a uint raster is not an image tile")
            .to_string();
        assert!(
            msg.contains("32-bit unsigned") && msg.contains("Uint32"),
            "the refusal does not name the carrier: {msg}"
        );
        let f = PixelFormat::FloatF32(n(1));
        let fmsg = color_type_for_format(f)
            .expect_err("a float raster is not an image tile")
            .to_string();
        assert!(fmsg.contains("float"), "{fmsg}");
        assert_ne!(msg, fmsg);
    }

    fn files_under(dir: &std::path::Path) -> Vec<String> {
        fn walk(base: &std::path::Path, dir: &std::path::Path, out: &mut Vec<String>) {
            let Ok(entries) = std::fs::read_dir(dir) else {
                return;
            };
            for entry in entries {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    walk(base, &path, out);
                } else {
                    let rel = path.strip_prefix(base).unwrap();
                    let parts: Vec<String> = rel
                        .components()
                        .map(|c| c.as_os_str().to_string_lossy().into_owned())
                        .collect();
                    out.push(parts.join("/"));
                }
            }
        }
        let mut out = Vec::new();
        walk(dir, dir, &mut out);
        out.sort();
        out
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn directory_store_round_trips_objects() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("bucket");
        let store = DirectoryObjectStore::new(&root);
        assert_eq!(store.root(), root.as_path());

        store.put("run/a/0_0.png", b"hello world").expect("put");
        store.put("run/b.png", b"xy").expect("put");
        store.put("runner/c.png", b"z").expect("put");
        store
            .put("other/d.png", b"")
            .expect("an empty object is an object");
        assert_eq!(
            std::fs::read(root.join("run/a/0_0.png")).unwrap(),
            b"hello world"
        );

        assert_eq!(
            store.list("run").expect("list"),
            vec!["run/a/0_0.png", "run/b.png", "runner/c.png"]
        );
        assert_eq!(
            store.list("run/").expect("list"),
            vec!["run/a/0_0.png", "run/b.png"]
        );
        assert_eq!(store.list("").expect("list everything").len(), 4);
        assert!(store.list("nothing/").expect("list").is_empty());

        assert_eq!(store.get_range("run/a/0_0.png", 6, 5).unwrap(), b"world");
        assert_eq!(store.get_range("run/a/0_0.png", 11, 0).unwrap(), b"");
        assert_eq!(store.size("run/a/0_0.png").unwrap(), Some(11));
        assert_eq!(store.size("other/d.png").unwrap(), Some(0));

        assert!(store.get_range("run/b.png", 1, 5).is_err());
        assert!(store.get_range("run/missing.png", 0, 1).is_err());
        assert!(store.size("run/missing.png").is_err());
        assert!(store.size("run/a").is_err());
        assert!(store.get_range("run/a", 0, 0).is_err());

        store.put("run/b.png", b"replaced").expect("overwrite");
        assert_eq!(store.get_range("run/b.png", 0, 8).unwrap(), b"replaced");
        assert_eq!(store.size("run/b.png").unwrap(), Some(8));

        let fresh = DirectoryObjectStore::new(dir.path().join("not-yet"));
        assert!(fresh.list("").expect("list").is_empty());
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn directory_store_refuses_keys_that_escape_the_root() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("bucket");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(dir.path().join("secret"), b"outside").unwrap();
        let store = DirectoryObjectStore::new(&root);
        for key in [
            "",
            "/",
            "..",
            ".",
            "../secret",
            "a/../../secret",
            "a/..",
            "/etc/passwd",
            "a//b",
            "a/",
            "./a",
            "a/./b",
            "a\\..\\..\\secret",
            "..\\secret",
            "a\0b",
        ] {
            assert!(
                store.put(key, b"no").is_err(),
                "put {key:?} must be refused"
            );
            assert!(
                store.get_range(key, 0, 1).is_err(),
                "get_range {key:?} must be refused"
            );
            assert!(store.size(key).is_err(), "size {key:?} must be refused");
        }
        assert_eq!(
            std::fs::read(dir.path().join("secret")).unwrap(),
            b"outside",
            "the file beside the root is untouched"
        );
        assert!(
            files_under(&root).is_empty(),
            "nothing was written inside the root either: {:?}",
            files_under(&root)
        );
    }

    #[cfg(unix)]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn directory_store_does_not_follow_symlinks_out_of_the_root() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("bucket");
        let outside = dir.path().join("outside");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(outside.join("secret"), b"outside").unwrap();
        std::os::unix::fs::symlink(&outside, root.join("link")).unwrap();
        std::os::unix::fs::symlink(outside.join("secret"), root.join("file-link")).unwrap();

        let store = DirectoryObjectStore::new(&root);
        assert!(store.get_range("link/secret", 0, 1).is_err());
        assert!(store.size("link/secret").is_err());
        assert!(store.get_range("file-link", 0, 1).is_err());
        assert!(store.size("file-link").is_err());
        assert!(store.put("link/planted", b"no").is_err());
        assert!(!outside.join("planted").exists(), "nothing landed outside");
        assert!(
            store.list("").expect("list").is_empty(),
            "a symlink is not an object"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn directory_store_bucket_is_one_plain_name() {
        let dir = tempfile::tempdir().unwrap();
        let store = DirectoryObjectStore::for_bucket(dir.path(), "tiles").expect("plain name");
        assert_eq!(store.root(), dir.path().join("tiles").as_path());
        store.put("run/0.png", b"t").unwrap();
        assert_eq!(
            std::fs::read(dir.path().join("tiles/run/0.png")).unwrap(),
            b"t"
        );
        assert!(DirectoryObjectStore::for_bucket(dir.path(), "my.bucket-1").is_ok());

        for bucket in [
            "", ".", "..", "a/b", "/abs", "../up", "a\\b", "x\0y", "tiles/",
        ] {
            assert!(
                DirectoryObjectStore::for_bucket(dir.path(), bucket).is_err(),
                "bucket {bucket:?} must be refused"
            );
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn directory_store_interrupted_write_never_leaves_a_torn_object() {
        use std::io::Write;
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("bucket");
        let store = DirectoryObjectStore::new(&root);
        store
            .put("run/0.png", b"the whole old object")
            .expect("put");

        let err = store
            .put_with("run/0.png", |f| {
                f.write_all(b"half of the new")?;
                Err(std::io::Error::other("the writer died here"))
            })
            .expect_err("a failed write is an error");
        assert!(err.to_string().contains("the writer died here"), "{err}");
        assert_eq!(
            store.get_range("run/0.png", 0, 20).unwrap(),
            b"the whole old object"
        );
        assert_eq!(store.size("run/0.png").unwrap(), Some(20));
        assert_eq!(
            files_under(&root),
            vec!["run/0.png"],
            "the staging file went with the failed write"
        );

        assert!(
            store
                .put_with("run/1.png", |f| {
                    f.write_all(b"partial")?;
                    Err(std::io::Error::other("killed"))
                })
                .is_err()
        );
        assert!(store.size("run/1.png").is_err());
        assert_eq!(store.list("").unwrap(), vec!["run/0.png"]);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn directory_store_never_lists_a_dead_writers_staging_file() {
        use std::io::Write;
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("bucket");
        let store = DirectoryObjectStore::new(&root);
        store.put("run/0.png", b"old").expect("put");

        let staged = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = store.put_with("run/0.png", |f| {
                f.write_all(b"torn")?;
                panic!("the process died between write and rename");
            });
        }));
        assert!(staged.is_err());
        let on_disk = files_under(&root);
        let leftover: Vec<&String> = on_disk.iter().filter(|p| *p != "run/0.png").collect();
        assert_eq!(
            leftover.len(),
            1,
            "the dead write left its staging file: {on_disk:?}"
        );

        assert_eq!(store.list("").unwrap(), vec!["run/0.png"]);
        assert_eq!(store.get_range("run/0.png", 0, 3).unwrap(), b"old");
        assert!(
            store.size(leftover[0]).is_err() && store.put(leftover[0], b"x").is_err(),
            "a staging name is not a key"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn the_sink_round_trips_a_pyramid_through_the_directory_store() {
        use crate::planner::{Layout, PyramidPlanner};
        let plan = PyramidPlanner::new(96, 64, 32, 0, Layout::DeepZoom)
            .unwrap()
            .plan();
        let mut pixels = vec![0u8; 96 * 64 * 3];
        for (i, p) in pixels.iter_mut().enumerate() {
            *p = (i * 7 % 251) as u8;
        }
        let src = Raster::new(96, 64, PixelFormat::Rgb8, pixels).unwrap();

        let run = |store: Arc<dyn ObjectStore>| {
            let cfg = ObjectStoreConfig::s3("file://unused", "tiles")
                .with_key_prefix("runs/1")
                .with_object_store(store);
            let sink = ObjectStoreSink::new(cfg, plan.clone(), TileFormat::Png).unwrap();
            crate::EngineBuilder::new(&src, plan.clone(), &sink)
                .run()
                .unwrap();
            sink
        };

        let reference = Arc::new(RecordingStore::default());
        run(reference.clone());
        let mut expected = reference.puts.lock().unwrap().clone();
        expected.sort();
        assert!(!expected.is_empty());

        let dir = tempfile::tempdir().unwrap();
        let store = Arc::new(DirectoryObjectStore::for_bucket(dir.path(), "tiles").unwrap());
        let sink = run(store.clone());

        let keys: Vec<String> = expected.iter().map(|(k, _)| k.clone()).collect();
        assert_eq!(
            sink.list_objects().expect("the sink lists through it"),
            keys
        );
        for (key, bytes) in &expected {
            let len = usize::try_from(store.size(key).unwrap().unwrap()).unwrap();
            assert_eq!(&store.get_range(key, 0, len).unwrap(), bytes, "{key}");
        }
    }
}
