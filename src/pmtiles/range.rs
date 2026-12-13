use std::fs::File;
use std::io;
use std::path::Path;

use crate::pmtiles::PmTilesError;

pub trait RangeReader: Send + Sync {
    fn read_range(&self, offset: u64, len: usize) -> io::Result<Vec<u8>>;

    fn size(&self) -> io::Result<Option<u64>> {
        Ok(None)
    }

    fn is_local_file(&self) -> bool {
        false
    }
}

impl<R: RangeReader + ?Sized> RangeReader for Box<R> {
    fn read_range(&self, offset: u64, len: usize) -> io::Result<Vec<u8>> {
        (**self).read_range(offset, len)
    }

    fn size(&self) -> io::Result<Option<u64>> {
        (**self).size()
    }

    fn is_local_file(&self) -> bool {
        (**self).is_local_file()
    }
}

impl<R: RangeReader + ?Sized> RangeReader for std::sync::Arc<R> {
    fn read_range(&self, offset: u64, len: usize) -> io::Result<Vec<u8>> {
        (**self).read_range(offset, len)
    }

    fn size(&self) -> io::Result<Option<u64>> {
        (**self).size()
    }

    fn is_local_file(&self) -> bool {
        (**self).is_local_file()
    }
}

#[derive(Debug)]
pub struct FileRangeReader {
    file: File,
    len: u64,
    #[cfg(not(unix))]
    cursor: std::sync::Mutex<()>,
}

impl FileRangeReader {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, PmTilesError> {
        let file = File::open(path)?;
        Self::from_file(file)
    }

    pub fn from_file(file: File) -> Result<Self, PmTilesError> {
        let len = file.metadata()?.len();
        Ok(Self {
            file,
            len,
            #[cfg(not(unix))]
            cursor: std::sync::Mutex::new(()),
        })
    }

    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl RangeReader for FileRangeReader {
    fn read_range(&self, offset: u64, len: usize) -> io::Result<Vec<u8>> {
        if len == 0 {
            return Ok(Vec::new());
        }

        let end = offset.checked_add(len as u64).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "range end overflows u64")
        })?;
        if end > self.len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!(
                    "range {offset}..{end} runs past the end of a {} byte file",
                    self.len
                ),
            ));
        }

        let mut buf = Vec::new();
        buf.try_reserve_exact(len)
            .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
        buf.resize(len, 0);

        self.read_exact_at_offset(&mut buf, offset)?;
        Ok(buf)
    }

    fn size(&self) -> io::Result<Option<u64>> {
        Ok(Some(self.len))
    }

    fn is_local_file(&self) -> bool {
        true
    }
}

#[cfg(unix)]
impl FileRangeReader {
    fn read_exact_at_offset(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        use std::os::unix::fs::FileExt;
        self.file.read_exact_at(buf, offset)
    }
}

#[cfg(not(unix))]
impl FileRangeReader {
    fn read_exact_at_offset(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        use std::io::{Read, Seek, SeekFrom};
        let _guard = self
            .cursor
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut file = &self.file;
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(buf)
    }
}

#[cfg(feature = "object-store-sink")]
#[cfg_attr(docsrs, doc(cfg(feature = "object-store-sink")))]
pub struct ObjectStoreRangeReader {
    store: std::sync::Arc<dyn crate::sink_object_store::ObjectStore>,
    key: String,
}

#[cfg(feature = "object-store-sink")]
impl std::fmt::Debug for ObjectStoreRangeReader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ObjectStoreRangeReader")
            .field("key", &self.key)
            .field("store", &"<dyn ObjectStore>")
            .finish()
    }
}

#[cfg(feature = "object-store-sink")]
impl ObjectStoreRangeReader {
    pub fn new(
        store: std::sync::Arc<dyn crate::sink_object_store::ObjectStore>,
        key: impl Into<String>,
    ) -> Self {
        Self {
            store,
            key: key.into(),
        }
    }

    pub fn store(&self) -> &std::sync::Arc<dyn crate::sink_object_store::ObjectStore> {
        &self.store
    }

    pub fn key(&self) -> &str {
        &self.key
    }
}

#[cfg(feature = "object-store-sink")]
#[derive(Debug, thiserror::Error)]
#[error("object store: {0}")]
struct ObjectStoreFailure(#[source] crate::sink::SinkError);

#[cfg(feature = "object-store-sink")]
impl ObjectStoreFailure {
    fn into_io(error: crate::sink::SinkError) -> io::Error {
        let kind = match &error {
            crate::sink::SinkError::Io(inner) => inner.kind(),
            crate::sink::SinkError::Unsupported(_) => io::ErrorKind::Unsupported,
            _ => io::ErrorKind::Other,
        };
        io::Error::new(kind, Self(error))
    }
}

#[cfg(feature = "object-store-sink")]
impl RangeReader for ObjectStoreRangeReader {
    fn read_range(&self, offset: u64, len: usize) -> io::Result<Vec<u8>> {
        if len == 0 {
            return Ok(Vec::new());
        }

        let got = self
            .store
            .get_range(&self.key, offset, len)
            .map_err(ObjectStoreFailure::into_io)?;

        if got.len() != len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "a ranged read of {len} bytes at offset {offset} from {} came back \
                     {} bytes long. A backend must answer exactly the range it was \
                     asked for: a longer body is a 200 where a 206 was asked for, and \
                     a shorter one is a truncated read",
                    self.key,
                    got.len()
                ),
            ));
        }

        Ok(got)
    }

    fn size(&self) -> io::Result<Option<u64>> {
        match self.store.size(&self.key) {
            Ok(size) => Ok(size),
            Err(crate::sink::SinkError::Unsupported(_)) => Ok(None),
            Err(other) => Err(ObjectStoreFailure::into_io(other)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn ramp_file() -> (tempfile::NamedTempFile, Vec<u8>) {
        let mut file = tempfile::NamedTempFile::new().expect("temp file");
        let payload: Vec<u8> = (0..=255u8).collect();
        file.write_all(&payload).expect("write");
        file.flush().expect("flush");
        (file, payload)
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn a_range_comes_back_exactly_as_asked_for() {
        let (file, payload) = ramp_file();
        let reader = FileRangeReader::open(file.path()).unwrap();

        assert_eq!(reader.len(), 256);
        assert!(!reader.is_empty());
        assert_eq!(reader.size().unwrap(), Some(256));

        assert_eq!(reader.read_range(0, 4).unwrap(), payload[0..4]);
        assert_eq!(reader.read_range(127, 1).unwrap(), vec![127]);
        assert_eq!(reader.read_range(200, 56).unwrap(), payload[200..256]);
        assert_eq!(reader.read_range(255, 1).unwrap(), vec![255]);
        assert!(reader.read_range(0, 0).unwrap().is_empty());
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn the_bound_is_on_offset_plus_length_not_on_length_alone() {
        let (file, _) = ramp_file();
        let reader = FileRangeReader::open(file.path()).unwrap();

        assert!(
            reader.read_range(999_999, 10).is_err(),
            "offset past the end"
        );
        assert!(
            reader.read_range(250, 10).is_err(),
            "the sum is past the end"
        );
        assert!(reader.read_range(256, 1).is_err(), "one byte past the end");

        assert_eq!(reader.read_range(246, 10).unwrap().len(), 10);

        assert!(reader.read_range(u64::MAX, 2).is_err());
        assert!(reader.read_range(u64::MAX - 1, usize::MAX).is_err());
        assert!(reader.read_range(0, usize::MAX).is_err());
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn the_out_of_range_refusal_names_the_range_and_the_file() {
        let (file, _) = ramp_file();
        let reader = FileRangeReader::open(file.path()).unwrap();

        let err = reader.read_range(250, 10).unwrap_err();
        let text = err.to_string();
        assert_eq!(err.kind(), std::io::ErrorKind::UnexpectedEof);
        assert!(
            text.contains("250..260"),
            "the refusal must name the range it refused, got: {text}"
        );
        assert!(
            text.contains("256 byte file"),
            "the refusal must name the size it was measured against, got: {text}"
        );

        let err = reader.read_range(999_999, 10).unwrap_err();
        let text = err.to_string();
        assert!(
            text.contains("999999..1000009") && text.contains("256 byte file"),
            "an offset past the end must be refused by the bound, got: {text}"
        );

        let err = reader.read_range(u64::MAX, 2).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
        assert!(err.to_string().contains("overflows"), "{err}");

        assert_eq!(reader.read_range(246, 10).unwrap().len(), 10);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn a_short_read_is_an_error_rather_than_a_shorter_buffer() {
        let (file, _) = ramp_file();
        let reader = FileRangeReader::open(file.path()).unwrap();
        let err = reader.read_range(254, 4).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::UnexpectedEof);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn an_empty_file_is_never_an_archive() {
        let file = tempfile::NamedTempFile::new().expect("temp file");
        let reader = FileRangeReader::open(file.path()).unwrap();
        assert!(reader.is_empty());
        assert_eq!(reader.size().unwrap(), Some(0));
        assert!(reader.read_range(0, 127).is_err());
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn opening_something_that_is_not_there_is_a_typed_error() {
        let missing = std::path::Path::new("/nonexistent/f11/definitely-not-here.pmtiles");
        assert!(matches!(
            FileRangeReader::open(missing),
            Err(PmTilesError::Io(_))
        ));
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn one_reader_serves_several_threads_at_once() {
        let (file, payload) = ramp_file();
        let reader = FileRangeReader::open(file.path()).unwrap();

        std::thread::scope(|scope| {
            for start in 0..8u64 {
                let reader = &reader;
                let payload = &payload;
                scope.spawn(move || {
                    for _ in 0..64 {
                        let at = start * 32;
                        let got = reader.read_range(at, 32).unwrap();
                        assert_eq!(got, payload[at as usize..at as usize + 32]);
                    }
                });
            }
        });
    }

    struct InMemory(Vec<u8>);

    impl RangeReader for InMemory {
        fn read_range(&self, offset: u64, len: usize) -> io::Result<Vec<u8>> {
            let start = usize::try_from(offset)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "offset"))?;
            let end = start
                .checked_add(len)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "end"))?;
            if end > self.0.len() {
                return Err(io::Error::from(io::ErrorKind::UnexpectedEof));
            }
            Ok(self.0[start..end].to_vec())
        }
    }

    #[test]
    fn a_backend_that_does_not_know_its_size_says_so() {
        let reader = InMemory(b"PMTiles".to_vec());
        assert_eq!(reader.size().unwrap(), None);
        assert_eq!(reader.read_range(0, 7).unwrap(), b"PMTiles".to_vec());

        let boxed: Box<dyn RangeReader> = Box::new(InMemory(b"PMTiles".to_vec()));
        assert_eq!(boxed.read_range(3, 4).unwrap(), b"iles".to_vec());
    }
}
