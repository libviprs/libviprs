//! One lookup for the files a drawing names (EPIC D, #1746).
//!
//! A drawing stores a path for each image, xref, underlay and font it uses, spelled the way the
//! machine that drew it spelled it: a drive letter, a UNC share, a climb out with `..`. The library
//! never opens a file by such a name on its own. The caller names a directory, and [`SupportDir`]
//! finds the stored path's tail inside it:
//!
//! 1. The stored path is split on `\\` and `/`. A drive letter, a UNC host and share and every
//!    leading `.` and `..` are dropped. An empty result, a NUL, a `..` left after the leading run,
//!    more than 64 components or more than 1024 bytes is refused with a note, not an error.
//! 2. The remaining components are tried as a path under the root, longest suffix first, down to the
//!    bare file name. Nothing is searched recursively.
//! 3. Each component matches exactly first, then with ASCII case ignored. When two names of one
//!    directory differ only by case the byte-wise smallest wins and the lookup says so.
//! 4. A file named inside an xref is looked up first under the xref's own folder (`near`), then from
//!    the root.
//! 5. The candidate is canonicalised and has to sit inside the canonical root and be a regular file,
//!    else the lookup is `plot-file-unsafe`. [`SupportDir::read`] compares the file's device and
//!    inode with what the lookup saw, so a swap between the two is `plot-file-unsafe` as well.
//!
//! Each directory is listed once and the listing is kept; one with more than
//! [`MAX_SUPPORT_DIR_ENTRIES`] entries is `plot-file-dir-too-large`.

use std::collections::HashMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use super::plot_files::PlotFileError;

/// The most entries a directory may have before the lookup refuses to list it.
pub const MAX_SUPPORT_DIR_ENTRIES: usize = 65_536;
/// The longest stored path the lookup accepts, bytes.
pub const MAX_STORED_PATH_BYTES: usize = 1024;
/// The most components a stored path may have.
pub const MAX_STORED_COMPONENTS: usize = 64;

/// A confined directory the support files of one run are looked up in.
#[derive(Debug)]
pub struct SupportDir {
    root: PathBuf,
    listings: HashMap<PathBuf, Vec<String>>,
}

/// What a lookup came to.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Lookup {
    /// A regular file inside the root.
    Found(Found),
    /// Nothing under the root has the stored path's tail.
    NotFound,
    /// The stored path itself was refused; the note is `support-path-refused <stored>`.
    Refused(String),
}

/// A file a lookup found, with what it saw of it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Found {
    path: PathBuf,
    id: FileId,
    /// `support-file-ambiguous <name>` when two names differed only by case.
    pub ambiguous: Option<String>,
}

impl Found {
    /// The canonical path of the file, inside the root.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

/// Which file the lookup saw: device and inode where there are any, else size and modification time.
#[derive(Debug, Clone, PartialEq, Eq)]
struct FileId(u64, u64, u128);

fn file_id(m: &fs::Metadata) -> FileId {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        FileId(m.dev(), m.ino(), 0)
    }
    #[cfg(not(unix))]
    {
        let t = m
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos());
        FileId(m.len(), 0, t)
    }
}

/// The components of a stored path that name a file under a root, or `None` when it is refused.
fn split_stored(stored: &str) -> Option<Vec<&str>> {
    if stored.len() > MAX_STORED_PATH_BYTES || stored.contains('\0') {
        return None;
    }
    let unc = stored.starts_with("\\\\") || stored.starts_with("//");
    let mut parts = stored
        .split(['\\', '/'])
        .filter(|c| !c.is_empty())
        .peekable();
    if unc {
        // The host and the share.
        parts.next();
        parts.next();
    } else if let Some(first) = parts.peek()
        && first.len() == 2
        && first.as_bytes()[0].is_ascii_alphabetic()
        && first.as_bytes()[1] == b':'
    {
        parts.next();
    }
    let mut out: Vec<&str> = Vec::new();
    let mut leading = true;
    for c in parts {
        if leading && (c == "." || c == "..") {
            continue;
        }
        leading = false;
        match c {
            "." => {}
            ".." => return None,
            _ => out.push(c),
        }
    }
    if out.is_empty() || out.len() > MAX_STORED_COMPONENTS {
        return None;
    }
    Some(out)
}

impl SupportDir {
    /// Opens `root` as the directory files are looked up in.
    ///
    /// # Errors
    ///
    /// `plot-file-unreadable` when `root` does not canonicalise to a readable directory.
    pub fn open(root: &Path) -> Result<Self, PlotFileError> {
        let root = fs::canonicalize(root)
            .map_err(|e| PlotFileError::Unreadable(format!("{}: {e}", root.display())))?;
        if !root.is_dir() {
            return Err(PlotFileError::Unreadable(format!(
                "{} is not a directory",
                root.display()
            )));
        }
        Ok(Self {
            root,
            listings: HashMap::new(),
        })
    }

    /// The canonical root.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    fn list(&mut self, dir: &Path) -> Result<&[String], PlotFileError> {
        if !self.listings.contains_key(dir) {
            let mut names = Vec::new();
            if let Ok(rd) = fs::read_dir(dir) {
                for e in rd.filter_map(Result::ok) {
                    if names.len() >= MAX_SUPPORT_DIR_ENTRIES {
                        return Err(PlotFileError::DirTooLarge);
                    }
                    if let Ok(n) = e.file_name().into_string() {
                        names.push(n);
                    }
                }
            }
            self.listings.insert(dir.to_path_buf(), names);
        }
        Ok(&self.listings[dir])
    }

    /// The entry of `dir` called `name`: exact, else ASCII case ignored with the byte-wise smallest
    /// of several. The flag says the case match was ambiguous.
    fn entry(&mut self, dir: &Path, name: &str) -> Result<Option<(String, bool)>, PlotFileError> {
        let names = self.list(dir)?;
        if names.iter().any(|n| n == name) {
            return Ok(Some((name.to_owned(), false)));
        }
        let mut hits: Vec<&String> = names
            .iter()
            .filter(|n| n.eq_ignore_ascii_case(name))
            .collect();
        hits.sort();
        Ok(hits.first().map(|n| ((*n).clone(), hits.len() > 1)))
    }

    /// Looks `stored` up, in `near` (a folder under the root, an xref's own) first when it is given.
    ///
    /// # Errors
    ///
    /// `plot-file-unsafe` for a match that leaves the root or is not a regular file, and
    /// `plot-file-dir-too-large` for a directory over [`MAX_SUPPORT_DIR_ENTRIES`].
    pub fn lookup(&mut self, stored: &str, near: Option<&Path>) -> Result<Lookup, PlotFileError> {
        let Some(parts) = split_stored(stored) else {
            return Ok(Lookup::Refused(format!("support-path-refused {stored}")));
        };
        let mut bases = Vec::new();
        if let Some(n) = near {
            bases.push(self.root.join(n));
        }
        bases.push(self.root.clone());
        for base in bases {
            for start in 0..parts.len() {
                if let Some((path, ambiguous)) = self.walk(&base, &parts[start..])? {
                    return self.confirm(&path, ambiguous);
                }
            }
        }
        Ok(Lookup::NotFound)
    }

    fn walk(
        &mut self,
        base: &Path,
        parts: &[&str],
    ) -> Result<Option<(PathBuf, Option<String>)>, PlotFileError> {
        let mut at = base.to_path_buf();
        let mut ambiguous = None;
        for (i, part) in parts.iter().enumerate() {
            let Some((name, many)) = self.entry(&at, part)? else {
                return Ok(None);
            };
            if many {
                ambiguous = Some(format!("support-file-ambiguous {name}"));
            }
            at.push(&name);
            if i + 1 < parts.len() && !fs::metadata(&at).is_ok_and(|m| m.is_dir()) {
                return Ok(None);
            }
        }
        Ok(Some((at, ambiguous)))
    }

    fn confirm(&self, path: &Path, ambiguous: Option<String>) -> Result<Lookup, PlotFileError> {
        let unsafe_path = |why: &str| PlotFileError::Unsafe(format!("{}: {why}", path.display()));
        let canonical = fs::canonicalize(path).map_err(|e| unsafe_path(&e.to_string()))?;
        if !canonical.starts_with(&self.root) {
            return Err(unsafe_path("resolves outside the directory"));
        }
        let meta = fs::symlink_metadata(&canonical).map_err(|e| unsafe_path(&e.to_string()))?;
        if !meta.is_file() {
            return Err(unsafe_path("is not a regular file"));
        }
        Ok(Lookup::Found(Found {
            path: canonical,
            id: file_id(&meta),
            ambiguous,
        }))
    }

    /// Reads a found file, at most `max` bytes.
    ///
    /// # Errors
    ///
    /// `plot-file-unsafe` when the file is no longer the one the lookup saw (it was swapped for
    /// another, or is no longer a regular file), `plot-file-too-large` over `max`, and
    /// `plot-file-unreadable` otherwise.
    pub fn read(&self, found: &Found, max: usize) -> Result<Vec<u8>, PlotFileError> {
        let name = found.path.display();
        let unsafe_path = |why: &str| PlotFileError::Unsafe(format!("{name}: {why}"));
        let now = fs::symlink_metadata(&found.path).map_err(|e| unsafe_path(&e.to_string()))?;
        if !now.is_file() || file_id(&now) != found.id {
            return Err(unsafe_path("is not the file the lookup saw"));
        }
        let file = fs::File::open(&found.path)
            .map_err(|e| PlotFileError::Unreadable(format!("{name}: {e}")))?;
        let meta = file
            .metadata()
            .map_err(|e| PlotFileError::Unreadable(format!("{name}: {e}")))?;
        if !meta.is_file() || file_id(&meta) != found.id {
            return Err(unsafe_path("is not the file the lookup saw"));
        }
        if meta.len() > max as u64 {
            return Err(PlotFileError::TooLarge(
                usize::try_from(meta.len()).unwrap_or(usize::MAX),
            ));
        }
        let mut bytes = Vec::with_capacity(usize::try_from(meta.len()).unwrap_or(0));
        file.take(max as u64 + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| PlotFileError::Unreadable(format!("{name}: {e}")))?;
        if bytes.len() > max {
            return Err(PlotFileError::TooLarge(bytes.len()));
        }
        Ok(bytes)
    }
}
