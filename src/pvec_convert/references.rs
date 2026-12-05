//! What a drawing names on disk, and what the lookup makes of each name (#1746).
//!
//! `references()` on a plot opens the drawing, lists every file it names with the path it stores,
//! where the shared lookup found it under the caller's directory (or `None`) and the loader's
//! verdict on it, and writes nothing. A file that is missing is a note; a file that is there and
//! bad (too big, not an image, a symlink out of the directory) is an error, and the plot itself runs
//! the same check before it writes anything.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use crate::cad::CadSource;
use crate::cad::plot_files::{MAX_PLOT_IMAGE_BYTES, PlotFileError, PlotImageBudget};
use crate::cad::support_files::{Lookup, SupportDir};
use crate::pvec::{DwgProvider, EntityScope, ProviderError};

/// The most notes a plot or its preflight keeps. The last one counts what was dropped.
pub const MAX_NOTES: usize = 512;

/// The most image files a plot looks up.
pub const MAX_REFERENCED_IMAGES: usize = 256;

/// Which kind of support file a drawing names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[non_exhaustive]
pub enum SupportKind {
    /// An IMAGE definition's file.
    Image,
    /// An external reference's drawing.
    Xref,
    /// The SHX or TrueType font file a text style names (#1744).
    Font,
    /// The SHX big font file a text style names (#1744).
    BigFont,
}

/// One file a drawing names.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ReferencedFile {
    /// What the drawing uses the file for.
    pub kind: SupportKind,
    /// The path as the drawing stores it.
    pub stored: String,
    /// Where the lookup found it, canonical and inside the caller's directory.
    pub resolved: Option<PathBuf>,
    /// Why the loader refused a file that was found (or the directory itself), as a plot would.
    pub error: Option<PlotFileError>,
}

/// Every file a drawing names and what the plot would say about them.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct PlotReferences {
    /// The files, by kind and then stored path.
    pub files: Vec<ReferencedFile>,
    /// The notes the plot would carry for them, each once, in the order they arose, at most
    /// [`MAX_NOTES`].
    pub notes: Vec<String>,
}

impl PlotReferences {
    /// The first refusal, which stops a plot before it writes.
    #[must_use]
    pub fn first_error(&self) -> Option<&PlotFileError> {
        self.files.iter().find_map(|f| f.error.as_ref())
    }
}

/// Each note once, in the order met, and at most [`MAX_NOTES`] of them.
pub(crate) fn tidy_notes(notes: Vec<String>) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut out: Vec<String> = notes
        .into_iter()
        .filter(|n| seen.insert(n.clone()))
        .collect();
    if out.len() > MAX_NOTES {
        let dropped = out.len() - (MAX_NOTES - 1);
        out.truncate(MAX_NOTES - 1);
        out.push(format!("notes-capped {dropped}"));
    }
    out
}

/// The last component of a stored path, for a note.
fn named(stored: &str) -> &str {
    stored.rsplit(['\\', '/']).next().unwrap_or_default()
}

/// Opens `source` with `P` and lists what it names. `images` is the caller's images directory;
/// `ole_previews` says whether OLE2FRAME previews are drawn (when not, their count is a note).
///
/// # Errors
///
/// [`ProviderError`] when the drawing does not open.
pub(crate) fn open_and_collect<P: DwgProvider>(
    source: CadSource<'_>,
    images: Option<&Path>,
    xrefs: Option<&Path>,
    fonts: Option<&Path>,
    ole_previews: bool,
) -> Result<PlotReferences, ProviderError> {
    let provider = P::open(source)?;
    let mut found = collect(&provider, images, xrefs, ole_previews);
    fonts_of(&provider, fonts, &mut found);
    Ok(found)
}

/// What `provider`'s drawing names, looked up in `images`.
pub(crate) fn collect<P: DwgProvider>(
    provider: &P,
    images: Option<&Path>,
    xrefs: Option<&Path>,
    scan_ole: bool,
) -> PlotReferences {
    let mut out = PlotReferences::default();
    let mut notes = Vec::new();

    let stored: BTreeSet<String> = provider.image_files().into_iter().collect();
    let mut support = images.map(SupportDir::open);
    let mut budget = PlotImageBudget::new();
    for (n, path) in stored.into_iter().enumerate() {
        let mut file = ReferencedFile {
            kind: SupportKind::Image,
            stored: path.clone(),
            resolved: None,
            error: None,
        };
        match support.as_mut() {
            None => notes.push(format!("image-not-placed {}", named(&path))),
            Some(Err(e)) => file.error = Some(e.clone()),
            Some(Ok(_)) if n >= MAX_REFERENCED_IMAGES => {
                file.error = Some(PlotFileError::TooMany(n + 1));
            }
            Some(Ok(dir)) => match dir.lookup(&path, None) {
                Err(e) => file.error = Some(e),
                Ok(Lookup::NotFound) => notes.push(format!("image-not-placed {}", named(&path))),
                Ok(Lookup::Refused(note)) => {
                    notes.push(note);
                    notes.push(format!("image-not-placed {}", named(&path)));
                }
                Ok(Lookup::Found(found)) => {
                    notes.extend(found.ambiguous.clone());
                    file.resolved = Some(found.path().to_path_buf());
                    file.error = dir
                        .read(&found, MAX_PLOT_IMAGE_BYTES)
                        .and_then(|bytes| budget.load(&bytes))
                        .err();
                }
            },
        }
        out.files.push(file);
    }

    // The drawing's xref attachments (the host's own: what an xref names in turn is only known once
    // it is opened). One that is unloaded is not looked up.
    let mut attached = provider.xref_blocks().unwrap_or_default();
    attached.sort_by(|a, b| a.path.cmp(&b.path));
    attached.dedup_by(|a, b| a.path == b.path);
    let mut xsupport = xrefs.map(SupportDir::open);
    for x in attached {
        let mut file = ReferencedFile {
            kind: SupportKind::Xref,
            stored: x.path.clone(),
            resolved: None,
            error: None,
        };
        if x.unloaded {
            notes.push(format!("xref-unloaded {}", x.block_name));
        } else {
            match xsupport.as_mut() {
                None => {}
                Some(Err(e)) => file.error = Some(e.clone()),
                Some(Ok(dir)) => match dir.lookup(&x.path, None) {
                    Err(e) => file.error = Some(e),
                    Ok(Lookup::NotFound) => notes.push(format!("xref-not-found {}", x.path)),
                    Ok(Lookup::Refused(note)) => {
                        notes.push(note);
                        notes.push(format!("xref-not-found {}", x.path));
                    }
                    Ok(Lookup::Found(found)) => {
                        notes.extend(found.ambiguous.clone());
                        file.resolved = Some(found.path().to_path_buf());
                        file.error = dir.read(&found, super::xref::MAX_XREF_BYTES).err();
                    }
                },
            }
        }
        out.files.push(file);
    }

    if scan_ole {
        let mut frames = 0usize;
        for layout in provider.layouts().unwrap_or_default() {
            if let Ok(mut cursor) = provider.entities(&EntityScope::Layout(layout.id))
                && let Ok(all) = cursor.collect_all()
            {
                frames += all
                    .iter()
                    .filter(|e| e.provenance.class_name == "OLE2FRAME")
                    .count();
            }
        }
        if frames > 0 {
            notes.push(format!("ole-previews-off {frames}"));
        }
    }

    out.notes = tidy_notes(notes);
    out
}

/// Adds the font files the drawing's text styles name to `out`, looked up in `fonts` (#1744). Every
/// style of the style table is listed, used or not. Nothing is looked up, and no note is made, when
/// no directory was given.
pub(crate) fn fonts_of<P: DwgProvider>(
    provider: &P,
    fonts: Option<&Path>,
    out: &mut PlotReferences,
) {
    use crate::cad::plot_files::{
        MAX_PLOT_FONT_BYTES, MAX_PLOT_FONTS, load_shx_font, load_truetype,
    };
    let mut wanted: BTreeSet<(SupportKind, String)> = BTreeSet::new();
    for s in provider.text_style_table() {
        let (primary, truetype) = if !s.font_file.trim().is_empty() {
            let f = s.font_file.trim().to_owned();
            let tt = f.to_ascii_lowercase().ends_with(".ttf");
            (f, tt)
        } else if !s.true_type_font.trim().is_empty() {
            (format!("{}.ttf", s.true_type_font.trim()), true)
        } else {
            continue;
        };
        let shx = |n: &str| {
            if named(n).contains('.') {
                n.to_owned()
            } else {
                format!("{n}.shx")
            }
        };
        wanted.insert((
            SupportKind::Font,
            if truetype { primary } else { shx(&primary) },
        ));
        if !truetype && !s.big_font_file.trim().is_empty() {
            wanted.insert((SupportKind::BigFont, shx(s.big_font_file.trim())));
        }
    }
    let mut support = fonts.map(SupportDir::open);
    let mut notes = Vec::new();
    for (n, (kind, path)) in wanted.into_iter().enumerate() {
        let mut file = ReferencedFile {
            kind,
            stored: path.clone(),
            resolved: None,
            error: None,
        };
        let missing = if kind == SupportKind::BigFont {
            format!("big-font-not-found {}", named(&path))
        } else {
            format!("font-substituted {}", named(&path))
        };
        match support.as_mut() {
            None => {}
            Some(Err(e)) => file.error = Some(e.clone()),
            Some(Ok(_)) if n >= MAX_PLOT_FONTS => file.error = Some(PlotFileError::TooMany(n + 1)),
            Some(Ok(dir)) => match dir.lookup(&path, None) {
                Err(e) => file.error = Some(e),
                Ok(Lookup::NotFound) => notes.push(missing),
                Ok(Lookup::Refused(note)) => {
                    notes.push(note);
                    notes.push(missing);
                }
                Ok(Lookup::Found(found)) => {
                    notes.extend(found.ambiguous.clone());
                    file.resolved = Some(found.path().to_path_buf());
                    file.error = dir
                        .read(&found, MAX_PLOT_FONT_BYTES)
                        .and_then(|bytes| {
                            if path.to_ascii_lowercase().ends_with(".ttf") {
                                load_truetype(&bytes).map(|_| ())
                            } else {
                                load_shx_font(&bytes).map(|_| ())
                            }
                        })
                        .err();
                }
            },
        }
        out.files.push(file);
    }
    out.notes.extend(notes);
    out.notes = tidy_notes(std::mem::take(&mut out.notes));
}
