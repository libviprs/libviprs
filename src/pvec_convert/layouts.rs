//! One `.pvec` per paper layout (issue #1564, slice 5 of #1557).
//!
//! [`PvecLayoutSet`] opens the drawing once, walks its paper layouts in tab order and converts each
//! one under [`ViewProfile::print_profile`] with the same `run` a [`PvecConversion`] uses, so a sheet
//! of the set and a sheet converted on its own are the same bytes. Each sheet is published atomically
//! at `<stem>.<NN>-<slug>.pvec` with its report beside it; the set is not atomic, and
//! `<stem>.sheets.json` is written last, so its presence says the run finished.
//!
//! `NN` is the layout's 1-based position among all the drawing's paper layouts, zero padded to the
//! width of their count and at least two digits, so a directory listing is the sheet order and two
//! files of one set never collide. The slug is the layout name with every byte outside
//! `[A-Za-z0-9._-]` turned into `-`, runs of `-` collapsed, leading and trailing `-` and `.` trimmed,
//! at most 64 bytes, and `layout` when nothing is left.
//!
//! A layout with no paper-space entity other than its viewports, and no viewport that is on, plotted
//! and has a view, is [`SheetSkip::Empty`]: listed, nothing written. One whose kept content writes
//! nothing is [`SheetSkip::EmptyAfterView`], and so is a layout whose only such viewport is its
//! paper view (number 1, showing paper space 1:1 centred on itself, the conversion's own rule),
//! which is not converted at all (#1583). Either way a file an earlier run left at that sheet's
//! path is removed. Any other failure of one sheet is
//! [`SheetSkip::Failed`], its path is left as it was, and the others go on. A drawing with no paper
//! layout writes nothing at all and does not fall back to model space: [`PvecConversion::convert`] is
//! the call for that. An index an earlier run left is removed before the first sheet, so a run that
//! stops part way never leaves one that says it finished.

use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::Serialize;
use thiserror::Error;

use super::{PvecConversion, PvecConversionOutput, PvecConvertError, report_failure};
use crate::cad::CadSource;
use crate::observe::EngineEvent;
use crate::pvec::dwg_acadrust::AcadrustProvider;
use crate::pvec::publish::{PublishError, report_path};
use crate::pvec::report::SheetSummary;
use crate::pvec::writer::WriteError;
use crate::pvec::{
    DwgProvider, EntityScope, LayoutKind, LayoutState, ProviderError, SourceUnit, SpaceSelection,
    ViewProfile, ViewportEntity,
};

/// Why a whole set failed. One sheet failing is not this: it is a [`SheetSkip::Failed`] row.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum LayoutSetError {
    /// The destination is not an existing directory.
    #[error("{0} is not a directory")]
    NotADirectory(PathBuf),
    /// The source is bytes and no [`stem`](PvecLayoutSet::stem) was given, or the stem is empty or
    /// not a plain file name.
    #[error("the sheets need a file stem: give one, as a plain file name, with `stem`")]
    StemRequired,
    /// The drawing could not be opened.
    #[error("the source could not be opened")]
    Open(#[source] ProviderError),
    /// The drawing's layouts could not be listed.
    #[error("the drawing's layouts could not be listed")]
    Layouts(#[source] ProviderError),
    /// A layout named in [`layouts`](PvecLayoutSet::layouts) is not one of the drawing's paper layouts.
    #[error("paper layout {requested:?} not found, the paper layouts that exist are {available:?}")]
    LayoutNotFound {
        /// Asked for.
        requested: String,
        /// The paper layouts that exist, in tab order.
        available: Vec<String>,
    },
    /// The set index could not be written. The sheets before it were published.
    #[error("the set index could not be written")]
    Index(#[source] io::Error),
    /// The cancel token fired. Sheets published before it stay; no index is written.
    #[error("cancelled")]
    Cancelled,
    /// The set's deadline passed (#1674). Sheets published before it stay; no index is written.
    #[error("the deadline passed")]
    Deadline,
}

impl LayoutSetError {
    /// A stable, upper snake code for this failure (#1674), for a caller that has to tell one from
    /// another without reading the message.
    #[must_use]
    pub fn code(&self) -> &'static str {
        match self {
            Self::NotADirectory(_) => "NOT_A_DIRECTORY",
            Self::StemRequired => "STEM_REQUIRED",
            Self::Open(_) => "OPEN_FAILED",
            Self::Layouts(_) => "LAYOUTS_FAILED",
            Self::LayoutNotFound { .. } => "LAYOUT_NOT_FOUND",
            Self::Index(_) => "INDEX_FAILED",
            Self::Cancelled => "CANCELLED",
            Self::Deadline => "DEADLINE",
        }
    }
}

impl SheetSkip {
    /// A stable, upper snake code for why this sheet has no file (#1674): `EMPTY`,
    /// `EMPTY_AFTER_VIEW`, or the code of the conversion error that failed it.
    #[must_use]
    pub fn code(&self) -> &'static str {
        match self {
            Self::Empty => "EMPTY",
            Self::EmptyAfterView => "EMPTY_AFTER_VIEW",
            Self::Failed(e) => e.code(),
        }
    }
}

/// Why a sheet has no file.
#[derive(Debug)]
#[non_exhaustive]
pub enum SheetSkip {
    /// The layout has nothing on it to print.
    Empty,
    /// The layout has content, and none of it is drawn under the print profile.
    EmptyAfterView,
    /// The sheet's conversion failed.
    Failed(PvecConvertError),
}

/// One paper layout of the set.
#[derive(Debug)]
pub struct SheetOutcome {
    /// The layout's own name.
    pub layout: String,
    /// Its 1-based position among the drawing's paper layouts, in tab order.
    pub tab_order: u32,
    /// Where its artifact is, or would have been.
    pub file: PathBuf,
    /// The conversion, or why there is no file.
    pub outcome: Result<PvecConversionOutput, SheetSkip>,
}

/// What a set produced.
#[derive(Debug)]
pub struct LayoutSetOutput {
    /// One row per layout converted or skipped, in tab order.
    pub sheets: Vec<SheetOutcome>,
    /// The set index, or `None` when the drawing has no paper layout and nothing was written.
    pub index: Option<PathBuf>,
}

impl LayoutSetOutput {
    /// The sheets that were written.
    pub fn written(&self) -> impl Iterator<Item = &SheetOutcome> {
        self.sheets.iter().filter(|s| s.outcome.is_ok())
    }

    /// The sheets whose conversion failed. An empty sheet is not a failure.
    pub fn failed(&self) -> impl Iterator<Item = &SheetOutcome> {
        self.sheets
            .iter()
            .filter(|s| matches!(s.outcome, Err(SheetSkip::Failed(_))))
    }
}

/// Every paper layout of a drawing, one `.pvec` each.
pub struct PvecLayoutSet<'a> {
    source: CadSource<'a>,
    dest_dir: &'a Path,
    stem: Option<String>,
    select: Option<Vec<String>>,
    #[allow(clippy::type_complexity)]
    sheet: Box<dyn for<'s> Fn(PvecConversion<'s>) -> PvecConversion<'s> + 'a>,
    deadline: Option<Duration>,
    keep_rows: bool,
    /// The label of the source revision record (#1833); `Some` writes the record.
    revision: Option<String>,
}

impl<'a> PvecLayoutSet<'a> {
    /// The paper layouts of `source`, into the existing directory `dest_dir`.
    #[must_use]
    pub fn new(source: CadSource<'a>, dest_dir: &'a Path) -> Self {
        Self {
            source,
            dest_dir,
            stem: None,
            select: None,
            sheet: Box::new(|c| c),
            deadline: None,
            keep_rows: true,
            revision: None,
        }
    }

    /// Write the source revision record into every sheet (#1833).
    #[must_use]
    pub fn source_revision(mut self, label: impl Into<String>) -> Self {
        self.revision = Some(label.into());
        self
    }

    /// Whether each written sheet's outcome keeps the report's per entity rows (the default). The
    /// rows are in the report file beside the artifact either way, and on a drawing of tens of
    /// thousands of entities a set of dozens of sheets holds every sheet's rows at once when they
    /// are kept (#1704). Without them `report.entities` is empty and the totals, the view, the
    /// sheet summary and the rest of the report are as they were.
    #[must_use]
    pub fn keep_rows(mut self, keep: bool) -> Self {
        self.keep_rows = keep;
        self
    }

    /// Only these layouts, matched the way a [`SpaceSelection::PaperLayout`] is (ASCII case
    /// ignored). They keep the number they have in the whole set and come out in tab order.
    #[must_use]
    pub fn layouts<S: Into<String>>(mut self, names: impl IntoIterator<Item = S>) -> Self {
        self.select = Some(names.into_iter().map(Into::into).collect());
        self
    }

    /// The file stem of every sheet. Required for [`CadSource::Bytes`]; a path's own stem otherwise.
    #[must_use]
    pub fn stem(mut self, stem: impl Into<String>) -> Self {
        self.stem = Some(stem.into());
        self
    }

    /// A wall-clock bound on the whole set, counted from `convert` or `convert_with` (#1674). When
    /// it passes the set stops with [`LayoutSetError::Deadline`]: sheets already published stay, the
    /// rest never start and no index is written. A deadline a sheet's own options set (with
    /// [`PvecConversion::deadline`]) bounds that sheet only, and fails it with the code `DEADLINE`.
    #[must_use]
    pub fn deadline(mut self, within: std::time::Duration) -> Self {
        self.deadline = Some(within);
        self
    }

    /// The options of each sheet's conversion, set with [`PvecConversion`]'s own builder: unit,
    /// limits, components, calibration, cancel token, observer and the rest. It runs once per
    /// sheet on a conversion under that layout's print profile; the profile's space is the layout
    /// whatever it sets.
    #[must_use]
    pub fn sheets(
        mut self,
        options: impl for<'s> Fn(PvecConversion<'s>) -> PvecConversion<'s> + 'a,
    ) -> Self {
        self.sheet = Box::new(options);
        self
    }

    /// Every file the drawing names, where the lookup found each and what the loader makes of it,
    /// with the notes a plot would carry for them (#1746). Nothing is written.
    ///
    /// # Errors
    ///
    /// [`ProviderError`](crate::pvec::ProviderError) when the drawing does not open.
    pub fn references(&self) -> Result<super::PlotReferences, crate::pvec::ProviderError> {
        self.references_with::<crate::pvec::dwg_acadrust::AcadrustProvider>()
    }

    /// As [`references`](Self::references), with provider `P`.
    ///
    /// # Errors
    ///
    /// [`ProviderError`](crate::pvec::ProviderError) when the drawing does not open.
    pub fn references_with<P: crate::pvec::DwgProvider>(
        &self,
    ) -> Result<super::PlotReferences, crate::pvec::ProviderError> {
        super::references::open_and_collect::<P>(self.source, None, None, None, true)
    }

    /// Converts with the default provider, acadrust. Each sheet's unit is the header's unless the
    /// sheet options set one.
    ///
    /// # Errors
    ///
    /// [`LayoutSetError`]: only for what stops the whole set.
    pub fn convert(self) -> Result<LayoutSetOutput, LayoutSetError> {
        let at = self.deadline.and_then(|d| Instant::now().checked_add(d));
        self.check().and_then(|stem| {
            let (provider, revision) = self.open_source(AcadrustProvider::open)?;
            let unit = provider.source_unit();
            self.run(&provider, Some(unit), &stem, at, revision)
        })
    }

    /// Converts with provider `P`. The trait carries no unit, so the sheet options must set one,
    /// or every sheet fails with [`PvecConvertError::UnitRequired`].
    ///
    /// # Errors
    ///
    /// As [`convert`](Self::convert).
    pub fn convert_with<P: DwgProvider>(self) -> Result<LayoutSetOutput, LayoutSetError> {
        let at = self.deadline.and_then(|d| Instant::now().checked_add(d));
        self.check().and_then(|stem| {
            let (provider, revision) = self.open_source(P::open)?;
            self.run(&provider, None, &stem, at, revision)
        })
    }

    /// Opens the source for the whole set. With a revision asked for, the source is read once, hashed,
    /// and opened from memory, and the record (without parameters) is handed back for every sheet (#1833).
    fn open_source<P: DwgProvider>(
        &self,
        open: impl FnOnce(CadSource<'_>) -> Result<P, crate::pvec::ProviderError>,
    ) -> Result<(P, Option<super::SourceRevision>), LayoutSetError> {
        let Some(label) = &self.revision else {
            return Ok((open(self.source).map_err(LayoutSetError::Open)?, None));
        };
        let mut record = super::SourceRevision {
            source_digest: [0; 32],
            source_length: 0,
            producer_params: [0; 32],
            source_kind: 0,
            label: label.clone(),
        };
        let bytes = super::read_revision(self.source, 1, &mut record).map_err(|e| {
            LayoutSetError::Open(crate::pvec::ProviderError::Open {
                provider: "source",
                detail: e.to_string(),
            })
        })?;
        let provider = open(CadSource::Bytes(&bytes)).map_err(LayoutSetError::Open)?;
        Ok((provider, Some(record)))
    }

    /// The destination and the stem, both before the drawing is opened.
    fn check(&self) -> Result<String, LayoutSetError> {
        if !self.dest_dir.is_dir() {
            return Err(LayoutSetError::NotADirectory(self.dest_dir.to_path_buf()));
        }
        let stem = self.stem.clone().or_else(|| match self.source {
            CadSource::Path(p) => p.file_stem().map(|s| s.to_string_lossy().into_owned()),
            CadSource::Bytes(_) => None,
        });
        stem.filter(|s| !s.is_empty() && !s.contains(['/', '\\']) && s != "." && s != "..")
            .ok_or(LayoutSetError::StemRequired)
    }

    fn run<P: DwgProvider>(
        self,
        provider: &P,
        header_unit: Option<SourceUnit>,
        stem: &str,
        at: Option<Instant>,
        revision: Option<super::SourceRevision>,
    ) -> Result<LayoutSetOutput, LayoutSetError> {
        /// An error and its sources, for the index.
        fn chain(e: &dyn std::error::Error) -> String {
            let mut out = e.to_string();
            let mut at = e.source();
            while let Some(s) = at {
                out.push_str(": ");
                out.push_str(&s.to_string());
                at = s.source();
            }
            out
        }
        /// Removes `path`; one that is not there is already gone.
        fn remove(path: &Path) -> io::Result<()> {
            match fs::remove_file(path) {
                Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e),
                _ => Ok(()),
            }
        }

        let paper: Vec<LayoutState> = provider
            .layouts()
            .map_err(LayoutSetError::Layouts)?
            .into_iter()
            .filter(|l| l.kind == LayoutKind::Paper)
            .collect();
        let mut wanted = vec![self.select.is_none(); paper.len()];
        for name in self.select.iter().flatten() {
            let at = paper
                .iter()
                .position(|l| l.name.eq_ignore_ascii_case(name))
                .ok_or_else(|| LayoutSetError::LayoutNotFound {
                    requested: name.clone(),
                    available: paper.iter().map(|l| l.name.clone()).collect(),
                })?;
            wanted[at] = true;
        }
        // An index from an earlier run would say this one finished, so it goes before any sheet.
        let index = self.dest_dir.join(format!("{stem}.sheets.json"));
        remove(&index).map_err(LayoutSetError::Index)?;
        if paper.is_empty() {
            return Ok(LayoutSetOutput {
                sheets: Vec::new(),
                index: None,
            });
        }
        let width = paper.len().to_string().len().max(2);

        let viewports = listed_viewports(provider);
        // The layout name as a file name part: every byte outside `[A-Za-z0-9._-]` becomes `-`, runs
        // of `-` collapse, `-` and `.` are trimmed from both ends, at most 64 bytes, `layout` when
        // nothing is left.
        let slug = |name: &str| -> String {
            let mut s = String::with_capacity(name.len());
            for b in name.bytes() {
                let b = if b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_') {
                    b
                } else {
                    b'-'
                };
                if !(b == b'-' && s.ends_with('-')) {
                    s.push(char::from(b));
                }
            }
            let trim = |s: &str| s.trim_matches(['-', '.']).to_owned();
            let mut s = trim(&s);
            s.truncate(64);
            let s = trim(&s);
            if s.is_empty() { "layout".to_owned() } else { s }
        };

        let mut sheets = Vec::new();
        let mut rows = Vec::new();
        let total = wanted.iter().filter(|w| **w).count() as u32;
        let chosen = paper.iter().enumerate().filter(|(n, _)| wanted[*n]);
        for ((n, layout), started) in chosen.zip(1u32..) {
            let nn = format!("{:0width$}", n + 1);
            let name = format!("{stem}.{nn}-{}.pvec", slug(&layout.name));
            let file = self.dest_dir.join(&name);
            let mut c = (self.sheet)(
                PvecConversion::new(self.source, &file)
                    .view_profile(ViewProfile::print_profile(layout.name.as_str())),
            );
            c.view_profile.space = SpaceSelection::PaperLayout(layout.name.clone());
            c.revision.clone_from(&revision);
            if let Some(at) = at {
                c.cancel = c.cancel.with_deadline(at);
            }
            if c.cancel.is_cancelled() {
                return Err(if c.cancel.deadline_passed() {
                    LayoutSetError::Deadline
                } else {
                    LayoutSetError::Cancelled
                });
            }
            let observer = c.observer.clone();
            let tell = |event: EngineEvent| {
                if let Some(o) = &observer {
                    o.on_event(event);
                }
            };
            tell(EngineEvent::ConversionSheetStarted {
                index: started,
                total,
                layout: layout.name.clone(),
            });
            let finish = |status: &str, code: Option<&str>| {
                tell(EngineEvent::ConversionSheetFinished {
                    index: started,
                    total,
                    layout: layout.name.clone(),
                    status: status.to_owned(),
                    code: code.map(str::to_owned),
                });
            };
            let result = match sheet_skip(provider, layout, &viewports) {
                Ok(Some(skipped)) => Ok(Err(skipped)),
                Err(e) => Err(PvecConvertError::View(e.into())),
                Ok(None) => match c.unit.or(header_unit) {
                    Some(unit) => c.run(provider, unit).map(Ok),
                    None => Err(PvecConvertError::UnitRequired),
                },
            };
            let mut outcome = match report_failure(observer.as_deref(), result) {
                Ok(done) => done,
                Err(PvecConvertError::Cancelled) => {
                    finish("cancelled", Some("CANCELLED"));
                    return Err(LayoutSetError::Cancelled);
                }
                // The set's own deadline ends the set. One a sheet's options set only fails that sheet.
                Err(PvecConvertError::Deadline) if at.is_some_and(|at| Instant::now() >= at) => {
                    finish("deadline", Some("DEADLINE"));
                    return Err(LayoutSetError::Deadline);
                }
                Err(
                    PvecConvertError::NothingStorable { .. }
                    | PvecConvertError::Write(WriteError::NoGeometry),
                ) => Err(SheetSkip::EmptyAfterView),
                Err(e) => Err(SheetSkip::Failed(e)),
            };
            // A sheet with nothing to print has no file, so one an earlier run left there goes. A
            // failed sheet leaves its path as it was, the way a failed `PvecConversion` does.
            if matches!(outcome, Err(SheetSkip::Empty | SheetSkip::EmptyAfterView))
                && let Err(e) = remove(&file).and_then(|()| remove(&report_path(&file)))
            {
                outcome = Err(SheetSkip::Failed(PvecConvertError::Publish(
                    PublishError::Io(e),
                )));
            }
            if !self.keep_rows
                && let Ok(done) = &mut outcome
            {
                done.report.entities = Vec::new();
            }
            let (status, reason, written) = match &outcome {
                Ok(o) => ("written", None, Some(o.written)),
                Err(SheetSkip::Empty) => ("empty", None, None),
                Err(SheetSkip::EmptyAfterView) => ("empty-after-view", None, None),
                Err(SheetSkip::Failed(e)) => ("failed", Some(chain(e)), None),
            };
            finish(
                status,
                match &outcome {
                    Err(SheetSkip::Failed(e)) => Some(e.code()),
                    _ => None,
                },
            );
            let sheet = outcome.as_ref().ok().and_then(|o| o.report.sheet.clone());
            rows.push(IndexRow {
                layout: layout.name.clone(),
                tab_order: n as u32 + 1,
                nn,
                file: name,
                status,
                reason,
                written,
                sheet,
            });
            sheets.push(SheetOutcome {
                layout: layout.name.clone(),
                tab_order: n as u32 + 1,
                file,
                outcome,
            });
        }

        let partial = self.dest_dir.join(format!("{stem}.sheets.json.partial"));
        let body = Index {
            schema_version: 1,
            source: match self.source {
                CadSource::Path(p) => p.display().to_string(),
                CadSource::Bytes(_) => "(bytes)".to_owned(),
            },
            stem,
            paper_layouts: paper.len() as u32,
            sheets: rows,
        };
        let written = File::create(&partial)
            .and_then(|mut f| {
                serde_json::to_writer_pretty(&mut f, &body).map_err(io::Error::other)?;
                f.sync_all()
            })
            .and_then(|()| fs::rename(&partial, &index));
        if let Err(e) = written {
            let _ = fs::remove_file(&partial);
            return Err(LayoutSetError::Index(e));
        }
        Ok(LayoutSetOutput {
            sheets,
            index: Some(index),
        })
    }
}

/// One paper layout of a drawing, as [`paper_sheets`] lists it.
#[derive(Debug)]
pub struct PaperSheet {
    /// The layout's own name.
    pub layout: String,
    /// Its 1-based position among the drawing's paper layouts, in tab order: the number
    /// [`PvecLayoutSet`] gives its file.
    pub tab_order: u32,
    /// `None` for a sheet, else [`SheetSkip::Empty`] or [`SheetSkip::EmptyAfterView`] by the rule
    /// the set skips layouts by.
    pub skip: Option<SheetSkip>,
}

/// Every paper layout of `source` in tab order, and whether it is a sheet, without converting any
/// of them or writing anything (#1622). A caller that turns each sheet into a page of its own (one
/// plan per print layout) learns how many pages there are before it converts the first.
///
/// A layout listed as a sheet can still come out [`SheetSkip::EmptyAfterView`] when it is
/// converted, when none of its content survives the print profile (a layer that is off, say):
/// only the conversion knows that. A drawing with no paper layout lists nothing.
///
/// # Errors
///
/// [`LayoutSetError::Open`] when the drawing does not open, [`LayoutSetError::Layouts`] when its
/// layouts, their entities or its viewports cannot be read.
pub fn paper_sheets<P: DwgProvider>(
    source: CadSource<'_>,
) -> Result<Vec<PaperSheet>, LayoutSetError> {
    let provider = P::open(source).map_err(LayoutSetError::Open)?;
    let viewports = listed_viewports(&provider);
    provider
        .layouts()
        .map_err(LayoutSetError::Layouts)?
        .into_iter()
        .filter(|l| l.kind == LayoutKind::Paper)
        .enumerate()
        .map(|(n, layout)| {
            let skip =
                sheet_skip(&provider, &layout, &viewports).map_err(LayoutSetError::Layouts)?;
            Ok(PaperSheet {
                layout: layout.name,
                tab_order: n as u32 + 1,
                skip,
            })
        })
        .collect()
}

/// The drawing's viewports, read once for all its layouts. A provider that cannot list viewports
/// has none to show.
pub(super) fn listed_viewports<P: DwgProvider>(
    provider: &P,
) -> Result<Vec<ViewportEntity>, ProviderError> {
    provider.viewports().or_else(|e| match e {
        ProviderError::CannotReport(_) => Ok(Vec::new()),
        e => Err(e),
    })
}

/// `None` when `layout` is a sheet, else why it is skipped.
///
/// A layout is a sheet (#1557, item 6) when it has an entity of its own other than a viewport, or
/// a viewport onto the model that is on, not hidden when plotting and has a view height. One on a
/// no-plot layer counts: it prints what it shows and only its border is hidden (P-3, #1577). One
/// whose only such viewport is its paper view (the conversion's own rule, #1583) is a blank sheet,
/// `EmptyAfterView` without being converted; one with neither is `Empty`. [`PvecLayoutSet`] and
/// [`paper_sheets`] both ask this, so a listing and a set never disagree.
pub(super) fn sheet_skip<P: DwgProvider>(
    provider: &P,
    layout: &LayoutState,
    viewports: &Result<Vec<ViewportEntity>, ProviderError>,
) -> Result<Option<SheetSkip>, ProviderError> {
    let mut cursor = provider.entities(&EntityScope::Layout(layout.id))?;
    while let Some(e) = cursor.next_entity()? {
        if e.provenance.class_name != "VIEWPORT" {
            return Ok(None);
        }
    }
    let mut blank = false;
    for v in viewports
        .as_ref()
        .map_err(Clone::clone)?
        .iter()
        .filter(|v| v.layout == layout.id && v.visible && !v.hide_plot && v.view_height > 0.0)
    {
        if !super::paper_view(v) {
            return Ok(None);
        }
        blank = true;
    }
    Ok(Some(if blank {
        SheetSkip::EmptyAfterView
    } else {
        SheetSkip::Empty
    }))
}

/// `<stem>.sheets.json`.
#[derive(Serialize)]
struct Index<'a> {
    schema_version: u32,
    source: String,
    stem: &'a str,
    paper_layouts: u32,
    sheets: Vec<IndexRow>,
}

#[derive(Serialize)]
struct IndexRow {
    layout: String,
    tab_order: u32,
    nn: String,
    file: String,
    status: &'static str,
    reason: Option<String>,
    written: Option<u64>,
    /// The report's `sheet` section: paper, unit, rotation, plot scale, CTB name. Absent for a
    /// sheet with no file, which has no report to take it from.
    sheet: Option<SheetSummary>,
}
