use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::Serialize;
use sha2::{Digest, Sha256};
use thiserror::Error;

use super::{PvecConversion, PvecConversionOutput, PvecConvertError, report_failure};
use crate::cad::CadSource;
use crate::observe::EngineEvent;
use crate::pvec::diagnostics::DiagnosticCode;
use crate::pvec::dwg_acadrust::AcadrustProvider;
use crate::pvec::publish::{PublishError, report_path};
use crate::pvec::report::SheetSummary;
use crate::pvec::writer::WriteError;
use crate::pvec::{
    DwgProvider, EntityScope, LayoutKind, LayoutState, ProviderError, SourceUnit, SpaceSelection,
    ViewProfile, ViewportEntity,
};

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum LayoutSetError {
    #[error("{0} is not a directory")]
    NotADirectory(PathBuf),
    #[error("the sheets need a file stem: give one, as a plain file name, with `stem`")]
    StemRequired,
    #[error("the source could not be opened")]
    Open(#[source] ProviderError),
    #[error("the drawing's layouts could not be listed")]
    Layouts(#[source] ProviderError),
    #[error("paper layout {requested:?} not found, the paper layouts that exist are {available:?}")]
    LayoutNotFound {
        requested: String,
        available: Vec<String>,
    },
    #[error("the set index could not be written")]
    Index(#[source] io::Error),
    #[error("cancelled")]
    Cancelled,
    #[error("the deadline passed")]
    Deadline,
}

impl LayoutSetError {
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
    #[must_use]
    pub fn code(&self) -> &'static str {
        match self {
            Self::Empty => "EMPTY",
            Self::EmptyAfterView => "EMPTY_AFTER_VIEW",
            Self::Failed(e) => e.code(),
        }
    }
}

#[derive(Debug)]
#[non_exhaustive]
pub enum SheetSkip {
    Empty,
    EmptyAfterView,
    Failed(PvecConvertError),
}

#[derive(Debug)]
pub struct SheetOutcome {
    pub layout: String,
    pub tab_order: u32,
    pub file: PathBuf,
    pub outcome: Result<PvecConversionOutput, SheetSkip>,
}

#[derive(Debug)]
pub struct LayoutSetOutput {
    pub sheets: Vec<SheetOutcome>,
    pub index: Option<PathBuf>,
}

impl LayoutSetOutput {
    pub fn written(&self) -> impl Iterator<Item = &SheetOutcome> {
        self.sheets.iter().filter(|s| s.outcome.is_ok())
    }

    pub fn failed(&self) -> impl Iterator<Item = &SheetOutcome> {
        self.sheets
            .iter()
            .filter(|s| matches!(s.outcome, Err(SheetSkip::Failed(_))))
    }
}

pub struct PvecLayoutSet<'a> {
    source: CadSource<'a>,
    dest_dir: &'a Path,
    stem: Option<String>,
    select: Option<Vec<String>>,
    #[allow(clippy::type_complexity)]
    sheet: Box<dyn for<'s> Fn(PvecConversion<'s>) -> PvecConversion<'s> + 'a>,
    deadline: Option<Duration>,
    keep_rows: bool,
    revision: Option<String>,
    #[allow(clippy::type_complexity)]
    identity: Option<Box<dyn Fn(&str) -> Option<(Vec<u8>, Vec<u8>)> + 'a>>,
}

impl<'a> PvecLayoutSet<'a> {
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
            identity: None,
        }
    }

    #[must_use]
    pub fn identity(
        mut self,
        previous: impl Fn(&str) -> Option<(Vec<u8>, Vec<u8>)> + 'a,
    ) -> Self {
        self.identity = Some(Box::new(previous));
        self
    }

    #[must_use]
    pub fn source_revision(mut self, label: impl Into<String>) -> Self {
        self.revision = Some(label.into());
        self
    }

    #[must_use]
    pub fn keep_rows(mut self, keep: bool) -> Self {
        self.keep_rows = keep;
        self
    }

    #[must_use]
    pub fn layouts<S: Into<String>>(mut self, names: impl IntoIterator<Item = S>) -> Self {
        self.select = Some(names.into_iter().map(Into::into).collect());
        self
    }

    #[must_use]
    pub fn stem(mut self, stem: impl Into<String>) -> Self {
        self.stem = Some(stem.into());
        self
    }

    #[must_use]
    pub fn deadline(mut self, within: std::time::Duration) -> Self {
        self.deadline = Some(within);
        self
    }

    #[must_use]
    pub fn sheets(
        mut self,
        options: impl for<'s> Fn(PvecConversion<'s>) -> PvecConversion<'s> + 'a,
    ) -> Self {
        self.sheet = Box::new(options);
        self
    }

    pub fn references(&self) -> Result<super::PlotReferences, crate::pvec::ProviderError> {
        self.references_with::<crate::pvec::dwg_acadrust::AcadrustProvider>()
    }

    pub fn references_with<P: crate::pvec::DwgProvider>(
        &self,
    ) -> Result<super::PlotReferences, crate::pvec::ProviderError> {
        super::references::open_and_collect::<P>(self.source, None, None, None, true)
    }

    pub fn convert(self) -> Result<LayoutSetOutput, LayoutSetError> {
        let at = self.deadline.and_then(|d| Instant::now().checked_add(d));
        self.check().and_then(|stem| {
            let (provider, revision) = self.open_source(AcadrustProvider::open)?;
            let unit = provider.source_unit();
            self.run(&provider, Some(unit), &stem, at, revision)
        })
    }

    pub fn convert_with<P: DwgProvider>(self) -> Result<LayoutSetOutput, LayoutSetError> {
        let at = self.deadline.and_then(|d| Instant::now().checked_add(d));
        self.check().and_then(|stem| {
            let (provider, revision) = self.open_source(P::open)?;
            self.run(&provider, None, &stem, at, revision)
        })
    }

    fn open_source<P: DwgProvider>(
        &self,
        open: impl FnOnce(CadSource<'_>) -> Result<P, crate::pvec::ProviderError>,
    ) -> Result<(P, Option<super::SourceRevision>), LayoutSetError> {
        let Some(label) = self
            .revision
            .clone()
            .or_else(|| self.identity.is_some().then(String::new))
        else {
            return Ok((open(self.source).map_err(LayoutSetError::Open)?, None));
        };
        let mut record = super::SourceRevision::new([0; 32], 0, [0; 32], 0, label);
        let bytes = super::read_revision(self.source, 1, &mut record).map_err(|e| {
            LayoutSetError::Open(crate::pvec::ProviderError::Open {
                provider: "source",
                detail: e.to_string(),
            })
        })?;
        let provider = open(CadSource::Bytes(&bytes)).map_err(LayoutSetError::Open)?;
        Ok((provider, Some(record)))
    }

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
            if let Some(previous) = &self.identity {
                c.identity = Some(previous(&name));
                c.identity_seed = Some(
                    Sha256::new()
                        .chain_update(revision.as_ref().map_or([0; 32], |r| r.source_digest))
                        .chain_update(name.as_bytes())
                        .finalize()
                        .into(),
                );
            }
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
                done.report.diagnostics.retain(|d| {
                    !matches!(
                        d.code,
                        DiagnosticCode::EntityRequiresCapability
                            | DiagnosticCode::EntityUnsupported
                            | DiagnosticCode::EntityIgnoredByPolicy
                            | DiagnosticCode::InsertNotExpanded
                    )
                });
                done.report.diagnostics.shrink_to_fit();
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

#[derive(Debug)]
pub struct PaperSheet {
    pub layout: String,
    pub tab_order: u32,
    pub skip: Option<SheetSkip>,
}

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

pub(super) fn listed_viewports<P: DwgProvider>(
    provider: &P,
) -> Result<Vec<ViewportEntity>, ProviderError> {
    provider.viewports().or_else(|e| match e {
        ProviderError::CannotReport(_) => Ok(Vec::new()),
        e => Err(e),
    })
}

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
    sheet: Option<SheetSummary>,
}
