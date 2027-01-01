use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use super::fidelity::{Classification, FidelityClass};
use super::ordering::EntityId;
use super::view_profile::ViewReport;
use super::xref::XrefReport;

pub const SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntityRow {
    pub id: u64,
    pub source_class: String,
    pub source_handle: Option<u64>,
    pub semantic_type: Option<String>,
    pub fidelity: String,
    pub reason: Option<String>,
    pub policy_field: Option<String>,
    pub warnings: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub viewport: Option<u64>,
}

impl EntityRow {
    #[must_use]
    pub fn new(
        id: EntityId,
        classification: &Classification,
        source_handle: Option<u64>,
        semantic_type: Option<&str>,
        warnings: Vec<String>,
    ) -> Self {
        EntityRow {
            id: id.get(),
            source_class: classification.source_class().to_owned(),
            source_handle,
            semantic_type: semantic_type.map(str::to_owned),
            fidelity: classification.class().tag().to_owned(),
            reason: classification.reason().map(|r| r.code().to_owned()),
            policy_field: classification.policy_field().map(str::to_owned),
            warnings,
            viewport: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Totals {
    pub encountered: u64,
    pub by_fidelity: BTreeMap<String, u64>,
    pub by_source_class: BTreeMap<String, u64>,
    pub by_semantic_type: BTreeMap<String, u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ViewSummary {
    pub space: String,
    pub included: u64,
    pub excluded_by_field: BTreeMap<String, u64>,
    pub excluded_by_layer: BTreeMap<String, u64>,
}

impl ViewSummary {
    #[must_use]
    pub fn from_report(report: &ViewReport) -> Self {
        ViewSummary {
            space: report.space_name.clone(),
            included: report.included,
            excluded_by_field: report
                .excluded_by_field
                .iter()
                .map(|(k, v)| ((*k).to_owned(), *v))
                .collect(),
            excluded_by_layer: report.excluded_by_layer.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnresolvedXrefRow {
    pub name: String,
    pub path: String,
    pub resolved_path: Option<String>,
    pub path_refusal: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct XrefSummary {
    pub unresolved: Vec<UnresolvedXrefRow>,
    pub resolved: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unattached: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
}

impl XrefSummary {
    #[must_use]
    pub fn from_report(report: &XrefReport) -> Self {
        let mut resolved = report.resolved.clone();
        resolved.sort();
        XrefSummary {
            unresolved: report
                .unresolved
                .iter()
                .map(|x| UnresolvedXrefRow {
                    name: x.name.clone(),
                    path: x.path.clone(),
                    resolved_path: x
                        .resolved_path
                        .as_ref()
                        .map(|p| p.to_string_lossy().into_owned()),
                    path_refusal: x.path_refusal.map(|r| format!("{r:?}")),
                })
                .collect(),
            resolved,
            unattached: Vec::new(),
            notes: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct BoundsSplit {
    pub exact: u64,
    pub hull_upper_bound: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapabilitySummary {
    pub profile: String,
    pub policy: String,
    pub exact_only: bool,
    pub allowed: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PdfSummary {
    pub page: u64,
    pub images: u64,
    pub rasters: u64,
    #[serde(default)]
    pub images_baked: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub images_not_baked_reason: Option<String>,
    pub images_refused: BTreeMap<String, u64>,
    pub image_notes: BTreeMap<String, u64>,
    pub fills: BTreeMap<String, u64>,
    pub text_omitted: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration: Option<PdfCalibrationSummary>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PdfCalibrationSummary {
    pub viewports: u64,
    #[serde(default)]
    pub lgidicts: u64,
    pub viewport: Option<u64>,
    pub scale: String,
    pub georeference: Option<String>,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ComponentsSummary {
    pub streams: Vec<String>,
    pub dropped: BTreeMap<String, u64>,
    pub colours_ignored: u64,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub annotations: BTreeMap<String, u64>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub texts: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub fills: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct RegionsSummary {
    pub rooms: u64,
    pub corridors: u64,
    pub gaps_closed: u64,
    pub unlabelled: u64,
    pub labelled: u64,
    pub written: u64,
    pub dropped: BTreeMap<String, u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refused: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wall_source: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SheetSummary {
    pub layout: String,
    pub frame: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub position: Option<String>,
    pub unit: String,
    pub unit_source: String,
    #[serde(rename = "box", default, skip_serializing_if = "Option::is_none")]
    pub sheet_box: Option<[String; 4]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plot: Option<SheetPlotSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<String>,
    pub calibration: String,
    pub widths_dropped: bool,
    pub viewports: Vec<SheetViewport>,
    pub clip: BTreeMap<String, u64>,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SheetViewport {
    pub handle: u64,
    pub id: i16,
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<String>,
    #[serde(rename = "box", default, skip_serializing_if = "Option::is_none")]
    pub paper_box: Option<[String; 4]>,
    pub entities: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub border: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SheetPlotSummary {
    pub paper_size: String,
    pub paper_width: String,
    pub paper_height: String,
    pub paper_units: i16,
    pub rotation: i16,
    pub plot_type: i16,
    pub scale_numerator: String,
    pub scale_denominator: String,
    pub style_sheet: String,
    pub print_lineweights: bool,
    pub scale_lineweights: bool,
    pub plot_plot_styles: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdentitySummary {
    pub lineage: String,
    pub ordinal: u32,
    pub carried: u64,
    pub changed: u64,
    pub retired: u64,
    pub allocated: u64,
    pub weak: u64,
    pub successors: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RowsDropped {
    pub entities: u64,
    pub diagnostics: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConversionReport {
    pub schema_version: u32,
    pub totals: Totals,
    pub view: ViewSummary,
    pub xrefs: XrefSummary,
    pub bounds: BoundsSplit,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capabilities: Option<CapabilitySummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub georeference: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub diagnostics: Vec<super::diagnostics::Diagnostic>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub components: Option<ComponentsSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub regions: Option<RegionsSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pdf: Option<PdfSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sheet: Option<SheetSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identity: Option<IdentitySummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rows_dropped: Option<RowsDropped>,
    pub entities: Vec<EntityRow>,
}

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ReportError {
    #[error("{rows} rows for {encountered} entities encountered")]
    CountMismatch { rows: u64, encountered: u64 },
    #[error("entity {0} has two rows")]
    DuplicateId(u64),
    #[error("entity {0} has a fidelity class that disagrees with its reason or policy field")]
    Inconsistent(u64),
    #[error("entity {id} names the unknown fidelity class {class:?}")]
    UnknownClass { id: u64, class: String },
    #[error("the JSON is not a version {SCHEMA_VERSION} conversion report")]
    Schema(#[source] Option<serde_json::Error>),
    #[error("serialising the report failed")]
    Json(#[source] serde_json::Error),
}

#[derive(Debug, Default)]
pub struct ReportBuilder {
    rows: Vec<SlimRow>,
    names: Vec<String>,
    named: BTreeMap<String, u32>,
    counting: bool,
    counted: u64,
}

const NO_NAME: u32 = u32::MAX;

#[derive(Debug)]
struct SlimRow {
    id: u64,
    source_handle: Option<u64>,
    viewport: Option<u64>,
    source_class: u32,
    semantic_type: u32,
    fidelity: u32,
    reason: u32,
    policy_field: u32,
    warnings: Option<Box<[String]>>,
}

impl ReportBuilder {
    fn name(&mut self, s: &str) -> u32 {
        if let Some(&i) = self.named.get(s) {
            return i;
        }
        let i = u32::try_from(self.names.len()).unwrap_or(NO_NAME - 1);
        self.names.push(s.to_owned());
        self.named.insert(s.to_owned(), i);
        i
    }

    fn name_of(&mut self, s: Option<&String>) -> u32 {
        s.map_or(NO_NAME, |s| self.name(s))
    }

    fn text(&self, i: u32) -> Option<String> {
        (i != NO_NAME).then(|| self.names[i as usize].clone())
    }

    fn expand(&self, r: SlimRow) -> EntityRow {
        EntityRow {
            id: r.id,
            source_class: self.names[r.source_class as usize].clone(),
            source_handle: r.source_handle,
            semantic_type: self.text(r.semantic_type),
            fidelity: self.names[r.fidelity as usize].clone(),
            reason: self.text(r.reason),
            policy_field: self.text(r.policy_field),
            warnings: r.warnings.map_or_else(Vec::new, Vec::from),
            viewport: r.viewport,
        }
    }

    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn counting() -> Self {
        Self {
            counting: true,
            ..Self::default()
        }
    }

    pub fn push(&mut self, row: EntityRow) {
        if self.counting {
            self.counted += 1;
        } else {
            let slim = SlimRow {
                id: row.id,
                source_handle: row.source_handle,
                viewport: row.viewport,
                source_class: self.name(&row.source_class),
                semantic_type: self.name_of(row.semantic_type.as_ref()),
                fidelity: self.name(&row.fidelity),
                reason: self.name_of(row.reason.as_ref()),
                policy_field: self.name_of(row.policy_field.as_ref()),
                warnings: (!row.warnings.is_empty()).then(|| row.warnings.into_boxed_slice()),
            };
            self.rows.push(slim);
        }
    }

    pub fn refuse(&mut self, id: EntityId, classification: &Classification, warning: String) {
        if let Some(at) = self.rows.iter().position(|r| r.id == id.get()) {
            let fidelity = self.name(classification.class().tag());
            let reason = classification
                .reason()
                .map_or(NO_NAME, |c| self.name(c.code()));
            let r = &mut self.rows[at];
            r.fidelity = fidelity;
            r.reason = reason;
            r.semantic_type = NO_NAME;
            let mut warnings = r.warnings.take().map_or_else(Vec::new, Vec::from);
            warnings.push(warning);
            r.warnings = Some(warnings.into_boxed_slice());
        }
    }

    pub fn finish(
        mut self,
        encountered: u64,
        view: ViewSummary,
        xrefs: XrefSummary,
        bounds: BoundsSplit,
    ) -> Result<ConversionReport, ReportError> {
        let rows = if self.counting {
            self.counted
        } else {
            self.rows.len() as u64
        };
        if rows != encountered {
            return Err(ReportError::CountMismatch { rows, encountered });
        }
        self.rows.sort_by_key(|r| r.id);
        let slim = std::mem::take(&mut self.rows);
        let entities: Vec<EntityRow> = slim.into_iter().map(|r| self.expand(r)).collect();
        let mut seen = BTreeSet::new();
        let mut totals = Totals {
            encountered,
            by_fidelity: FidelityClass::ALL
                .iter()
                .map(|c| (c.tag().to_owned(), 0))
                .collect(),
            by_source_class: BTreeMap::new(),
            by_semantic_type: BTreeMap::new(),
        };
        for r in &entities {
            if !seen.insert(r.id) {
                return Err(ReportError::DuplicateId(r.id));
            }
            let class = FidelityClass::ALL
                .into_iter()
                .find(|c| c.tag() == r.fidelity)
                .ok_or_else(|| ReportError::UnknownClass {
                    id: r.id,
                    class: r.fidelity.clone(),
                })?;
            let refusing = matches!(
                class,
                FidelityClass::RequiresPVecCapability
                    | FidelityClass::RequiresExtension
                    | FidelityClass::Unsupported
            );
            let consistent = r.reason.is_some() == refusing
                && r.policy_field.is_some() == (class == FidelityClass::IgnoredByPolicy)
                && match class {
                    FidelityClass::SupportedExact | FidelityClass::SupportedEquivalent => {
                        r.semantic_type.is_some()
                    }
                    FidelityClass::RequiresExtension => true,
                    _ => r.semantic_type.is_none(),
                };
            if !consistent {
                return Err(ReportError::Inconsistent(r.id));
            }
            *totals.by_fidelity.entry(r.fidelity.clone()).or_default() += 1;
            *totals
                .by_source_class
                .entry(r.source_class.clone())
                .or_default() += 1;
            if let Some(t) = &r.semantic_type {
                *totals.by_semantic_type.entry(t.clone()).or_default() += 1;
            }
        }
        Ok(ConversionReport {
            schema_version: SCHEMA_VERSION,
            totals,
            view,
            xrefs,
            bounds,
            capabilities: None,
            georeference: None,
            diagnostics: Vec::new(),
            components: None,
            regions: None,
            pdf: None,
            sheet: None,
            identity: None,
            rows_dropped: None,
            entities,
        })
    }
}

impl ConversionReport {
    pub fn to_json_string(&self) -> Result<String, ReportError> {
        serde_json::to_string_pretty(self).map_err(ReportError::Json)
    }

    pub fn write_json(&self, out: &mut dyn std::io::Write) -> Result<(), ReportError> {
        serde_json::to_writer_pretty(out, self).map_err(ReportError::Json)
    }

    pub fn from_json_slice(bytes: &[u8]) -> Result<Self, ReportError> {
        let report: ConversionReport =
            serde_json::from_slice(bytes).map_err(|e| ReportError::Schema(Some(e)))?;
        if report.schema_version == SCHEMA_VERSION {
            Ok(report)
        } else {
            Err(ReportError::Schema(None))
        }
    }
}
