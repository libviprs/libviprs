use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use thiserror::Error;

use crate::CancelToken;
use crate::cad::CadSource;
use crate::observe::{EngineEvent, EngineObserver};
use crate::pvec::fidelity::{Classification, FidelityReport, ReasonCode, Tally, TallyError};
use crate::pvec::fill_policy::FillReport;
use crate::pvec::identity::{SCHEME_PDF_CONTENT, pdf_entity_key};
use crate::pvec::mapping::{kind_of, row_for};
use crate::pvec::ordering::EntityId;
use crate::pvec::pdf_bezier::{PdfNormalizedEntity, normalize_page};
use crate::pvec::pdf_image::{PdfImageNote, PdfImageOptions, PdfImageReport, bake_page_images};
use crate::pvec::pdf_vector::{
    PdfFillRule, PdfMeasure, PdfPathSegment, PdfVectorError, PdfVectorLimits, PdfVectorPage,
    extract_page_paths_from_bytes,
};
use crate::pvec::publish::{PublishError, publish};
use crate::pvec::report::{
    BoundsSplit, ConversionReport, EntityRow, PdfCalibrationSummary, PdfSummary, ReportBuilder,
    ReportError, ViewSummary, XrefSummary,
};
use crate::pvec::units::SourceUnit;
use crate::pvec::writer::{
    KeyedInput, WriteConfig, WriteError, identity_summary, open_geometry, open_geometry_keyed,
};
use crate::raster_pvec::container::RasterWriteError;

use super::calibration::{
    Calibration, ControlPoint, CrsDefinition, CrsKind, DefinitionFormat, Georeference,
    GeoreferenceMethod, ScaleClaim, ScaleProvenance,
};

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum PdfConvertError {
    #[error("the PDF could not be read")]
    Read(#[source] std::io::Error),
    #[error("the page could not be extracted")]
    Open(#[source] PdfVectorError),
    #[error("the page has no vector path to write, and a PVec artifact needs one entity")]
    NoGeometry,
    #[error("the artifact could not be written")]
    Write(#[source] WriteError),
    #[error("the raster blocks could not be written")]
    Rasters(#[source] RasterWriteError),
    #[error("the class counts do not add up")]
    Tally(#[source] TallyError),
    #[error("the report could not be built")]
    Report(#[source] ReportError),
    #[error("the artifact could not be published")]
    Publish(#[source] PublishError),
    #[error("cancelled")]
    Cancelled,
}

#[derive(Debug)]
pub struct PdfConversionOutput {
    pub artifact: PathBuf,
    pub report: ConversionReport,
    pub fidelity: FidelityReport,
    pub written: u64,
    pub rasters: u64,
    pub images: PdfImageReport,
    pub fills: FillReport,
    pub calibration: Calibration,
    pub id_map: Option<Vec<u8>>,
}

pub struct PdfConversion<'a> {
    source: CadSource<'a>,
    dest: &'a Path,
    page: usize,
    limits: PdfVectorLimits,
    images: PdfImageOptions,
    cancel: CancelToken,
    observer: Option<Arc<dyn EngineObserver>>,
    revision: Option<pvec_facade::unstable::SourceRevision>,
    identity: Option<Option<(Vec<u8>, Vec<u8>)>>,
    identity_embed: bool,
    id_map_out: Option<PathBuf>,
}

impl<'a> PdfConversion<'a> {
    #[must_use]
    pub fn new(source: CadSource<'a>, dest: &'a Path) -> Self {
        Self {
            source,
            dest,
            page: 1,
            limits: PdfVectorLimits::default(),
            images: PdfImageOptions::default(),
            cancel: CancelToken::new(),
            observer: None,
            revision: None,
            identity: None,
            identity_embed: false,
            id_map_out: None,
        }
    }

    #[must_use]
    pub fn identity(mut self, previous: Option<(Vec<u8>, Vec<u8>)>) -> Self {
        if self.revision.is_none() {
            self.revision = Some(pvec_facade::unstable::SourceRevision::new(
                [0; 32],
                0,
                [0; 32],
                0,
                String::new(),
            ));
        }
        self.identity = Some(previous);
        self
    }

    pub fn identity_options(
        mut self,
        options: super::IdentityOptions<'_>,
    ) -> std::io::Result<Self> {
        let previous = options.load_previous()?;
        self = self.identity(previous);
        self.identity_embed = options.embed;
        self.id_map_out = options.id_map_out.map(Path::to_path_buf);
        Ok(self)
    }

    #[must_use]
    pub fn source_revision(mut self, label: impl Into<String>) -> Self {
        self.revision = Some(pvec_facade::unstable::SourceRevision::new(
            [0; 32],
            0,
            [0; 32],
            0,
            label.into(),
        ));
        self
    }

    #[must_use]
    pub fn page(mut self, page: usize) -> Self {
        self.page = page;
        self
    }

    #[must_use]
    pub fn limits(mut self, limits: PdfVectorLimits) -> Self {
        self.limits = limits;
        self
    }

    #[must_use]
    pub fn image_options(mut self, options: PdfImageOptions) -> Self {
        self.images = options;
        self
    }

    #[must_use]
    pub fn cancel(mut self, cancel: CancelToken) -> Self {
        self.cancel = cancel;
        self
    }

    #[must_use]
    pub fn observer(mut self, observer: Arc<dyn EngineObserver>) -> Self {
        self.observer = Some(observer);
        self
    }

    pub fn convert(self) -> Result<PdfConversionOutput, PdfConvertError> {
        fn calibrate(page: &PdfVectorPage) -> (Calibration, PdfCalibrationSummary) {
            let mut notes = Vec::new();
            let mut note = |key: &str| notes.push(key.to_owned());
            let user_unit = if (1.0 / 1_048_576.0..=1_048_576.0).contains(&page.user_unit) {
                page.user_unit
            } else {
                note("user-unit-ignored");
                1.0
            };
            let paper = user_unit * 0.0254 / 72.0;
            let declared = ScaleClaim {
                metres_per_source_unit: paper,
                provenance: ScaleProvenance::DeclaredUnit,
                uncertainty: None,
                note: String::new(),
            };
            let area = |b: &[f64; 4]| (b[2] - b[0]) * (b[3] - b[1]);
            let covers = |b: &[f64; 4]| {
                b[0] <= 0.5 && b[1] <= 0.5 && b[2] >= page.width - 0.5 && b[3] >= page.height - 0.5
            };
            let measured = || {
                page.viewports
                    .iter()
                    .enumerate()
                    .filter_map(|(n, v)| Some((n, &v.bbox, v.measure.as_ref()?)))
            };
            let chosen = measured().rfind(|(_, b, _)| covers(b)).or_else(|| {
                measured().fold(None, |best, c| match best {
                    Some(b) if area(b.1) >= area(c.1) => Some(b),
                    _ => Some(c),
                })
            });
            let (mut scale, mut georeference) = (None, None);
            match chosen.map(|c| c.2) {
                None => {}
                Some(PdfMeasure::Rl { ratio, x, y }) => {
                    let metres = |label: &str| -> Option<f64> {
                        Some(match label.trim().to_ascii_lowercase().as_str() {
                            "m" | "meter" | "meters" | "metre" | "metres" => 1.0,
                            "km" => 1000.0,
                            "cm" => 0.01,
                            "mm" => 0.001,
                            "in" | "inch" | "inches" | "\"" => 0.0254,
                            "ft" | "foot" | "feet" | "'" => 0.3048,
                            "yd" | "yard" | "yards" => 0.9144,
                            "mi" | "mile" | "miles" => 1609.344,
                            _ => return None,
                        })
                    };
                    let factor = |f: &crate::pvec::pdf_vector::PdfNumberFormat| {
                        metres(&f.unit).map(|m| f.factor * m)
                    };
                    match x.as_ref().and_then(factor) {
                        None => note("rl-unit-unknown"),
                        Some(fx)
                            if y.as_ref()
                                .and_then(factor)
                                .is_some_and(|fy| (fx - fy).abs() > 1e-9 * fx.abs()) =>
                        {
                            note("rl-anisotropic");
                        }
                        Some(fx) if !(fx.is_finite() && fx > 0.0) => note("rl-refused"),
                        Some(fx) => {
                            let r = fx / paper;
                            let (mut h0, mut h1, mut k0, mut k1) = (0u64, 1u64, 1u64, 0u64);
                            let mut rest = r;
                            let mut best = None;
                            while rest.is_finite() && rest < 4.3e9 {
                                let a = rest.floor() as u64;
                                let (Some(h), Some(k)) = (
                                    a.checked_mul(h1).and_then(|v| v.checked_add(h0)),
                                    a.checked_mul(k1).and_then(|v| v.checked_add(k0)),
                                ) else {
                                    break;
                                };
                                if h > u64::from(u32::MAX) || k > u64::from(u32::MAX) {
                                    break;
                                }
                                (h0, h1, k0, k1) = (h1, h, k1, k);
                                best = Some((h, k));
                                if (h as f64 / k as f64 - r).abs() <= 1e-6 * r || rest == a as f64 {
                                    break;
                                }
                                rest = 1.0 / (rest - a as f64);
                            }
                            let text: String = ratio
                                .chars()
                                .filter(|c| {
                                    !c.is_control()
                                        && !matches!(
                                            c,
                                            '\u{2028}'
                                                | '\u{2029}'
                                                | '\u{202a}'..='\u{202e}'
                                                | '\u{2066}'..='\u{2069}'
                                        )
                                })
                                .scan(0, |len, c| {
                                    *len += c.len_utf8();
                                    (*len <= 255).then_some(c)
                                })
                                .collect();
                            let claim =
                                best.filter(|&(h, k)| h > 0 && k > 0).map(|(world, sheet)| {
                                    ScaleClaim {
                                        metres_per_source_unit: fx,
                                        provenance: ScaleProvenance::PlanScale {
                                            numerator: sheet as u32,
                                            denominator: world as u32,
                                            paper_metres_per_unit: paper,
                                        },
                                        uncertainty: None,
                                        note: text,
                                    }
                                });
                            match claim
                                .filter(|c| Calibration::new(Some(c.clone()), None, None).is_ok())
                            {
                                Some(c) => scale = Some(c),
                                None => note("rl-refused"),
                            }
                        }
                    }
                }
                Some(PdfMeasure::Geo {
                    local,
                    geographic,
                    gcs,
                }) => {
                    let wkt = |text: &str| CrsDefinition {
                        format: DefinitionFormat::Wkt1,
                        text: text.to_owned(),
                    };
                    let base = |text: &str| -> Option<String> {
                        let start = ["GEOGCS[", "BASEGEOGCRS["]
                            .iter()
                            .find_map(|k| text.find(k))?;
                        let mut depth = 0usize;
                        for (i, c) in text[start..].char_indices() {
                            match c {
                                '[' => depth += 1,
                                ']' => {
                                    depth -= 1;
                                    if depth == 0 {
                                        return Some(text[start..=start + i].to_owned());
                                    }
                                }
                                _ => {}
                            }
                        }
                        None
                    };
                    let crs = if gcs.projected {
                        match gcs.wkt.as_deref().and_then(base) {
                            Some(b) => Some((None, Some(wkt(&b)))),
                            None => {
                                note("geo-projected-without-definition");
                                None
                            }
                        }
                    } else if gcs.epsg.is_none() && gcs.wkt.is_none() {
                        note("geo-no-crs");
                        None
                    } else {
                        Some((
                            gcs.epsg.map(|e| format!("EPSG:{e}")),
                            gcs.wkt.as_deref().map(wkt),
                        ))
                    };
                    if let Some((crs_id, definition)) = crs {
                        let control_points: Vec<ControlPoint> = local
                            .iter()
                            .zip(geographic)
                            .map(|(s, g)| ControlPoint {
                                source: *s,
                                world: [g[1], g[0]],
                            })
                            .collect();
                        let fitted = Georeference::fit(&control_points).ok().map(
                            |(affine, residual_max)| Georeference {
                                affine,
                                crs_kind: CrsKind::Geographic,
                                method: GeoreferenceMethod::Fitted,
                                crs_id,
                                definition,
                                control_points,
                                residual_max,
                            },
                        );
                        match fitted
                            .filter(|g| Calibration::new(None, Some(g.clone()), None).is_ok())
                        {
                            Some(g) => georeference = Some(g),
                            None => note("geo-refused"),
                        }
                    }
                }
                Some(_) => note("measure-unread"),
            }
            match (&georeference, page.lgidicts.first()) {
                (_, None) => {}
                (Some(_), Some(_)) => note("lgidict-ignored"),
                (None, Some(l)) => {
                    if page.lgidicts.len() > 1 {
                        note("lgidict-first-of-several");
                    }
                    let code = match (
                        l.projection_type.trim(),
                        l.datum.as_deref().map(str::trim),
                        l.zone,
                        l.hemisphere.as_deref().map(str::trim),
                    ) {
                        ("UT", Some("WGE" | "WE"), Some(z @ 1..=60), Some("N")) => Some(32600 + z),
                        ("UT", Some("WGE" | "WE"), Some(z @ 1..=60), Some("S")) => Some(32700 + z),
                        _ => None,
                    };
                    let declared = code.map(|code| Georeference {
                        affine: l.affine,
                        crs_kind: CrsKind::Projected,
                        method: GeoreferenceMethod::Declared,
                        crs_id: Some(format!("EPSG:{code}")),
                        definition: None,
                        control_points: Vec::new(),
                        residual_max: 0.0,
                    });
                    match declared {
                        None => note("lgidict-not-mapped"),
                        Some(g) if Calibration::new(None, Some(g.clone()), None).is_ok() => {
                            georeference = Some(g);
                        }
                        Some(_) => note("lgidict-refused"),
                    }
                }
            }
            let summary = PdfCalibrationSummary {
                viewports: page.viewports.len() as u64,
                lgidicts: page.lgidicts.len() as u64,
                viewport: chosen.map(|c| c.0 as u64),
                scale: if scale.is_some() {
                    "plan-scale"
                } else {
                    "declared-unit"
                }
                .to_owned(),
                georeference: georeference
                    .as_ref()
                    .map(|g| g.crs_id.clone().unwrap_or_else(|| "definition".to_owned())),
                notes,
            };
            let calibration = Calibration::new(Some(scale.unwrap_or(declared)), georeference, None)
                .expect("a scale and a georeference that were each accepted make a calibration");
            (calibration, summary)
        }

        let tell = |event: EngineEvent| {
            if let Some(o) = &self.observer {
                o.on_event(event);
            }
        };
        let checked = || {
            if self.cancel.is_cancelled() {
                Err(PdfConvertError::Cancelled)
            } else {
                Ok(())
            }
        };
        checked()?;
        let mut revision = self.revision.clone();
        let bytes: Cow<'_, [u8]> = match revision.as_mut() {
            Some(r) => super::read_revision(self.source, 3, r).map_err(PdfConvertError::Read)?,
            None => match self.source {
                CadSource::Path(p) => Cow::Owned(std::fs::read(p).map_err(PdfConvertError::Read)?),
                CadSource::Bytes(b) => Cow::Borrowed(b),
            },
        };
        let page = extract_page_paths_from_bytes(&bytes, self.page, &self.limits)
            .map_err(PdfConvertError::Open)?;
        drop(bytes);
        let (calibration, calibration_summary) = calibrate(&page);
        tell(EngineEvent::ConversionSourceOpened {
            provider: "pdf".to_owned(),
        });
        checked()?;
        let bake = bake_page_images(&page, &self.images);
        checked()?;

        let normalized = normalize_page(&page);
        let (mut stored, mut other) = (Vec::new(), Vec::new());
        for e in normalized.iter().flat_map(|p| &p.entities) {
            if e.geometry.geometry().is_some() {
                stored.push(e);
            } else {
                other.push(e);
            }
        }
        let mut paints: Vec<(Vec<u8>, u32)> = Vec::new();
        for (path, drawn) in normalized.iter().zip(&page.entities) {
            let mut paint = vec![
                match drawn.paint.fill {
                    None => 0,
                    Some(PdfFillRule::NonZero) => 1,
                    Some(PdfFillRule::EvenOdd) => 2,
                },
                u8::from(drawn.paint.stroke),
                u8::from(drawn.paint.close),
                match drawn.clip {
                    None => 0,
                    Some(PdfFillRule::NonZero) => 1,
                    Some(PdfFillRule::EvenOdd) => 2,
                },
                drawn.fill_alpha,
                drawn.stroke_alpha,
                u8::from(drawn.fill_pattern.is_some()),
                u8::from(drawn.soft_masked),
                u8::from(drawn.text_clipped),
            ];
            paint.extend_from_slice(&drawn.fill_colour);
            paint.extend_from_slice(&drawn.stroke_colour);
            paint.extend_from_slice(
                &drawn
                    .stroke_params
                    .width
                    .unwrap_or(f64::NAN)
                    .to_bits()
                    .to_le_bytes(),
            );
            if let Some(dash) = &drawn.stroke_params.dash {
                paint.extend_from_slice(&dash.phase.to_bits().to_le_bytes());
                for length in &dash.array {
                    paint.extend_from_slice(&length.to_bits().to_le_bytes());
                }
            }
            for clip in &drawn.active_clips {
                let Some(clip) = page
                    .entities
                    .iter()
                    .find(|e| e.provenance.sequence == *clip && e.clip.is_some())
                else {
                    continue;
                };
                paint.push(0xC0);
                paint.push(u8::from(clip.clip == Some(PdfFillRule::EvenOdd)));
                for segment in &clip.segments {
                    match segment {
                        PdfPathSegment::MoveTo(p) => {
                            paint.push(1);
                            paint.extend(p.iter().flat_map(|v| v.to_bits().to_le_bytes()));
                        }
                        PdfPathSegment::LineTo(p) => {
                            paint.push(2);
                            paint.extend(p.iter().flat_map(|v| v.to_bits().to_le_bytes()));
                        }
                        PdfPathSegment::CurveTo { c1, c2, end } => {
                            paint.push(3);
                            paint.extend(
                                [c1, c2, end]
                                    .into_iter()
                                    .flatten()
                                    .flat_map(|v| v.to_bits().to_le_bytes()),
                            );
                        }
                        PdfPathSegment::Close => paint.push(4),
                    }
                }
            }
            for group in &drawn.oc_groups {
                paint.push(0xD0);
                paint.extend_from_slice(&(group.len() as u64).to_le_bytes());
                paint.extend_from_slice(group.as_bytes());
            }
            for form in page
                .form_clips
                .iter()
                .filter(|f| (f.first_sequence..f.end_sequence).contains(&drawn.provenance.sequence))
            {
                paint.push(0xE0);
                paint.extend(
                    form.corners
                        .iter()
                        .flatten()
                        .flat_map(|v| v.to_bits().to_le_bytes()),
                );
            }
            for (part, e) in path.entities.iter().enumerate() {
                if e.geometry.geometry().is_some() {
                    paints.push((paint.clone(), part as u32));
                }
            }
        }
        let config = WriteConfig {
            unit: SourceUnit::Meters,
            leaves: None,
            producer_version: None,
        };
        let items = stored
            .iter()
            .enumerate()
            .map(|(n, e)| (EntityId::at(n as u64), &e.geometry));
        let area = [0.0, 0.0, page.width, page.height];
        let seed = revision.as_ref().map_or([0u8; 32], |r| r.source_digest);
        let id_keys: BTreeMap<EntityId, Vec<u8>> = {
            let mut seen: BTreeMap<Vec<u8>, u32> = BTreeMap::new();
            stored
                .iter()
                .enumerate()
                .filter_map(|(n, e)| {
                    let curve = e.geometry.geometry()?;
                    let (paint, part) = &paints[n];
                    let base = pdf_entity_key(self.page as u32, curve, paint, *part, 0).bytes;
                    let twin = seen.entry(base).or_insert(0);
                    let key = pdf_entity_key(self.page as u32, curve, paint, *part, *twin).bytes;
                    *twin += 1;
                    Some((EntityId::at(n as u64), key))
                })
                .collect()
        };
        let twin_of = |key: &Vec<u8>| {
            u32::from_le_bytes(key[key.len() - 4..].try_into().expect("four bytes"))
        };
        let weak_twins = id_keys.values().filter(|k| twin_of(k) >= 1).count() as u64
            + id_keys.values().filter(|k| twin_of(k) == 1).count() as u64;
        let opened = match &self.identity {
            Some(previous) => open_geometry_keyed(
                &config,
                items,
                Some(area),
                &KeyedInput {
                    scheme: SCHEME_PDF_CONTENT,
                    keys: &id_keys,
                    seed: &seed,
                    previous: previous.as_ref().map(|(b, m)| (b.as_slice(), m.as_slice())),
                    embed: self.identity_embed,
                },
                None,
                &self.cancel,
                &mut |_, _| {},
            ),
            None => open_geometry(
                &config,
                items,
                Vec::new(),
                Some(area),
                None,
                &self.cancel,
                &mut |_, _| {},
            ),
        };
        let mut open = opened.map_err(|e| match e {
            WriteError::NoGeometry | WriteError::AllRefused(_) => PdfConvertError::NoGeometry,
            WriteError::Cancelled => PdfConvertError::Cancelled,
            other => PdfConvertError::Write(other),
        })?;
        checked()?;
        let rasters = open
            .rasters(bake.written.iter().map(|b| &b.pyramid))
            .map_err(PdfConvertError::Rasters)? as u64;
        open.calibration(&calibration)
            .map_err(PdfConvertError::Write)?;
        if let Some(mut r) = revision {
            let text = format!(
                "page={}\nlimits={:?}\nimages={:?}\n",
                self.page, self.limits, self.images
            );
            r.producer_params = <sha2::Sha256 as sha2::Digest>::digest(text.as_bytes()).into();
            open.source_revision(&r).map_err(PdfConvertError::Write)?;
        }
        let (artifact, id_map) = if self.identity.is_some() {
            let (artifact, map) = open.finish_keyed().map_err(PdfConvertError::Write)?;
            (artifact, Some(map))
        } else {
            (open.finish().map_err(PdfConvertError::Write)?, None)
        };
        tell(EngineEvent::ConversionArtifactWritten {
            entities: artifact.written,
            bytes: artifact.bytes.len() as u64,
        });

        let (mut rows, mut tally) = (ReportBuilder::new(), Tally::new());
        let row = |id: u64, e: &PdfNormalizedEntity| EntityRow {
            id,
            source_class: e.classification.source_class().to_owned(),
            source_handle: None,
            semantic_type: kind_of(&e.geometry).map(|k| row_for(k).pvec_type.to_owned()),
            fidelity: e.classification.class().tag().to_owned(),
            reason: e.classification.reason().map(|r| r.code().to_owned()),
            policy_field: e.classification.policy_field().map(str::to_owned),
            warnings: Vec::new(),
            viewport: None,
        };
        for (n, e) in stored.iter().chain(&other).enumerate() {
            tally.record(&e.classification);
            rows.push(row(n as u64, e));
        }
        for (id, rule) in &artifact.refused {
            let from = &stored[id.get() as usize].classification;
            let to = Classification::refused(ReasonCode::PvecCannotStore, from.source_class());
            tally.reclassify(from, &to);
            rows.refuse(*id, &to, format!("PVec's writer refused it ({rule})"));
        }
        let written = artifact.written;
        let encountered = (stored.len() + other.len()) as u64;
        let fidelity = tally.finish(encountered).map_err(PdfConvertError::Tally)?;
        let mut fills = FillReport::new();
        fills.count_pdf_page(&page);
        let mut report = rows
            .finish(
                encountered,
                ViewSummary {
                    space: format!("page {}", self.page),
                    included: written,
                    ..ViewSummary::default()
                },
                XrefSummary::default(),
                BoundsSplit {
                    exact: artifact.bounds.exact_count() as u64,
                    hull_upper_bound: artifact.bounds.hull_count() as u64,
                },
            )
            .map_err(PdfConvertError::Report)?;
        let counted = |pairs: &[(PdfImageNote, u64)]| -> BTreeMap<String, u64> {
            pairs
                .iter()
                .filter(|(_, n)| *n > 0)
                .map(|(k, n)| (k.as_str().to_owned(), *n))
                .collect()
        };
        let r = &bake.report;
        report.pdf = Some(PdfSummary {
            page: self.page as u64,
            images: r.images,
            rasters,
            images_baked: r.baked(),
            images_not_baked_reason: r.not_baked.clone(),
            images_refused: r.refused.clone(),
            image_notes: counted(&[
                (PdfImageNote::ColourSpaceApproximated, r.colour_approximated),
                (PdfImageNote::BitDepthReduced, r.bit_depth_reduced),
                (PdfImageNote::ReEncodedLossy, r.re_encoded_lossy),
                (PdfImageNote::Interleaved, r.interleaved),
                (PdfImageNote::Clipped, r.clipped),
                (PdfImageNote::MaskIgnored, r.mask_ignored),
                (PdfImageNote::Bilevel, r.bilevel),
            ]),
            fills: fills
                .rows()
                .map(|f| (f.policy.reason.to_owned(), f.count))
                .collect(),
            text_omitted: page.text.omitted(),
            calibration: Some(calibration_summary),
        });
        if let (Some(Some((_, previous))), Some(map)) = (&self.identity, &id_map) {
            report.identity = Some(
                identity_summary(Some(previous), map, weak_twins, false)
                    .map_err(PdfConvertError::Write)?,
            );
        } else if let (Some(None), Some(map)) = (&self.identity, &id_map) {
            report.identity = Some(
                identity_summary(None, map, weak_twins, false).map_err(PdfConvertError::Write)?,
            );
        }
        let json = report.to_json_string().map_err(PdfConvertError::Report)?;
        publish(
            self.dest,
            &artifact.bytes,
            json.as_bytes(),
            &self.cancel,
            &mut |_| {},
        )
        .map_err(|e| match e {
            PublishError::Cancelled => PdfConvertError::Cancelled,
            other => PdfConvertError::Publish(other),
        })?;
        tell(EngineEvent::ConversionPublished);
        if let (Some(path), Some(map)) = (&self.id_map_out, &id_map) {
            std::fs::write(path, map).map_err(|e| PdfConvertError::Publish(PublishError::Io(e)))?;
        }
        Ok(PdfConversionOutput {
            artifact: self.dest.to_path_buf(),
            report,
            fidelity,
            written,
            rasters,
            images: bake.report,
            fills,
            calibration,
            id_map,
        })
    }
}
