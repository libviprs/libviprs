use pvec_container::identity::{IdMap, IdentityHeader};
pub use pvec_facade::CapabilityId;
use pvec_facade::components::Stream;
use pvec_facade::unstable::Previous;
use pvec_facade::{Bounds2, EntityId as PvecEntityId, Manifest, PvecError, PvecWriter};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, Write};
use std::path::PathBuf;

use thiserror::Error;

use super::bounds::{BoundsError, BoundsReport, bounds_inputs, curve_bounds};
use super::normalized::{NormalizeError, Normalized2DGeometry};
use super::ordering::EntityId;
use super::units::SourceUnit;
use crate::cancel::CancelToken;
#[cfg(feature = "pvec-convert")]
use crate::pvec_convert::{
    Calibration, CrsKind, DefinitionFormat, GeoreferenceMethod, ScaleProvenance,
};
#[cfg(feature = "pvec-convert")]
use pvec_facade::unstable as stored;

const REFUSED_UNSTORABLE: &str = "WRT-08";

const CANCEL_EVERY: usize = 1024;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LeafConfig {
    pub cell_capacity: u32,
    pub tier0_max_error: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WriteConfig {
    pub unit: SourceUnit,
    pub leaves: Option<LeafConfig>,
    #[doc(hidden)]
    pub producer_version: Option<&'static str>,
}

#[derive(Debug)]
pub struct GeometryArtifact {
    pub bytes: Vec<u8>,
    pub bounds: BoundsReport,
    pub written: u64,
    pub skipped: u64,
    pub source_ids: Vec<EntityId>,
    pub refused: Vec<(EntityId, String)>,
}

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum WriteError {
    #[error("PVec cannot declare the unit {0:?}")]
    UnsupportedUnit(SourceUnit),
    #[error("no entity carries geometry")]
    NoGeometry,
    #[error("PVec's writer refused every curve")]
    AllRefused(Vec<(EntityId, String)>),
    #[error("cancelled")]
    Cancelled,
    #[error("an entity's box or id could not be produced")]
    Bounds(#[source] BoundsError),
    #[error("a streamed write needs a spatial directory (WriteConfig::leaves)")]
    StreamNeedsLeaves,
    #[error("the source failed on an entity")]
    Source(#[source] NormalizeError),
    #[error("PVec's writer refused: {0}")]
    Pvec(#[source] PvecError),
    #[error("entity {0:?} has no key")]
    MissingKey(EntityId),
    #[error("the previous revision is not a PVec artifact with an identity")]
    PreviousRevision,
}

pub(crate) fn metres_per_unit(unit: SourceUnit) -> Result<f64, WriteError> {
    match unit {
        SourceUnit::Meters => Ok(1.0),
        SourceUnit::Millimeters => Ok(0.001),
        SourceUnit::Centimeters => Ok(0.01),
        SourceUnit::Kilometers => Ok(1000.0),
        SourceUnit::Inches => Ok(0.0254),
        SourceUnit::Feet => Ok(0.3048),
        other => Err(WriteError::UnsupportedUnit(other)),
    }
}

pub(crate) struct OpenArtifact {
    writer: PvecWriter,
    bounds: BoundsReport,
    written: u64,
    skipped: u64,
    pub(crate) source_ids: Vec<EntityId>,
    refused: Vec<(EntityId, String)>,
}

pub(crate) struct KeyedInput<'a> {
    pub(crate) scheme: u8,
    pub(crate) keys: &'a BTreeMap<EntityId, Vec<u8>>,
    pub(crate) seed: &'a [u8],
    pub(crate) previous: Option<(&'a [u8], &'a [u8])>,
    pub(crate) embed: bool,
}

struct KeyedWrite<'a> {
    scheme: u8,
    keys: &'a BTreeMap<EntityId, Vec<u8>>,
    seed: &'a [u8],
    previous: Option<(&'a IdentityHeader, [u8; 32], &'a [u8])>,
    embed: bool,
}

fn prepare<'a>(
    config: &WriteConfig,
    items: impl IntoIterator<Item = (EntityId, &'a Normalized2DGeometry)>,
    area: Option<[f64; 4]>,
    spill: Option<&SpillConfig>,
    keyed: Option<&KeyedWrite<'_>>,
    cancel: &CancelToken,
    on_chunk: &mut dyn FnMut(u64, u64),
) -> Result<OpenArtifact, WriteError> {
    let metres_per_unit = metres_per_unit(config.unit)?;
    let mut skipped = 0u64;
    let mut kept = Vec::new();
    for (id, geometry) in items {
        match geometry.geometry() {
            Some(curve) => kept.push((id, curve)),
            None => skipped += 1,
        }
    }
    if let Some(k) = keyed
        && let Some((id, _)) = kept.iter().find(|(id, _)| !k.keys.contains_key(id))
    {
        return Err(WriteError::MissingKey(*id));
    }
    let mut refused = Vec::new();
    let (writer, bounds, written) = loop {
        let curves = kept
            .iter()
            .enumerate()
            .map(|(n, (_, curve))| {
                let n = n as u64;
                u32::try_from(n)
                    .ok()
                    .and_then(|n| PvecEntityId::new(n).ok())
                    .map(|id| (id, *curve))
                    .ok_or(WriteError::Bounds(BoundsError::IdOutOfRange(n)))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let bounds = bounds_inputs(curves.iter().copied()).map_err(WriteError::Bounds)?;
        let Some(drawing) = bounds.drawing_bounds() else {
            refused.sort_by_key(|(id, _)| *id);
            return Err(if refused.is_empty() {
                WriteError::NoGeometry
            } else {
                WriteError::AllRefused(refused)
            });
        };
        let manifest = Manifest {
            metres_per_unit,
            bounds: Bounds2 {
                min: [
                    area.map_or(drawing.min().x, |a| a[0].min(drawing.min().x)),
                    area.map_or(drawing.min().y, |a| a[1].min(drawing.min().y)),
                ],
                max: [
                    area.map_or(drawing.max().x, |a| a[2].max(drawing.max().x)),
                    area.map_or(drawing.max().y, |a| a[3].max(drawing.max().y)),
                ],
            },
            capabilities: Vec::new(),
            producer_id: "libviprs".to_owned(),
            producer_version: config
                .producer_version
                .unwrap_or(env!("CARGO_PKG_VERSION"))
                .to_owned(),
        };
        let mut writer = match config.leaves {
            Some(l) => PvecWriter::new_indexed(manifest, l.cell_capacity, l.tier0_max_error),
            None => PvecWriter::new(manifest),
        }
        .map_err(WriteError::Pvec)?;
        if let Some(s) = spill {
            writer = writer
                .with_spill(&s.root, s.budget)
                .map_err(WriteError::Pvec)?;
        }
        if let Some(k) = keyed {
            writer
                .identity(
                    u16::from(k.scheme),
                    k.seed,
                    k.previous.map(|(header, artifact_digest, map)| Previous {
                        header,
                        artifact_digest,
                        map,
                    }),
                )
                .map_err(WriteError::Pvec)?;
            if k.embed {
                writer.identity_embed_map();
            }
        }
        let mut refused_here = Vec::new();
        let mut next = 0u32;
        for (n, (_, curve)) in curves.iter().enumerate() {
            if n % CANCEL_EVERY == 0 && cancel.is_cancelled() {
                return Err(WriteError::Cancelled);
            }
            let dense = PvecEntityId::new(next)
                .map_err(|_| WriteError::Bounds(BoundsError::IdOutOfRange(u64::from(next))))?;
            let pushed = match keyed {
                Some(k) => writer.push_keyed(dense, &k.keys[&kept[n].0], curve),
                None => writer.push(dense, curve),
            };
            match pushed {
                Ok(()) => next += 1,
                Err(PvecError::Write { rule }) if rule == REFUSED_UNSTORABLE => {
                    refused_here.push((n, rule));
                }
                Err(e) => return Err(WriteError::Pvec(e)),
            }
            if (n + 1) % CANCEL_EVERY == 0 || n + 1 == curves.len() {
                on_chunk(n as u64 + 1, 0);
                if cancel.is_cancelled() {
                    return Err(WriteError::Cancelled);
                }
            }
        }
        if !refused_here.is_empty() {
            for (n, rule) in refused_here.into_iter().rev() {
                refused.push((kept.remove(n).0, rule));
            }
            continue;
        }
        if let Some(k) = keyed
            && spill.is_none()
            && k.scheme == super::identity::SCHEME_DWG_HANDLE
            && let Some((_, _, map)) = k.previous
        {
            let live: BTreeSet<&[u8]> = kept.iter().map(|(id, _)| k.keys[id].as_slice()).collect();
            let previous = IdMap::decode(map).map_err(|_| WriteError::PreviousRevision)?;
            let firsts = successor_links(&previous, &live);
            if !firsts.is_empty() {
                let links: Vec<(&[u8], &[u8])> = firsts
                    .iter()
                    .map(|(old, new)| (*old, new.as_slice()))
                    .collect();
                writer.successors(&links).map_err(WriteError::Pvec)?;
            }
        }
        break (writer, bounds, curves.len() as u64);
    };
    refused.sort_by_key(|(id, _)| *id);
    Ok(OpenArtifact {
        writer,
        bounds,
        written,
        skipped,
        source_ids: kept.iter().map(|(id, _)| *id).collect(),
        refused,
    })
}

fn successor_links<'p>(previous: &'p IdMap, live: &BTreeSet<&[u8]>) -> Vec<(&'p [u8], Vec<u8>)> {
    let mut firsts = Vec::new();
    for (key, _) in previous.iter() {
        let Some(split) = key.len().checked_sub(4) else {
            continue;
        };
        if key[split..] == [0; 4] || live.contains(key) {
            continue;
        }
        let mut first = key.to_vec();
        first[split..].copy_from_slice(&0u32.to_le_bytes());
        if live.contains(first.as_slice()) {
            firsts.push((key, first));
        }
    }
    firsts
}

pub fn identity_summary(
    previous: Option<&[u8]>,
    map: &[u8],
    weak: u64,
    with_successors: bool,
) -> Result<super::report::IdentitySummary, WriteError> {
    let current = IdMap::decode(map).map_err(|_| WriteError::PreviousRevision)?;
    let before = previous
        .map(IdMap::decode)
        .transpose()
        .map_err(|_| WriteError::PreviousRevision)?;
    let live: BTreeSet<&[u8]> = current.iter().map(|(key, _)| key).collect();
    let (mut carried, mut changed) = (0u64, 0u64);
    for (key, record) in current.iter() {
        if before.as_ref().is_some_and(|b| b.get(key).is_some()) {
            carried += 1;
            changed += u64::from(record.changed_at == current.ordinal);
        }
    }
    let (retired, successors) = before.as_ref().map_or((0, 0), |b| {
        let gone = b.iter().filter(|(key, _)| !live.contains(key)).count() as u64;
        let links = if with_successors {
            successor_links(b, &live).len() as u64
        } else {
            0
        };
        (gone, links)
    });
    Ok(super::report::IdentitySummary {
        lineage: current.lineage.iter().map(|b| format!("{b:02x}")).collect(),
        ordinal: current.ordinal,
        carried,
        changed,
        retired,
        allocated: current.len() as u64 - carried,
        weak,
        successors,
    })
}

pub fn write_geometry<'a>(
    config: &WriteConfig,
    items: impl IntoIterator<Item = (EntityId, &'a Normalized2DGeometry)>,
    streams: Vec<Stream>,
    cancel: &CancelToken,
    on_chunk: &mut dyn FnMut(u64, u64),
) -> Result<GeometryArtifact, WriteError> {
    open_geometry(config, items, streams, None, None, cancel, on_chunk)?.finish()
}

pub(crate) fn open_geometry<'a>(
    config: &WriteConfig,
    items: impl IntoIterator<Item = (EntityId, &'a Normalized2DGeometry)>,
    streams: Vec<Stream>,
    area: Option<[f64; 4]>,
    spill: Option<&SpillConfig>,
    cancel: &CancelToken,
    on_chunk: &mut dyn FnMut(u64, u64),
) -> Result<OpenArtifact, WriteError> {
    let mut open = prepare(config, items, area, spill, None, cancel, on_chunk)?;
    open.components(streams, cancel)?;
    Ok(open)
}

pub fn write_geometry_keyed<'a>(
    config: &WriteConfig,
    items: impl IntoIterator<Item = (EntityId, &'a Normalized2DGeometry)>,
    keys: &BTreeMap<EntityId, Vec<u8>>,
    seed: &[u8],
    previous: Option<(&[u8], &[u8])>,
    cancel: &CancelToken,
    on_chunk: &mut dyn FnMut(u64, u64),
) -> Result<(GeometryArtifact, Vec<u8>), WriteError> {
    open_geometry_keyed(
        config,
        items,
        None,
        &KeyedInput {
            scheme: super::identity::SCHEME_DWG_HANDLE,
            keys,
            seed,
            previous,
            embed: false,
        },
        None,
        cancel,
        on_chunk,
    )?
    .finish_keyed()
}

pub(crate) fn open_geometry_keyed<'a>(
    config: &WriteConfig,
    items: impl IntoIterator<Item = (EntityId, &'a Normalized2DGeometry)>,
    area: Option<[f64; 4]>,
    input: &KeyedInput<'_>,
    spill: Option<&SpillConfig>,
    cancel: &CancelToken,
    on_chunk: &mut dyn FnMut(u64, u64),
) -> Result<OpenArtifact, WriteError> {
    let parent = match input.previous {
        Some((bytes, map)) => {
            let reader = pvec_facade::PvecReader::open(bytes.to_vec())
                .map_err(|_| WriteError::PreviousRevision)?;
            let header = reader
                .identity()
                .map_err(|_| WriteError::PreviousRevision)?
                .ok_or(WriteError::PreviousRevision)?;
            let digest = reader
                .descriptor()
                .map_err(|_| WriteError::PreviousRevision)?
                .artifact_digest
                .ok_or(WriteError::PreviousRevision)?;
            Some((header, digest, map))
        }
        None => None,
    };
    let keyed = KeyedWrite {
        scheme: input.scheme,
        keys: input.keys,
        seed: input.seed,
        previous: parent.as_ref().map(|(h, d, m)| (h, *d, *m)),
        embed: input.embed,
    };
    prepare(config, items, area, spill, Some(&keyed), cancel, on_chunk)
}

impl OpenArtifact {
    #[cfg(all(feature = "pvec-raster", feature = "pvec-convert"))]
    pub(crate) fn rasters<'a>(
        &mut self,
        pyramids: impl IntoIterator<Item = &'a crate::raster_pvec::pyramid::RasterPyramid>,
    ) -> Result<usize, crate::raster_pvec::container::RasterWriteError> {
        crate::raster_pvec::container::write_rasters(&mut self.writer, pyramids)
            .map(|ids| ids.len())
    }

    pub(crate) fn components(
        &mut self,
        streams: Vec<Stream>,
        cancel: &CancelToken,
    ) -> Result<(), WriteError> {
        for stream in streams {
            self.writer.components(stream).map_err(WriteError::Pvec)?;
        }
        if cancel.is_cancelled() {
            return Err(WriteError::Cancelled);
        }
        Ok(())
    }

    #[cfg(feature = "pvec-convert")]
    pub(crate) fn calibration(&mut self, calibration: &Calibration) -> Result<(), WriteError> {
        self.writer
            .calibration(&calibration.into())
            .map_err(WriteError::Pvec)
    }

    #[cfg(feature = "pvec-convert")]
    pub(crate) fn source_revision(
        &mut self,
        revision: &pvec_facade::unstable::SourceRevision,
    ) -> Result<(), WriteError> {
        self.writer
            .source_revision(revision)
            .map_err(WriteError::Pvec)
    }

    pub(crate) fn finish(self) -> Result<GeometryArtifact, WriteError> {
        Ok(GeometryArtifact {
            bytes: self.writer.finish().map_err(WriteError::Pvec)?,
            bounds: self.bounds,
            written: self.written,
            skipped: self.skipped,
            source_ids: self.source_ids,
            refused: self.refused,
        })
    }

    pub(crate) fn finish_keyed(self) -> Result<(GeometryArtifact, Vec<u8>), WriteError> {
        let (bytes, id_map) = self.writer.finish_with_id_map().map_err(WriteError::Pvec)?;
        Ok((
            GeometryArtifact {
                bytes,
                bounds: self.bounds,
                written: self.written,
                skipped: self.skipped,
                source_ids: self.source_ids,
                refused: self.refused,
            },
            id_map,
        ))
    }

    pub(crate) fn seal_into(
        self,
        cancel: &CancelToken,
        on_chunk: &mut dyn FnMut(u64, u64),
        out: &mut dyn Write,
        id_map: Option<&mut Vec<u8>>,
    ) -> Result<StreamedArtifact, WriteError> {
        let mut sink = ChunkWrite {
            inner: out,
            cancel,
            on_chunk,
            entities: self.written,
            bytes: 0,
        };
        let finished = match id_map {
            Some(map) => self.writer.finish_to_with_id_map(&mut sink, map),
            None => self.writer.finish_to(&mut sink),
        };
        let length = finished.map_err(|e| {
            if cancel.is_cancelled() {
                WriteError::Cancelled
            } else {
                WriteError::Pvec(e)
            }
        })?;
        if cancel.is_cancelled() {
            return Err(WriteError::Cancelled);
        }
        Ok(StreamedArtifact {
            length,
            bounds: self.bounds,
            written: self.written,
            skipped: self.skipped,
            source_ids: self.source_ids,
            refused: self.refused,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpillConfig {
    pub root: PathBuf,
    pub budget: u64,
}

#[derive(Debug)]
pub struct StreamedArtifact {
    pub length: u64,
    pub bounds: BoundsReport,
    pub written: u64,
    pub skipped: u64,
    pub source_ids: Vec<EntityId>,
    pub refused: Vec<(EntityId, String)>,
}

struct ChunkWrite<'a> {
    inner: &'a mut dyn Write,
    cancel: &'a CancelToken,
    on_chunk: &'a mut dyn FnMut(u64, u64),
    entities: u64,
    bytes: u64,
}

impl Write for ChunkWrite<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.cancel.is_cancelled() {
            return Err(io::Error::other("cancelled"));
        }
        let n = self.inner.write(buf)?;
        self.bytes += n as u64;
        (self.on_chunk)(self.entities, self.bytes);
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

pub fn write_geometry_to<'a>(
    config: &WriteConfig,
    items: impl IntoIterator<Item = (EntityId, &'a Normalized2DGeometry)>,
    streams: Vec<Stream>,
    spill: &SpillConfig,
    cancel: &CancelToken,
    on_chunk: &mut dyn FnMut(u64, u64),
    out: &mut dyn Write,
) -> Result<StreamedArtifact, WriteError> {
    open_geometry(config, items, streams, None, Some(spill), cancel, on_chunk)?
        .seal_into(cancel, on_chunk, out, None)
}

pub fn write_geometry_streamed(
    config: &WriteConfig,
    items: impl IntoIterator<Item = Result<(EntityId, Normalized2DGeometry), NormalizeError>>,
    streams: impl FnOnce(&[EntityId]) -> Vec<Stream>,
    spill: &SpillConfig,
    cancel: &CancelToken,
    on_chunk: &mut dyn FnMut(u64, u64),
    out: &mut dyn Write,
) -> Result<StreamedArtifact, WriteError> {
    let mut open = open_streamed(config, items, spill, cancel, on_chunk)?;
    let streams = streams(&open.source_ids);
    open.components(streams, cancel)?;
    open.seal_into(cancel, on_chunk, out, None)
}

pub(crate) fn open_streamed(
    config: &WriteConfig,
    items: impl IntoIterator<Item = Result<(EntityId, Normalized2DGeometry), NormalizeError>>,
    spill: &SpillConfig,
    cancel: &CancelToken,
    on_chunk: &mut dyn FnMut(u64, u64),
) -> Result<OpenArtifact, WriteError> {
    let metres_per_unit = metres_per_unit(config.unit)?;
    let leaves = config.leaves.ok_or(WriteError::StreamNeedsLeaves)?;
    let manifest = Manifest {
        metres_per_unit,
        bounds: Bounds2 {
            min: [0.0, 0.0],
            max: [1.0, 1.0],
        },
        capabilities: Vec::new(),
        producer_id: "libviprs".to_owned(),
        producer_version: config
            .producer_version
            .unwrap_or(env!("CARGO_PKG_VERSION"))
            .to_owned(),
    };
    let mut writer = PvecWriter::new_streaming(
        manifest,
        leaves.cell_capacity,
        leaves.tier0_max_error,
        &spill.root,
        spill.budget,
    )
    .map_err(WriteError::Pvec)?;
    let (mut bounds, mut skipped) = (BoundsReport::default(), 0u64);
    let (mut source_ids, mut refused) = (Vec::new(), Vec::new());
    let mut pulled = 0usize;
    for item in items {
        if pulled.is_multiple_of(CANCEL_EVERY) && cancel.is_cancelled() {
            return Err(WriteError::Cancelled);
        }
        let (id, geometry) = item.map_err(WriteError::Source)?;
        match geometry.geometry() {
            None => skipped += 1,
            Some(curve) => match writer.accepts(curve) {
                Ok(()) => {
                    let (curve_box, method) = curve_bounds(curve).map_err(WriteError::Bounds)?;
                    let next = source_ids.len() as u64;
                    let dense = u32::try_from(next)
                        .ok()
                        .and_then(|n| PvecEntityId::new(n).ok())
                        .ok_or(WriteError::Bounds(BoundsError::IdOutOfRange(next)))?;
                    writer.push(dense, curve).map_err(WriteError::Pvec)?;
                    bounds
                        .record(dense, curve_box, method, false)
                        .map_err(WriteError::Bounds)?;
                    source_ids.push(id);
                }
                Err(PvecError::Write { rule }) if rule == REFUSED_UNSTORABLE => {
                    refused.push((id, rule));
                }
                Err(e) => return Err(WriteError::Pvec(e)),
            },
        }
        pulled += 1;
        if pulled.is_multiple_of(CANCEL_EVERY) {
            on_chunk(source_ids.len() as u64, 0);
            if cancel.is_cancelled() {
                return Err(WriteError::Cancelled);
            }
        }
    }
    if !pulled.is_multiple_of(CANCEL_EVERY) {
        on_chunk(source_ids.len() as u64, 0);
        if cancel.is_cancelled() {
            return Err(WriteError::Cancelled);
        }
    }
    refused.sort_by_key(|(id, _): &(EntityId, String)| *id);
    if source_ids.is_empty() {
        return Err(if refused.is_empty() {
            WriteError::NoGeometry
        } else {
            WriteError::AllRefused(refused)
        });
    }
    Ok(OpenArtifact {
        writer,
        bounds,
        written: source_ids.len() as u64,
        skipped,
        source_ids,
        refused,
    })
}

#[cfg(feature = "pvec-convert")]
pub fn recalibrate(
    path: &std::path::Path,
    calibration: Option<&Calibration>,
) -> Result<(), WriteError> {
    stored::recalibrate_file(path, calibration.map(Into::into).as_ref()).map_err(WriteError::Pvec)
}

#[cfg(feature = "pvec-convert")]
impl From<&Calibration> for stored::Calibration {
    fn from(c: &Calibration) -> Self {
        let scale = c.scale().map(|s| stored::ScaleClaim {
            metres_per_source_unit: s.metres_per_source_unit,
            provenance: match s.provenance {
                ScaleProvenance::DeclaredUnit => stored::Provenance::DeclaredUnit,
                ScaleProvenance::PlanScale {
                    numerator,
                    denominator,
                    paper_metres_per_unit,
                } => stored::Provenance::PlanScale {
                    numerator,
                    denominator,
                    paper_metres_per_unit,
                },
                ScaleProvenance::Measured { p0, p1, metres } => stored::Provenance::Measured {
                    p0,
                    p1,
                    distance_metres: metres,
                },
                ScaleProvenance::Georeference => stored::Provenance::Georeference,
                ScaleProvenance::Manual => stored::Provenance::Manual,
            },
            uncertainty: s.uncertainty,
            note: s.note.clone(),
        });
        let georeference = c.georeference().map(|g| stored::Georeference {
            source_to_crs: g.affine,
            crs_kind: match g.crs_kind {
                CrsKind::Projected => stored::CrsKind::Projected,
                CrsKind::Geographic => stored::CrsKind::Geographic,
                CrsKind::Engineering => stored::CrsKind::Engineering,
            },
            method: match g.method {
                GeoreferenceMethod::Declared => stored::FitMethod::Declared,
                GeoreferenceMethod::Fitted => stored::FitMethod::Fitted,
                GeoreferenceMethod::Manual => stored::FitMethod::Manual,
            },
            crs_id: g.crs_id.clone().unwrap_or_default(),
            definition: g.definition.as_ref().map(|d| stored::CrsDefinition {
                format: match d.format {
                    DefinitionFormat::Wkt1 => stored::DefinitionFormat::Wkt1,
                    DefinitionFormat::Wkt2 => stored::DefinitionFormat::Wkt2,
                    DefinitionFormat::Projjson => stored::DefinitionFormat::Projjson,
                },
                text: d.text.clone(),
            }),
            control_points: g
                .control_points
                .iter()
                .map(|p| stored::ControlPoint {
                    source: p.source,
                    world: p.world,
                })
                .collect(),
            residual_max: g.residual_max,
        });
        stored::Calibration {
            scale,
            georeference,
            external_id: c.external_id().unwrap_or_default().to_owned(),
            ext: None,
        }
    }
}
