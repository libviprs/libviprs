//! Issue #1831 (E3.2), the conversion step: `PvecConversion` hands the writer an iterator over what it
//! classified, so the geometry of an entity goes once it is pushed and a refused curve does not restart the
//! pass. Written red, before the conversion pulls. The oracle is the same conversion with no spill, which
//! stays on the in-memory path. Needs `--features pvec-convert`.

#![cfg(feature = "pvec-convert")]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use libviprs::cad::{CadSource, ItemHandle};
use libviprs::pvec::writer::{LeafConfig, SpillConfig};
use libviprs::pvec::{
    Availability, DwgProvider, EntityCursor, EntityScope, EntityStyle, Facet, FacetSource,
    InstancePath, LayerState, LayoutId, LayoutKind, LayoutState, ProvenanceStub, ProviderCaps,
    ProviderError, RawEntity, RawGeometry, RawVertex, SourceUnit,
};
use libviprs::pvec_convert::PvecConversion;
use libviprs::{EngineEvent, EngineObserver};

/// 3000 circles with one arc-and-line polyline among them, which PVec's writer refuses (WRT-08).
struct Mock {
    caps: ProviderCaps,
}

struct Cursor(std::vec::IntoIter<RawEntity>);

impl EntityCursor for Cursor {
    fn next_entity(&mut self) -> Result<Option<RawEntity>, ProviderError> {
        Ok(self.0.next())
    }
}

fn entity(n: u64, class: &str, geometry: RawGeometry) -> RawEntity {
    RawEntity {
        style: EntityStyle::absent(),
        geometry,
        provenance: ProvenanceStub {
            handle: Some(ItemHandle::new(n + 1)),
            class_name: class.into(),
            block_path: InstancePath::root(),
            layer: "0".into(),
        },
    }
}

impl DwgProvider for Mock {
    fn probe(_: CadSource<'_>) -> Result<bool, ProviderError> {
        Ok(true)
    }

    fn open(_: CadSource<'_>) -> Result<Self, ProviderError> {
        Ok(Mock {
            caps: Facet::ALL.iter().fold(ProviderCaps::new(), |c, f| {
                c.with(*f, Availability::Reported, FacetSource::DecoderAdapter)
            }),
        })
    }

    fn name(&self) -> &'static str {
        "mock"
    }

    fn caps(&self) -> &ProviderCaps {
        &self.caps
    }

    fn layouts(&self) -> Result<Vec<LayoutState>, ProviderError> {
        Ok(vec![LayoutState {
            id: LayoutId(0),
            name: "Model".into(),
            kind: LayoutKind::Model,
            block_name: "*Model_Space".into(),
        }])
    }

    fn layers(&self) -> Result<Vec<LayerState>, ProviderError> {
        Ok(Vec::new())
    }

    fn entities<'a>(
        &'a self,
        scope: &EntityScope,
    ) -> Result<Box<dyn EntityCursor + 'a>, ProviderError> {
        let EntityScope::Layout(_) = scope else {
            return Err(ProviderError::NoSuchScope("no blocks".into()));
        };
        let items: Vec<RawEntity> = (0..3000u64)
            .map(|n| {
                if n == 1500 {
                    let vertex = |x: f64, bulge: f64| RawVertex { x, y: 0.0, bulge };
                    entity(
                        n,
                        "LWPOLYLINE",
                        RawGeometry::Polyline {
                            vertices: vec![vertex(0.0, 1.0), vertex(4.0, 0.0), vertex(9.0, 0.0)],
                            closed: false,
                            elevation: 0.0,
                            normal: [0.0, 0.0, 1.0],
                        },
                    )
                } else {
                    entity(
                        n,
                        "CIRCLE",
                        RawGeometry::Circle {
                            center: [3.0 * n as f64, 0.0, 0.0],
                            radius: 1.0,
                            normal: [0.0, 0.0, 1.0],
                        },
                    )
                }
            })
            .collect();
        Ok(Box::new(Cursor(items.into_iter())))
    }
}

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("libviprs-e32c-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn conv<'a>(dest: &'a Path) -> PvecConversion<'a> {
    PvecConversion::new(CadSource::Bytes(b"many"), dest)
        .unit(SourceUnit::Meters)
        .leaves(LeafConfig {
            cell_capacity: 64,
            tier0_max_error: Some(0.05),
        })
}

/// The entity count of every chunk event that is a pushed batch (no bytes yet), in order.
struct Batches(Mutex<Vec<u64>>);

impl EngineObserver for Batches {
    fn on_event(&self, event: EngineEvent) {
        if let EngineEvent::ConversionChunkWritten {
            entities, bytes: 0, ..
        } = event
        {
            self.0.lock().unwrap().push(entities);
        }
    }
}

/// One run, spilled when `spill` is set: the artifact's bytes, how many were written and the batch counts.
fn run(tag: &str, spill: bool) -> (Vec<u8>, u64, Vec<u64>) {
    let (dir, root) = (scratch(tag), scratch(&format!("{tag}-root")));
    let seen = Arc::new(Batches(Mutex::new(Vec::new())));
    let dest = dir.join("o.pvec");
    let mut c = conv(&dest).observer(seen.clone());
    if spill {
        c = c.spill(SpillConfig {
            root: root.clone(),
            budget: 4096,
        });
    }
    let out = c.convert_with::<Mock>().unwrap();
    let bytes = fs::read(&out.artifact).unwrap();
    for d in [dir, root] {
        let _ = fs::remove_dir_all(d);
    }
    let batches = seen.0.lock().unwrap().clone();
    (bytes, out.written, batches)
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1831_a_refused_curve_does_not_restart_the_pass_in_a_spilled_conversion() {
    let (_, written, batches) = run("norestart", true);
    assert_eq!(written, 2999, "the polyline is the one refusal");
    assert!(
        batches.windows(2).all(|w| w[0] <= w[1]),
        "the pushed counts only grow, a restart would count again from the start: {batches:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1831_the_spilled_artifact_is_the_in_memory_one() {
    let (spilled, written, _) = run("spilled", true);
    let (memory, written_memory, _) = run("memory", false);
    assert_eq!(written, written_memory);
    assert_eq!(
        spilled, memory,
        "the bytes do not depend on how the writer is fed"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1831_the_refusal_is_still_one_row_against_its_own_entity() {
    let (dir, root) = (scratch("row"), scratch("row-root"));
    let out = conv(&dir.join("o.pvec"))
        .spill(SpillConfig {
            root: root.clone(),
            budget: 4096,
        })
        .convert_with::<Mock>()
        .unwrap();
    assert_eq!(out.report.totals.encountered, 3000);
    let refused = out
        .fidelity
        .reasons()
        .filter(|(r, _, _)| r.code().contains("pvec") || r.code().contains("storable"))
        .count();
    assert_eq!(
        refused,
        1,
        "{:?}",
        out.fidelity.reasons().collect::<Vec<_>>()
    );
    for d in [dir, root] {
        let _ = fs::remove_dir_all(d);
    }
}
