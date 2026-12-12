//! Issue #1832 (E3.3): the flattener exposes the expansion it did, so a byte model can price an
//! instanced form against the flattened one.
//!
//! The counts are worked out by hand from the fixtures below. `instances` and `entities.len()` were
//! already there; `prototype_leaves` (leaf entities counted once per distinct block definition),
//! `distinct_blocks` and `max_depth` are the new ones.
#![cfg(feature = "pvec-normalized")]

use libviprs::pvec::{ArrayGrid, RawEntity};
use std::cell::Cell;
use std::collections::BTreeMap;

use libviprs::cad::{CadSource, ItemHandle};
use libviprs::pvec::flatten::{BlockResolver, FlattenBounds, FlattenError, Flattened, LineageStore};
use libviprs::pvec::provenance::{NoProvenance, ProvenanceStore};
use libviprs::pvec::transform::ComposedTransform;
use libviprs::pvec::{
    ArrayGrid, BlockRef, DwgProvider, EntityCursor, EntityScope, FidelityClass, InstancePath,
    InstanceStep, LayerState, LayoutId, LayoutState, Limit, Normalized2DGeometry, ProvenanceStub,
    ProviderCaps, ProviderError, RawEntity, RawGeometry, SourceLimits, SourceTransform,
};

fn h(raw: u64) -> ItemHandle {
    ItemHandle::new(raw)
}

fn stub(handle: u64, class: &str) -> ProvenanceStub {
    ProvenanceStub {
        handle: Some(h(handle)),
        class_name: class.to_string(),
        block_path: InstancePath::root(),
        layer: "0".to_string(),
    }
}

fn line(handle: u64, a: [f64; 2], b: [f64; 2]) -> RawEntity {
    RawEntity {
        style: libviprs::pvec::EntityStyle::absent(),
        geometry: RawGeometry::Line {
            start: [a[0], a[1], 0.0],
            end: [b[0], b[1], 0.0],
        },
        provenance: stub(handle, "LINE"),
    }
}

fn insert_with(
    handle: Option<u64>,
    block: &str,
    m: [f64; 6],
    normal: [f64; 3],
    grid: ArrayGrid,
) -> RawEntity {
    RawEntity {
        style: libviprs::pvec::EntityStyle::absent(),
        geometry: RawGeometry::Insert(BlockRef {
            block_name: block.to_string(),
            transform: SourceTransform::new(m).unwrap(),
            normal,
            grid,
            elevation: 0.0,
            z_scale: 1.0,
        }),
        provenance: ProvenanceStub {
            handle: handle.map(h),
            ..stub(0, "INSERT")
        },
    }
}

fn insert(handle: u64, block: &str, m: [f64; 6]) -> RawEntity {
    insert_with(Some(handle), block, m, [0.0, 0.0, 1.0], ArrayGrid::SINGLE)
}

const ID: [f64; 6] = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];

struct Mock {
    model: Vec<RawEntity>,
    blocks: BTreeMap<String, Vec<RawEntity>>,
    caps: ProviderCaps,
    opened: Cell<u64>,
}

impl Mock {
    fn new(model: Vec<RawEntity>, blocks: Vec<(&str, Vec<RawEntity>)>) -> Self {
        Self {
            model,
            blocks: blocks
                .into_iter()
                .map(|(n, e)| (n.to_string(), e))
                .collect(),
            caps: ProviderCaps::new(),
            opened: Cell::new(0),
        }
    }
}

struct Cursor(std::vec::IntoIter<RawEntity>);

impl EntityCursor for Cursor {
    fn next_entity(&mut self) -> Result<Option<RawEntity>, ProviderError> {
        Ok(self.0.next())
    }
}

impl DwgProvider for Mock {
    fn probe(_: CadSource<'_>) -> Result<bool, ProviderError> {
        Ok(false)
    }
    fn open(_: CadSource<'_>) -> Result<Self, ProviderError> {
        Err(ProviderError::Unrecognised {
            provider: "mock",
            detail: String::new(),
        })
    }
    fn name(&self) -> &'static str {
        "mock"
    }
    fn caps(&self) -> &ProviderCaps {
        &self.caps
    }
    fn layouts(&self) -> Result<Vec<LayoutState>, ProviderError> {
        Ok(Vec::new())
    }
    fn layers(&self) -> Result<Vec<LayerState>, ProviderError> {
        Ok(Vec::new())
    }
    fn entities<'a>(
        &'a self,
        scope: &EntityScope,
    ) -> Result<Box<dyn EntityCursor + 'a>, ProviderError> {
        self.opened.set(self.opened.get() + 1);
        let (items, path) = match scope {
            EntityScope::Layout(_) => (self.model.clone(), InstancePath::root()),
            EntityScope::BlockDefinition { name, reached_via } => (
                self.blocks
                    .get(name)
                    .ok_or_else(|| ProviderError::NoSuchScope(format!("block {name}")))?
                    .clone(),
                reached_via.clone(),
            ),
            _ => return Err(ProviderError::NoSuchScope("scope".into())),
        };
        let stamped: Vec<RawEntity> = items
            .into_iter()
            .map(|mut e| {
                e.provenance.block_path = path.clone();
                e
            })
            .collect();
        Ok(Box::new(Cursor(stamped.into_iter())))
    }
}

fn run(
    mock: &Mock,
    bounds: FlattenBounds,
) -> Result<(Flattened, ProvenanceStore, LineageStore), FlattenError> {
    let mut store = ProvenanceStore::new();
    let mut lineage = LineageStore::new();
    let out = BlockResolver::new(mock, bounds).flatten(
        &EntityScope::Layout(LayoutId(0)),
        "fixture.dwg",
        "Model",
        &mut store,
        &mut lineage,
    )?;
    Ok((out, store, lineage))
}

fn bits(p: [f64; 2]) -> [u64; 2] {
    [p[0].to_bits(), p[1].to_bits()]
}


// nested-blocks-001 (same numbers as the N4.4 test): OUTER > MIDDLE > INNER, one line in INNER.
#[test]
fn nested_blocks_001_counts() {
    let t = [1.0, 0.0, 0.0, 1.0, 4.0, 1.0];
    let mock = Mock::new(
        vec![insert(0x10, "OUTER", t)],
        vec![
            ("OUTER", vec![insert(0x20, "MIDDLE", ID)]),
            ("MIDDLE", vec![insert(0x30, "INNER", ID)]),
            ("INNER", vec![line(0x40, [0.5, 0.25], [3.75, 2.5])]),
        ],
    );
    let (out, _, _) = run(&mock, FlattenBounds::default()).unwrap();
    assert_eq!(out.entities.len(), 1);
    assert_eq!(out.instances, 3);
    assert_eq!(out.distinct_blocks, 3);
    assert_eq!(out.prototype_leaves, 1);
    assert_eq!(out.max_depth, 3);
}

// Three INSERTs of A; A holds two lines and two INSERTs of B; B holds one line.
// Leaves: 3 * (2 + 2 * 1) = 12. Instances: 3 + 3 * 2 = 9. Prototype leaves: 2 + 1 = 3.
#[test]
fn fan_out_counts() {
    let mock = Mock::new(
        vec![insert(0x10, "A", ID), insert(0x11, "A", ID), insert(0x12, "A", ID)],
        vec![
            (
                "A",
                vec![
                    line(0x20, [0.0, 0.0], [1.0, 0.0]),
                    line(0x21, [0.0, 0.0], [0.0, 1.0]),
                    insert(0x22, "B", ID),
                    insert(0x23, "B", ID),
                ],
            ),
            ("B", vec![line(0x30, [0.0, 0.0], [1.0, 1.0])]),
        ],
    );
    let (out, _, _) = run(&mock, FlattenBounds::default()).unwrap();
    assert_eq!(out.entities.len(), 12);
    assert_eq!(out.instances, 9);
    assert_eq!(out.distinct_blocks, 2);
    assert_eq!(out.prototype_leaves, 3);
    assert_eq!(out.max_depth, 2);
}

// A 2 x 3 MINSERT of B: six instances, six leaves, one prototype leaf, depth 1.
#[test]
fn minsert_counts_rows_times_columns() {
    let grid = ArrayGrid {
        rows: 2,
        columns: 3,
        row_spacing: 5.0,
        column_spacing: 7.0,
    };
    let mock = Mock::new(
        vec![insert_with(Some(0x10), "B", ID, [0.0, 0.0, 1.0], grid)],
        vec![("B", vec![line(0x30, [0.0, 0.0], [1.0, 1.0])])],
    );
    let (out, _, _) = run(&mock, FlattenBounds::default()).unwrap();
    assert_eq!(out.entities.len(), 6);
    assert_eq!(out.instances, 6);
    assert_eq!(out.distinct_blocks, 1);
    assert_eq!(out.prototype_leaves, 1);
    assert_eq!(out.max_depth, 1);
}

// A drawing with no INSERT expands nothing.
#[test]
fn no_blocks_counts_zero() {
    let mock = Mock::new(vec![line(0x10, [0.0, 0.0], [1.0, 1.0])], vec![]);
    let (out, _, _) = run(&mock, FlattenBounds::default()).unwrap();
    assert_eq!((out.instances, out.distinct_blocks, out.prototype_leaves, out.max_depth), (0, 0, 0, 0));
}
