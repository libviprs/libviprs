#![allow(dead_code)]
#![cfg(all(feature = "pvec-convert", feature = "dwg-acadrust"))]

use libviprs::cad::CadSource;
use libviprs::pvec::dwg_acadrust::AcadrustProvider;
use libviprs::pvec::flatten::{BlockResolver, FlattenBounds, Flattened, LineageStore};
use libviprs::pvec::provenance::NoProvenance;
use libviprs::pvec::{DwgProvider, EntityScope, LayoutKind, RawGeometry};
use std::collections::BTreeSet;

pub fn flat(bytes: &[u8]) -> Flattened {
    let p = AcadrustProvider::open(CadSource::Bytes(bytes)).expect("opens");
    let layout = p
        .layouts()
        .expect("layouts")
        .into_iter()
        .find(|l| l.kind == LayoutKind::Model)
        .expect("model space");
    BlockResolver::new(&p, FlattenBounds::default())
        .flatten(
            &EntityScope::Layout(layout.id),
            "cell",
            &layout.name,
            &mut NoProvenance,
            &mut LineageStore::new(),
        )
        .expect("flattens")
}

#[derive(Debug, Default, PartialEq)]
pub struct Reads {
    pub flat_leaves: u64,
    pub placements: u64,
    pub prototype_leaves: u64,
    pub transforms: u64,
}

pub fn anchor(g: &RawGeometry) -> [f64; 2] {
    match g {
        RawGeometry::Line { start, .. } => [start[0], start[1]],
        RawGeometry::Arc { center, .. } | RawGeometry::Circle { center, .. } => {
            [center[0], center[1]]
        }
        RawGeometry::Polyline { vertices, .. } => vertices.first().map_or([0.0; 2], |v| [v.x, v.y]),
        _ => [0.0; 2],
    }
}

pub fn world_anchors(f: &Flattened) -> Vec<[f64; 2]> {
    f.entities
        .iter()
        .map(|e| {
            e.map_point([
                anchor(&e.entity.geometry)[0],
                anchor(&e.entity.geometry)[1],
                0.0,
            ])
        })
        .collect()
}

pub fn viewport(f: &Flattened, window: [f64; 4]) -> Reads {
    let inside = |a: &[f64; 2]| {
        a[0] >= window[0] && a[0] < window[2] && a[1] >= window[1] && a[1] < window[3]
    };
    let mut placements = BTreeSet::new();
    let mut prototypes = BTreeSet::new();
    let mut leaves = 0;
    for (e, a) in f.entities.iter().zip(world_anchors(f)) {
        if !inside(&a) {
            continue;
        }
        leaves += 1;
        placements.insert(format!("{:?}", e.entity.provenance.block_path.steps()));
        let block = e
            .entity
            .provenance
            .block_path
            .steps()
            .last()
            .map(|s| s.block_name.clone());
        prototypes.insert((block, format!("{:?}", e.entity.provenance.handle)));
    }
    Reads {
        flat_leaves: leaves,
        placements: placements.len() as u64,
        prototype_leaves: prototypes.len() as u64,
        transforms: leaves,
    }
}

pub fn extent(f: &Flattened) -> [f64; 4] {
    let a = world_anchors(f);
    let fold =
        |i: usize, init: f64, pick: fn(f64, f64) -> f64| a.iter().map(|p| p[i]).fold(init, pick);
    [
        fold(0, f64::INFINITY, f64::min),
        fold(1, f64::INFINITY, f64::min),
        fold(0, f64::NEG_INFINITY, f64::max) + 1.0,
        fold(1, f64::NEG_INFINITY, f64::max) + 1.0,
    ]
}

pub fn quadrants(w: [f64; 4]) -> [[f64; 4]; 4] {
    let (mx, my) = ((w[0] + w[2]) / 2.0, (w[1] + w[3]) / 2.0);
    [
        [w[0], w[1], mx, my],
        [mx, w[1], w[2], my],
        [w[0], my, mx, w[3]],
        [mx, my, w[2], w[3]],
    ]
}
