//! Issue #1831 (E3.2): geometry goes to the writer as it is produced, with nothing held behind it.
//!
//! Written red, before `write_geometry_streamed` exists. The oracle is `write_geometry`, the in-memory
//! path, which stays. Needs `--features pvec-write`. The memory row of the issue is a by-hand run on
//! MERCURY and is in no test.

#![cfg(feature = "pvec-write")]

use std::cell::Cell;
use std::f64::consts::FRAC_PI_2;
use std::fs;
use std::io::{self, Write};
use std::path::Path;

use libviprs::CancelToken;
use libviprs::cad::ItemHandle;
use libviprs::pvec::BoundsReport;
use libviprs::pvec::publish::{StreamedPublishError, publish, publish_streamed, report_path};
use libviprs::pvec::writer::{
    LeafConfig, SpillConfig, WriteConfig, WriteError, write_geometry, write_geometry_streamed,
};
use libviprs::pvec::{
    EntityId, EntityStyle, FidelityClass, InstancePath, NormalizeError, Normalized2DGeometry,
    OrderingPolicy, ProvenanceStub, RawEntity, RawGeometry, SourceUnit, order_entities,
};
use pvec_geometry::{Circle, Composite, Curve, Placement2, Point2, Polyline, Trimmed, Vector2};

const EXACT: FidelityClass = FidelityClass::SupportedExact;

fn ids(n: usize) -> Vec<EntityId> {
    let raw = (0..n)
        .map(|i| RawEntity {
            style: EntityStyle::absent(),
            geometry: RawGeometry::Line {
                start: [i as f64, 0.0, 0.0],
                end: [i as f64 + 1.0, 0.0, 0.0],
            },
            provenance: ProvenanceStub {
                handle: Some(ItemHandle::new(i as u64 + 1)),
                class_name: "LINE".into(),
                block_path: InstancePath::root(),
                layer: "0".into(),
            },
        })
        .collect();
    order_entities("t", "1", &OrderingPolicy::new(), raw)
        .entities
        .into_iter()
        .map(|o| o.id)
        .collect()
}

fn p(x: f64, y: f64) -> Point2 {
    Point2::checked(x, y).unwrap()
}

/// An arc followed by a polyline: a composite, which PVec's writer refuses (WRT-08).
fn composite() -> Normalized2DGeometry {
    let place = Placement2::new(p(0.0, 0.0), Vector2::new(1.0, 0.0)).unwrap();
    let circle = Curve::Circle(Circle::new(place, 1.0).unwrap());
    let arc = Curve::Trimmed(Trimmed::new(circle, 0.0, FRAC_PI_2, true).unwrap());
    let tail = Curve::Polyline(Polyline::new(vec![p(0.0, 1.0), p(4.0, 9.0)]).unwrap());
    let c = Composite::new(vec![arc, tail]).unwrap();
    Normalized2DGeometry::from_curve(Curve::Composite(c), EXACT).unwrap()
}

/// Lines, with a circle every seventh, a refused composite every 211th and an entity without
/// geometry every 97th, so the three counters and the dense ids all move.
fn drawing(n: usize) -> Vec<Normalized2DGeometry> {
    (0..n)
        .map(|i| {
            let x = (i % 100) as f64 * 10.0;
            let y = (i / 100) as f64 * 10.0;
            if i % 211 == 210 {
                composite()
            } else if i % 97 == 96 {
                Normalized2DGeometry::without_geometry(FidelityClass::Unsupported).unwrap()
            } else if i % 7 == 6 {
                Normalized2DGeometry::circle([x, y], [1.0, 0.0], 2.0, EXACT).unwrap()
            } else {
                Normalized2DGeometry::polyline(&[[x, y], [x + 4.0, y + 3.0]], EXACT).unwrap()
            }
        })
        .collect()
}

fn indexed() -> WriteConfig {
    WriteConfig {
        unit: SourceUnit::Millimeters,
        leaves: Some(LeafConfig {
            cell_capacity: 64,
            tier0_max_error: Some(0.05),
        }),
        producer_version: None,
    }
}

fn spill_in(root: &Path, budget: u64) -> SpillConfig {
    SpillConfig {
        root: root.to_path_buf(),
        budget,
    }
}

fn entries(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    v.sort();
    v
}

/// What a source that fails reports: geometry under a class that carries none.
fn refusal() -> NormalizeError {
    Normalized2DGeometry::from_curve(
        Curve::Polyline(Polyline::new(vec![p(0.0, 0.0), p(1.0, 1.0)]).unwrap()),
        FidelityClass::Unsupported,
    )
    .unwrap_err()
}

fn boxed(r: &BoundsReport) -> Option<[f64; 4]> {
    r.drawing_bounds()
        .map(|b| [b.min().x, b.min().y, b.max().x, b.max().y])
}

type Item = Result<(EntityId, Normalized2DGeometry), NormalizeError>;

fn feed(ids: &[EntityId], geoms: Vec<Normalized2DGeometry>) -> impl Iterator<Item = Item> + '_ {
    ids.iter().copied().zip(geoms).map(Ok)
}

fn memory(
    geoms: &[Normalized2DGeometry],
    all: &[EntityId],
) -> libviprs::pvec::writer::GeometryArtifact {
    write_geometry(
        &indexed(),
        all.iter().copied().zip(geoms),
        Vec::new(),
        &CancelToken::new(),
        &mut |_, _| {},
    )
    .unwrap()
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1831_the_streamed_artifact_is_the_in_memory_one_for_every_budget() {
    let geoms = drawing(3000);
    let all = ids(geoms.len());
    let oracle = memory(&geoms, &all);
    assert!(
        !oracle.refused.is_empty() && oracle.skipped > 0,
        "the drawing exercises both"
    );
    for budget in [0u64, 1, 4096, 1 << 20, 64 << 20] {
        let root = tempfile::tempdir().unwrap();
        let mut sink = Vec::new();
        let streamed = write_geometry_streamed(
            &indexed(),
            feed(&all, geoms.clone()),
            |_| Vec::new(),
            &spill_in(root.path(), budget),
            &CancelToken::new(),
            &mut |_, _| {},
            &mut sink,
        )
        .unwrap();
        assert_eq!(sink, oracle.bytes, "budget {budget}");
        assert_eq!(streamed.length, sink.len() as u64);
        assert_eq!(
            (streamed.written, streamed.skipped),
            (oracle.written, oracle.skipped)
        );
        assert_eq!(
            streamed.source_ids, oracle.source_ids,
            "ids are dense over what PVec accepted"
        );
        assert_eq!(streamed.refused, oracle.refused);
        assert_eq!(
            (streamed.bounds.exact_count(), streamed.bounds.hull_count()),
            (oracle.bounds.exact_count(), oracle.bounds.hull_count()),
            "counted where each curve goes in, not from a list kept behind it"
        );
        assert_eq!(boxed(&streamed.bounds), boxed(&oracle.bounds));
        assert!(
            streamed.bounds.entries().is_empty(),
            "no per-entity list stays resident"
        );
        assert!(entries(root.path()).is_empty());
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1831_component_streams_are_built_from_the_ids_that_were_written() {
    let geoms = drawing(1500);
    let all = ids(geoms.len());
    let oracle = memory(&geoms, &all);
    let root = tempfile::tempdir().unwrap();
    let seen = Cell::new(None);
    write_geometry_streamed(
        &indexed(),
        feed(&all, geoms),
        |written| {
            seen.set(Some(written.to_vec()));
            Vec::new()
        },
        &spill_in(root.path(), 4096),
        &CancelToken::new(),
        &mut |_, _| {},
        &mut Vec::new(),
    )
    .unwrap();
    assert_eq!(seen.take().unwrap(), oracle.source_ids);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1831_the_writer_pulls_one_batch_at_a_time_and_never_reads_ahead() {
    let geoms = drawing(5000);
    let all = ids(geoms.len());
    let pulled = Cell::new(0u64);
    let counted = feed(&all, geoms).inspect(|_| pulled.set(pulled.get() + 1));
    let root = tempfile::tempdir().unwrap();
    let mut batches = Vec::new();
    write_geometry_streamed(
        &indexed(),
        counted,
        |_| Vec::new(),
        &spill_in(root.path(), 4096),
        &CancelToken::new(),
        &mut |entities, bytes| {
            if bytes == 0 {
                batches.push((entities, pulled.get()));
            }
        },
        &mut Vec::new(),
    )
    .unwrap();
    assert!(batches.len() >= 4, "{batches:?}");
    for (entities, pulled) in batches {
        assert!(
            pulled <= entities + 1024 + 211,
            "{pulled} pulled for {entities} pushed"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1831_a_cancel_at_any_chunk_returns_cancelled_with_nothing_written_and_no_spill() {
    let geoms = drawing(5000);
    let all = ids(geoms.len());
    for stop_at in [1u32, 2, 3, 4] {
        let root = tempfile::tempdir().unwrap();
        let token = CancelToken::new();
        let calls = Cell::new(0u32);
        let mut sink = Vec::new();
        let r = write_geometry_streamed(
            &indexed(),
            feed(&all, geoms.clone()),
            |_| Vec::new(),
            &spill_in(root.path(), 4096),
            &token,
            &mut |_, _| {
                calls.set(calls.get() + 1);
                if calls.get() == stop_at {
                    token.cancel();
                }
            },
            &mut sink,
        );
        assert!(
            matches!(r, Err(WriteError::Cancelled)),
            "chunk {stop_at}: {r:?}"
        );
        assert!(sink.is_empty(), "chunk {stop_at}: nothing reached the sink");
        assert!(
            entries(root.path()).is_empty(),
            "chunk {stop_at}: {:?}",
            entries(root.path())
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1831_a_cancel_during_a_streamed_publish_keeps_the_previous_pair() {
    let geoms = drawing(4000);
    let all = ids(geoms.len());
    let dir = tempfile::tempdir().unwrap();
    let root = tempfile::tempdir().unwrap();
    let dest = dir.path().join("plan.pvec");
    let old = memory(&geoms[..10], &all[..10]).bytes;
    publish(&dest, &old, b"old", &CancelToken::new(), &mut |_| {}).unwrap();
    let token = CancelToken::new();
    let r = publish_streamed(&dest, &token, &mut |_| {}, |out| {
        write_geometry_streamed(
            &indexed(),
            feed(&all, geoms.clone()),
            |_| Vec::new(),
            &spill_in(root.path(), 4096),
            &token,
            &mut |_, bytes| {
                if bytes > 256 {
                    token.cancel();
                }
            },
            out,
        )
        .map(|_| b"new".to_vec())
    });
    assert!(
        matches!(r, Err(StreamedPublishError::Produce(WriteError::Cancelled))),
        "{r:?}"
    );
    assert_eq!(fs::read(&dest).unwrap(), old);
    assert_eq!(fs::read(report_path(&dest)).unwrap(), b"old");
    assert_eq!(entries(dir.path()).len(), 2, "{:?}", entries(dir.path()));
    assert!(entries(root.path()).is_empty());
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1831_a_source_that_fails_halfway_publishes_nothing() {
    let geoms = drawing(3000);
    let all = ids(geoms.len());
    let failing = refusal();
    let dir = tempfile::tempdir().unwrap();
    let root = tempfile::tempdir().unwrap();
    let dest = dir.path().join("plan.pvec");
    let items = feed(&all, geoms).enumerate().map(
        move |(i, item)| {
            if i == 1500 { Err(failing) } else { item }
        },
    );
    let r = publish_streamed(&dest, &CancelToken::new(), &mut |_| {}, |out| {
        write_geometry_streamed(
            &indexed(),
            items,
            |_| Vec::new(),
            &spill_in(root.path(), 4096),
            &CancelToken::new(),
            &mut |_, _| {},
            out,
        )
        .map(|_| b"r".to_vec())
    });
    assert!(
        matches!(r, Err(StreamedPublishError::Produce(WriteError::Source(_)))),
        "{r:?}"
    );
    assert!(entries(dir.path()).is_empty(), "{:?}", entries(dir.path()));
    assert!(entries(root.path()).is_empty());
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1831_a_failing_source_writes_nothing_to_the_sink() {
    let root = tempfile::tempdir().unwrap();
    let failing = refusal();
    let mut sink = Vec::new();
    let all = ids(2);
    let first = Normalized2DGeometry::polyline(&[[0.0, 0.0], [1.0, 1.0]], EXACT).unwrap();
    let r = write_geometry_streamed(
        &indexed(),
        [Ok((all[0], first)), Err(failing)],
        |_| Vec::new(),
        &spill_in(root.path(), 4096),
        &CancelToken::new(),
        &mut |_, _| {},
        &mut sink,
    );
    assert!(matches!(r, Err(WriteError::Source(_))), "{r:?}");
    assert!(sink.is_empty());
    assert!(entries(root.path()).is_empty());
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1831_nothing_to_write_and_all_refused_are_the_in_memory_errors() {
    let root = tempfile::tempdir().unwrap();
    let all = ids(4);
    let none = (0..4).map(|i| {
        Ok((
            all[i],
            Normalized2DGeometry::without_geometry(FidelityClass::Unsupported).unwrap(),
        ))
    });
    let r = write_geometry_streamed(
        &indexed(),
        none,
        |_| Vec::new(),
        &spill_in(root.path(), 4096),
        &CancelToken::new(),
        &mut |_, _| {},
        &mut Vec::new(),
    );
    assert!(matches!(r, Err(WriteError::NoGeometry)), "{r:?}");
    let refused = (0..4).map(|i| Ok((all[i], composite())));
    let r = write_geometry_streamed(
        &indexed(),
        refused,
        |_| Vec::new(),
        &spill_in(root.path(), 4096),
        &CancelToken::new(),
        &mut |_, _| {},
        &mut Vec::new(),
    );
    assert!(
        matches!(&r, Err(WriteError::AllRefused(v)) if v.len() == 4 && v[0].1 == "WRT-08"),
        "{r:?}"
    );
    assert!(entries(root.path()).is_empty());
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1831_a_plain_write_cannot_stream_because_the_bounds_come_from_the_index() {
    let root = tempfile::tempdir().unwrap();
    let all = ids(1);
    let one = Normalized2DGeometry::polyline(&[[0.0, 0.0], [1.0, 1.0]], EXACT).unwrap();
    let plain = WriteConfig {
        leaves: None,
        ..indexed()
    };
    let r = write_geometry_streamed(
        &plain,
        [Ok((all[0], one))],
        |_| Vec::new(),
        &spill_in(root.path(), 4096),
        &CancelToken::new(),
        &mut |_, _| {},
        &mut Vec::new(),
    );
    assert!(matches!(r, Err(WriteError::StreamNeedsLeaves)), "{r:?}");
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1831_a_failing_sink_is_a_pvec_error_and_leaves_no_spill() {
    struct Full(usize);
    impl Write for Full {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if self.0 < buf.len() {
                return Err(io::Error::other("disk full"));
            }
            self.0 -= buf.len();
            Ok(buf.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let geoms = drawing(2000);
    let all = ids(geoms.len());
    let root = tempfile::tempdir().unwrap();
    let r = write_geometry_streamed(
        &indexed(),
        feed(&all, geoms),
        |_| Vec::new(),
        &spill_in(root.path(), 4096),
        &CancelToken::new(),
        &mut |_, _| {},
        &mut Full(64),
    );
    assert!(matches!(r, Err(WriteError::Pvec(_))), "{r:?}");
    assert!(entries(root.path()).is_empty());
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1831_a_curve_with_no_box_cannot_reach_either_write() {
    // A bare line has no extent. The constructor refuses it, so neither path is ever handed a curve whose
    // box cannot be taken, and a refused composite (which has a box) gives the same result in both.
    let bare = Curve::Line(pvec_geometry::Line::new(p(0.0, 0.0), Vector2::new(1.0, 0.0)).unwrap());
    assert!(Normalized2DGeometry::from_curve(bare, EXACT).is_err());
    let geoms = vec![composite(), drawing(1).remove(0), composite()];
    let all = ids(geoms.len());
    let oracle = memory(&geoms, &all);
    let root = tempfile::tempdir().unwrap();
    let mut sink = Vec::new();
    let streamed = write_geometry_streamed(
        &indexed(),
        feed(&all, geoms),
        |_| Vec::new(),
        &spill_in(root.path(), 4096),
        &CancelToken::new(),
        &mut |_, _| {},
        &mut sink,
    )
    .unwrap();
    assert_eq!(sink, oracle.bytes);
    assert_eq!(streamed.refused, oracle.refused);
    assert_eq!(streamed.refused.len(), 2);
}
