//! Issue #1609: TEXT, MTEXT, ATTDEF, HATCH and SOLID reach PVec's text and hatch streams, through
//! INSERTs too, and the conversion report says how many of each were mapped. Needs
//! `--features pvec-convert`.

#![cfg(feature = "pvec-convert")]

#[path = "common/pvec_1500_plan.rs"]
mod plan;

use std::fs;

use libviprs::cad::{CadSource, ItemHandle};
use libviprs::pvec::components::StreamSelection;
use libviprs::pvec::publish::open_published;
use libviprs::pvec::{
    Annotation, ArrayGrid, Availability, BlockRef, DwgProvider, EntityCursor, EntityScope,
    EntityStyle, Facet, FacetSource, LayerState, LayoutId, LayoutKind, LayoutState, ProviderCaps,
    ProviderError, RawEntity, RawGeometry, RawVertex, SourceTransform, SourceUnit, TextAnchorV,
};
use libviprs::pvec_convert::PvecConversion;
use plan::{scratch, stub};
use pvec_facade::components::{HatchStream, LineStyleStream, Stream, TextStream};

struct Notes {
    model: Vec<RawEntity>,
    caps: ProviderCaps,
}

struct Cursor(std::vec::IntoIter<RawEntity>);

impl EntityCursor for Cursor {
    fn next_entity(&mut self) -> Result<Option<RawEntity>, ProviderError> {
        Ok(self.0.next())
    }
}

fn unmapped(handle: u64, class: &str) -> RawEntity {
    RawEntity {
        style: EntityStyle::absent(),
        geometry: RawGeometry::Unmapped {
            reason: "no mapping".into(),
        },
        provenance: stub(handle, class, "0"),
    }
}

fn square(side: f64) -> Vec<RawVertex> {
    [[0.0, 0.0], [side, 0.0], [side, side], [0.0, side]]
        .map(|[x, y]| RawVertex { x, y, bulge: 0.0 })
        .to_vec()
}

fn text(position: [f64; 3], height: f64, rotation: f64, content: &str) -> Annotation {
    Annotation::Text {
        position,
        height,
        rotation,
        content: content.into(),
        normal: [0.0, 0.0, 1.0],
        width_factor: 1.0,
        oblique: 0.0,
        anchor: (0.0, TextAnchorV::Baseline),
        fit: None,
        block_width: 0.0,
        line_spacing: 1.0,
    }
}

fn fill(rings: Vec<Vec<RawVertex>>, pattern: Option<(String, f64, f64)>, rgba: u32) -> Annotation {
    Annotation::Fill {
        rings,
        elevation: 0.0,
        normal: [0.0, 0.0, 1.0],
        pattern,
        rgba,
        unread_loops: 0,
        pattern_lines: vec![],
    }
}

impl DwgProvider for Notes {
    fn probe(_: CadSource<'_>) -> Result<bool, ProviderError> {
        Ok(true)
    }

    fn open(_: CadSource<'_>) -> Result<Self, ProviderError> {
        let insert = RawEntity {
            style: EntityStyle::absent(),
            geometry: RawGeometry::Insert(BlockRef {
                block_name: "BLK".into(),
                // Turned a quarter, doubled, and moved to (100, 0), with a normal that is the Z axis
                // up to rounding.
                transform: SourceTransform::new([0.0, -2.0, 2.0, 0.0, 100.0, 0.0]).unwrap(),
                normal: [1e-17, 0.0, 1.000_000_000_000_000_2],
                grid: ArrayGrid::SINGLE,
                elevation: 0.0,
                z_scale: 1.0,
            }),
            provenance: stub(50, "INSERT", "0"),
        };
        let mut model: Vec<RawEntity> = [
            (10, "TEXT"),
            (11, "MTEXT"),
            (12, "ATTDEF"),
            (13, "HATCH"),
            (14, "HATCH"),
            (15, "SOLID"),
            (16, "ATTDEF"),
            (17, "HATCH"),
            (18, "HATCH"),
            (19, "SOLID"),
            (21, "SOLID"),
        ]
        .into_iter()
        .map(|(h, c)| unmapped(h, c))
        .collect();
        model.push(insert);
        // The one curve of the drawing, so there is geometry whatever else is carried.
        model.push(plan::line(
            1,
            "0",
            [0.0, 0.0],
            [9.0, 0.0],
            EntityStyle::absent(),
        ));
        Ok(Notes {
            model,
            caps: Facet::ALL.iter().fold(ProviderCaps::new(), |c, f| {
                c.with(*f, Availability::Reported, FacetSource::DecoderAdapter)
            }),
        })
    }

    fn name(&self) -> &'static str {
        "notes"
    }

    fn caps(&self) -> &ProviderCaps {
        &self.caps
    }

    fn annotation(&self, handle: ItemHandle) -> Option<Annotation> {
        match handle.get() {
            10 => Some(text([1.0, 2.0, 0.0], 2.5, 0.3, "Room")),
            11 => Some(text([5.0, 6.0, 0.0], 1.0, 0.0, "Hall")),
            12 => Some(text([7.0, 8.0, 0.0], 0.5, 0.0, "TAG")),
            13 => Some(fill(vec![square(4.0)], None, 0xFF00_00FF)),
            14 => Some(fill(
                vec![square(8.0), square(2.0)],
                Some(("ANSI31".into(), 0.5, 1.5)),
                0x0000_FFFF,
            )),
            15 => Some(fill(vec![square(1.0)], None, 0x00FF_00FF)),
            // A loop the provider could not read: the region is not whole, so it is not mapped.
            17 => Some(Annotation::Fill {
                rings: vec![square(3.0)],
                elevation: 0.0,
                normal: [0.0, 0.0, 1.0],
                pattern: None,
                rgba: 0,
                unread_loops: 1,
                pattern_lines: vec![],
            }),
            // A disc, as a hatch draws one: two half turns, a ring of two vertices.
            18 => Some(fill(
                vec![vec![
                    RawVertex {
                        x: 0.0,
                        y: 0.0,
                        bulge: 1.0,
                    },
                    RawVertex {
                        x: 2.0,
                        y: 0.0,
                        bulge: 1.0,
                    },
                ]],
                None,
                0x1234_56FF,
            )),
            // A SOLID far from the origin whose second corner repeats the first up to rounding
            // noise: a sliver triangle, which still has an area.
            19 => Some(fill(
                vec![
                    [
                        (50_000.0, 40_000.0),
                        (50_000.0 - 9.1e-13, 40_000.0),
                        (50_000.0 - 9.1e-13, 40_000.000_149),
                        (49_887.4, 40_000.000_149),
                    ]
                    .map(|(x, y)| RawVertex { x, y, bulge: 0.0 })
                    .to_vec(),
                ],
                None,
                0x00FF_00FF,
            )),
            // A SOLID whose corners are on one line has no area to fill.
            21 => Some(fill(
                vec![
                    [(0.0, 0.0), (1.0, -11.8), (1.0 + 1e-13, -11.8)]
                        .map(|(x, y)| RawVertex { x, y, bulge: 0.0 })
                        .to_vec(),
                ],
                None,
                0x00FF_00FF,
            )),
            20 => Some(text([1.0, 0.0, 0.0], 1.0, 0.0, "In block")),
            // 16 is an invisible ATTDEF: nothing is drawn.
            _ => None,
        }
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
        Ok(vec![LayerState {
            name: "0".into(),
            handle: None,
            off: false,
            frozen: false,
            locked: false,
            plottable: true,
            ..LayerState::default()
        }])
    }

    fn entities<'a>(
        &'a self,
        scope: &EntityScope,
    ) -> Result<Box<dyn EntityCursor + 'a>, ProviderError> {
        let items = match scope {
            EntityScope::Layout(_) => self.model.clone(),
            EntityScope::BlockDefinition { name, reached_via } if name == "BLK" => {
                let mut e = unmapped(20, "TEXT");
                e.provenance.block_path = reached_via.clone();
                vec![e]
            }
            _ => return Err(ProviderError::NoSuchScope("scope".into())),
        };
        Ok(Box::new(Cursor(items.into_iter())))
    }
}

struct Run {
    streams: Vec<Stream>,
    written: u64,
    report: libviprs::pvec::report::ConversionReport,
}

fn convert(tag: &str, annotations: bool, select: StreamSelection) -> Run {
    let dir = scratch(tag);
    let dest = dir.join("o.pvec");
    let out = PvecConversion::new(CadSource::Bytes(b"notes"), &dest)
        .unit(SourceUnit::Meters)
        .components(select)
        .annotations(annotations)
        .convert_with::<Notes>()
        .unwrap();
    let (streams, skipped) = open_published(&dest).unwrap().streams().unwrap();
    assert!(skipped.is_empty(), "{skipped:?}");
    let _ = fs::remove_dir_all(dir);
    Run {
        streams,
        written: out.written,
        report: out.report,
    }
}

fn texts(run: &Run) -> Option<TextStream> {
    let s = run
        .streams
        .iter()
        .find(|s| s.capability == TextStream::CAPABILITY)?;
    Some(TextStream::decode(&s.payload).unwrap())
}

fn hatches(run: &Run) -> Option<HatchStream> {
    let s = run
        .streams
        .iter()
        .find(|s| s.capability == HatchStream::CAPABILITY)?;
    Some(HatchStream::decode(&s.payload).unwrap())
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1609_without_the_option_nothing_is_carried() {
    let run = convert("1609-off", false, StreamSelection::ALL);
    assert_eq!(run.written, 1);
    assert!(texts(&run).is_none() && hatches(&run).is_none());
    assert!(
        run.report
            .components
            .is_none_or(|c| c.annotations.is_empty())
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1609_text_mtext_and_attdef_are_text_records() {
    let run = convert("1609-text", true, StreamSelection::ALL);
    let t = texts(&run).expect("a text stream");
    let mut got: Vec<_> = t.records.iter().map(|r| r.text.as_str()).collect();
    got.sort_unstable();
    assert_eq!(got, ["Hall", "In block", "Room", "TAG"]);
    let room = t.records.iter().find(|r| r.text == "Room").unwrap();
    assert_eq!(
        (room.x, room.y, room.height, room.rotation),
        (1.0, 2.0, 2.5, 0.3)
    );
    // Through the INSERT: (1, 0) lands on (100, 2), the height doubles and the quarter turn shows.
    let nested = t.records.iter().find(|r| r.text == "In block").unwrap();
    assert!(
        (nested.x - 100.0).abs() < 1e-9 && (nested.y - 2.0).abs() < 1e-9,
        "{nested:?}"
    );
    assert!((nested.height - 2.0).abs() < 1e-9, "{nested:?}");
    assert!(
        (nested.rotation - std::f64::consts::FRAC_PI_2).abs() < 1e-9,
        "{nested:?}"
    );
    // Every record hangs on an entity that was written.
    assert!(
        t.records
            .iter()
            .all(|r| u64::from(r.entity.index()) < run.written)
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1609_hatch_and_solid_are_hatch_records_over_boundary_entities() {
    let run = convert("1609-hatch", true, StreamSelection::ALL);
    let h = hatches(&run).expect("a hatch stream");
    assert_eq!(h.records.len(), 5);
    let pattern = h
        .records
        .iter()
        .find(|r| r.boundary.len() == 2)
        .expect("the two loop hatch");
    match &pattern.fill {
        pvec_facade::components::Fill::Pattern {
            name,
            angle,
            scale,
            rgba,
        } => {
            assert_eq!(
                (name.as_str(), *angle, *scale, *rgba),
                ("ANSI31", 0.5, 1.5, 0x0000_FFFF)
            );
        }
        other => panic!("{other:?}"),
    }
    let solids = h
        .records
        .iter()
        .filter(|r| matches!(r.fill, pvec_facade::components::Fill::Solid { .. }))
        .count();
    assert_eq!(solids, 4);
    assert!(h.records.iter().all(|r| {
        r.boundary
            .iter()
            .all(|e| u64::from(e.index()) < run.written)
    }));
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1609_anchors_and_boundaries_are_hidden_by_the_line_style_stream() {
    let run = convert("1609-hidden", true, StreamSelection::ALL);
    let style = run
        .streams
        .iter()
        .find(|s| s.capability == LineStyleStream::CAPABILITY)
        .expect("a line style stream");
    let style = LineStyleStream::decode(&style.payload).unwrap();
    // Everything but the one line is an anchor or a boundary, so none of it may draw.
    assert_eq!(style.assignments.len() as u64, run.written);
    let hidden = style
        .assignments
        .iter()
        .filter(|(_, n)| !style.styles[*n as usize].visible)
        .count() as u64;
    assert_eq!(hidden, run.written - 1);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1609_the_report_counts_each_kind() {
    let run = convert("1609-report", true, StreamSelection::ALL);
    let counts = run.report.components.unwrap().annotations;
    let n = |k: &str| counts.get(k).copied().unwrap_or(0);
    assert_eq!(n("TEXT.mapped"), 2);
    assert_eq!(n("MTEXT.mapped"), 1);
    assert_eq!(n("ATTDEF.mapped"), 1);
    assert_eq!(n("ATTDEF.unmapped"), 1);
    assert_eq!(n("HATCH.mapped"), 3);
    assert_eq!(n("HATCH.unmapped"), 1);
    assert_eq!(n("SOLID.mapped"), 2);
    assert_eq!(n("SOLID.unmapped"), 1);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1609_a_disc_and_a_sliver_are_stored_and_a_line_is_said_to_have_no_area() {
    let run = convert("1609-rings", true, StreamSelection::ALL);
    // PVec's container stores straight polylines and refuses a bulged ring, so a disc made of two
    // arcs has to reach it as a polygon, or its hatch record would lose its boundary quietly.
    assert_eq!(run.report.totals.by_fidelity["RequiresPVecCapability"], 0);
    let h = hatches(&run).expect("a hatch stream");
    let disc = h
        .records
        .iter()
        .find(|r| {
            matches!(
                r.fill,
                pvec_facade::components::Fill::Solid { rgba: 0x1234_56FF }
            )
        })
        .expect("the disc has a record");
    assert_eq!(disc.boundary.len(), 1);
    let said = run
        .report
        .entities
        .iter()
        .flat_map(|e| &e.warnings)
        .any(|w| w.contains("SOLID") && w.contains("line"));
    assert!(said, "the collapsed SOLID is reported with its reason");
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1609_without_the_line_style_stream_nothing_is_mapped() {
    let select = StreamSelection {
        line_style: false,
        ..StreamSelection::ALL
    };
    let run = convert("1609-nostyle", true, select);
    assert_eq!(run.written, 1);
    assert!(texts(&run).is_none() && hatches(&run).is_none());
}

/// A real drawing: the block `ATT` holds a plain ATTDEF (ROOMNO), a constant one (NOTE) and one
/// nobody fills in (EMPTY), and its INSERT carries a value for ROOMNO. A bare ATTDEF in model
/// space (TOP) is the one place a tag is drawn.
fn attribute_drawing() -> Vec<u8> {
    use acadrust::entities::{AttributeDefinition, AttributeEntity, Insert, Line};
    use acadrust::tables::BlockRecord;
    use acadrust::types::Vector3;
    use acadrust::{CadDocument, DwgWriter, EntityType};

    let mut doc = CadDocument::new();
    let mut record = BlockRecord::new("ATT");
    record.handle = doc.allocate_handle();
    let owner = record.handle;
    doc.block_records.add(record).unwrap();
    let mut def = |tag: &str, value: &str, constant: bool, owner| {
        let mut d = AttributeDefinition::new(tag.into(), String::new(), value.into());
        d.height = 1.0;
        d.flags.constant = constant;
        let mut e = EntityType::AttributeDefinition(d);
        if let Some(owner) = owner {
            e.common_mut().owner_handle = owner;
        }
        doc.add_entity(e).unwrap();
    };
    def("ROOMNO", "000", false, Some(owner));
    def("NOTE", "Fixed note", true, Some(owner));
    def("EMPTY", "unset", false, Some(owner));
    def("TOP", "top default", false, None);
    let mut insert = Insert::new("ATT", Vector3::new(100.0, 0.0, 0.0));
    let mut value = AttributeEntity::new("ROOMNO".into(), "101".into());
    value.height = 1.0;
    insert.attributes.push(value);
    doc.add_entity(EntityType::Insert(insert)).unwrap();
    doc.add_entity(EntityType::Line(Line::from_coords(
        0.0, 0.0, 0.0, 9.0, 0.0, 0.0,
    )))
    .unwrap();
    DwgWriter::write_to_vec(&doc).unwrap()
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1609_an_attdef_in_an_insert_draws_the_inserts_value_or_its_constant_never_its_tag() {
    let dir = scratch("1609-attdef");
    let dest = dir.join("o.pvec");
    let bytes = attribute_drawing();
    let out = PvecConversion::new(CadSource::Bytes(&bytes), &dest)
        .unit(SourceUnit::Meters)
        .components(StreamSelection::ALL)
        .annotations(true)
        .convert()
        .unwrap();
    let (streams, _) = open_published(&dest).unwrap().streams().unwrap();
    let _ = fs::remove_dir_all(dir);
    let t = streams
        .iter()
        .find(|s| s.capability == TextStream::CAPABILITY)
        .map(|s| TextStream::decode(&s.payload).unwrap())
        .expect("a text stream");
    let mut got: Vec<_> = t.records.iter().map(|r| r.text.as_str()).collect();
    got.sort_unstable();
    assert_eq!(got, ["101", "Fixed note", "TOP"]);
    let counts = out.report.components.unwrap().annotations;
    let n = |k: &str| counts.get(k).copied().unwrap_or(0);
    assert_eq!((n("ATTDEF.mapped"), n("ATTDEF.unmapped")), (3, 1));
}

// ---- #1624: texts and fills are two choices ------------------------------------------------

fn convert_with(tag: &str, texts: bool, fills: bool) -> Run {
    let dir = scratch(tag);
    let dest = dir.join("o.pvec");
    let out = PvecConversion::new(CadSource::Bytes(b"notes"), &dest)
        .unit(SourceUnit::Meters)
        .components(StreamSelection::ALL)
        .texts(texts)
        .fills(fills)
        .convert_with::<Notes>()
        .unwrap();
    let (streams, skipped) = open_published(&dest).unwrap().streams().unwrap();
    assert!(skipped.is_empty(), "{skipped:?}");
    let _ = fs::remove_dir_all(dir);
    Run {
        streams,
        written: out.written,
        report: out.report,
    }
}

fn count(run: &Run, key: &str) -> u64 {
    run.report
        .components
        .as_ref()
        .and_then(|c| c.annotations.get(key).copied())
        .unwrap_or(0)
}

fn warned(run: &Run, class: &str, needle: &str) -> bool {
    run.report
        .entities
        .iter()
        .filter(|r| r.source_class == class)
        .all(|r| r.warnings.iter().any(|w| w.contains(needle)))
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1624_texts_alone_carry_text_and_leave_hatches_and_solids_unmapped() {
    let run = convert_with("1624-texts", true, false);
    let t = texts(&run).expect("a text stream");
    let mut got: Vec<_> = t.records.iter().map(|r| r.text.as_str()).collect();
    got.sort_unstable();
    assert_eq!(got, ["Hall", "In block", "Room", "TAG"]);
    assert!(hatches(&run).is_none(), "no hatch stream without fills");
    assert_eq!(count(&run, "TEXT.mapped"), 2);
    assert_eq!(count(&run, "MTEXT.mapped"), 1);
    assert_eq!(count(&run, "ATTDEF.mapped"), 1);
    for key in ["HATCH.mapped", "SOLID.mapped"] {
        assert_eq!(count(&run, key), 0, "{key}");
    }
    assert!(
        warned(&run, "HATCH", "fills are off"),
        "HATCH has its own warning"
    );
    assert!(
        warned(&run, "SOLID", "fills are off"),
        "SOLID has its own warning"
    );
    let c = run.report.components.as_ref().unwrap();
    assert!((c.texts, c.fills) == (true, false), "{c:?}");
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1624_fills_alone_carry_hatches_and_solids_and_leave_text_unmapped() {
    let run = convert_with("1624-fills", false, true);
    let h = hatches(&run).expect("a hatch stream");
    assert_eq!(h.records.len(), 5);
    assert!(texts(&run).is_none(), "no text stream without texts");
    assert_eq!(count(&run, "HATCH.mapped"), 3);
    assert_eq!(count(&run, "SOLID.mapped"), 2);
    for key in ["TEXT.mapped", "MTEXT.mapped", "ATTDEF.mapped"] {
        assert_eq!(count(&run, key), 0, "{key}");
    }
    for class in ["TEXT", "MTEXT"] {
        assert!(
            warned(&run, class, "texts are off"),
            "{class} has its own warning"
        );
    }
    let c = run.report.components.as_ref().unwrap();
    assert!((c.texts, c.fills) == (false, true), "{c:?}");
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1624_annotations_is_shorthand_for_both() {
    let both = convert("1624-both", true, StreamSelection::ALL);
    let split = convert_with("1624-split", true, true);
    assert_eq!(both.written, split.written);
    assert_eq!(texts(&both).unwrap().records.len(), 4);
    assert_eq!(hatches(&both).unwrap().records.len(), 5);
    assert_eq!(texts(&both), texts(&split));
    assert_eq!(hatches(&both), hatches(&split));
    let c = both.report.components.as_ref().unwrap();
    assert!((c.texts, c.fills) == (true, true), "{c:?}");
    // One carrier line for the drawing, then each choice's own entities.
    let t = convert_with("1624-t", true, false);
    let f = convert_with("1624-f", false, true);
    assert_eq!(t.written + f.written, both.written + 1);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1624_neither_choice_carries_nothing() {
    let run = convert_with("1624-none", false, false);
    assert_eq!(run.written, 1);
    assert!(texts(&run).is_none() && hatches(&run).is_none());
    assert!(
        run.report
            .components
            .is_none_or(|c| c.annotations.is_empty() && !c.texts && !c.fills)
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1624_the_last_call_wins_between_annotations_and_the_split_options() {
    let dir = scratch("1624-order");
    let dest = dir.join("o.pvec");
    let out = PvecConversion::new(CadSource::Bytes(b"notes"), &dest)
        .unit(SourceUnit::Meters)
        .components(StreamSelection::ALL)
        .annotations(true)
        .fills(false)
        .convert_with::<Notes>()
        .unwrap();
    let (streams, _) = open_published(&dest).unwrap().streams().unwrap();
    let _ = fs::remove_dir_all(dir);
    let c = out.report.components.unwrap();
    assert!((c.texts, c.fills) == (true, false), "{c:?}");
    assert!(
        streams
            .iter()
            .any(|s| s.capability == TextStream::CAPABILITY)
    );
    assert!(
        !streams
            .iter()
            .any(|s| s.capability == HatchStream::CAPABILITY)
    );
}
