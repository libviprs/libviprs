//! Issue #1748: an ACAD_TABLE plots from the anonymous *T block AutoCAD wrote for it, like a
//! DIMENSION does from its block (#1658): the table is an INSERT of that block at the table's
//! insertion point, turned to its horizontal direction. A table whose block is missing says so, a
//! table inside its own block is not followed, and a table linked to a spreadsheet draws its cached
//! cells and names the spreadsheet in a note (the spreadsheet is never opened).
//!
//! Every drawing is written in memory with acadrust. Needs `--features pvec-convert`.

#![cfg(feature = "pvec-convert")]

use std::fs;
use std::path::PathBuf;

use acadrust::entities::{Line, Table, TableCell, Text};
use acadrust::objects::{ClassObject, ClassObjectData, DataLink, ObjectType};
use acadrust::tables::BlockRecord;
use acadrust::types::{Color, Handle, LineWeight, Vector3};
use acadrust::{CadDocument, DwgWriter, EntityType};
use libviprs::cad::CadSource;
use libviprs::pvec::SourceUnit;
use libviprs::pvec::components::StreamSelection;
use libviprs::pvec::dwg_acadrust::AcadrustProvider;
use libviprs::pvec::publish::open_published;
use libviprs::pvec::{DwgProvider, EntityScope, InstancePath, RawGeometry, ViewProfile};
use libviprs::pvec_convert::{PdfPlot, PvecConversion, PvecConversionOutput};
use pvec_facade::Curve;
use pvec_facade::components::TextStream;

const SHEET: &str = "Sheet A";

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("libviprs-1748-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

/// A drawing with one A3 paper layout (millimetres, 1 : 1) and a rule on it.
fn drawing() -> CadDocument {
    let mut doc = CadDocument::new();
    let layout = doc.add_layout(SHEET).expect("layout");
    let Some(ObjectType::Layout(l)) = doc.objects.get_mut(&layout) else {
        panic!("the layout object");
    };
    l.paper_size = "ISO_A3_(420.00_x_297.00_MM)".into();
    l.paper_width = 420.0;
    l.paper_height = 297.0;
    l.plot_paper_units = 1;
    l.plot_type = 5;
    l.plot_scale_numerator = 1.0;
    l.plot_scale_denominator = 1.0;
    l.plot_rotation = 0;
    l.plot_margin_left = 0.0;
    l.plot_margin_bottom = 0.0;
    l.plot_origin_x = 0.0;
    l.plot_origin_y = 0.0;
    l.plot_flags.print_lineweights = true;
    let mut rule = Line::from_coords(10.0, 10.0, 0.0, 60.0, 10.0, 0.0);
    rule.common.color = Color::Index(7);
    rule.common.line_weight = LineWeight::Value(25);
    doc.add_entity_to_layout(EntityType::Line(rule), SHEET)
        .expect("a line");
    doc
}

fn convert(bytes: &[u8], tag: &str) -> (PvecConversionOutput, Vec<Vec<[f64; 2]>>, Vec<String>) {
    let dir = scratch(tag);
    let dest = dir.join("sheet.pvec");
    let out = PvecConversion::new(CadSource::Bytes(bytes), &dest)
        .view_profile(ViewProfile::print_profile(SHEET))
        .components(StreamSelection {
            line_style: true,
            ..StreamSelection::NONE
        })
        .texts(true)
        .convert()
        .unwrap_or_else(|e| panic!("the sheet converts: {e:?}"));
    let reader = open_published(&dest).unwrap();
    let (streams, _) = reader.streams().unwrap();
    let curves = reader
        .entities()
        .unwrap()
        .into_iter()
        .map(|(_, c)| ends(&c))
        .collect();
    let texts = streams
        .iter()
        .find(|s| s.capability == TextStream::CAPABILITY)
        .map(|s| TextStream::decode(&s.payload).unwrap().records)
        .unwrap_or_default()
        .into_iter()
        .map(|r| r.text)
        .collect();
    let _ = fs::remove_dir_all(dir);
    (out, curves, texts)
}

/// The vertices of a polyline and the two ends of a straight line.
fn ends(c: &Curve) -> Vec<[f64; 2]> {
    use pvec_geometry::Curve2d;
    match c {
        Curve::Polyline(p) => p.vertices().iter().map(|v| [v.x, v.y]).collect(),
        Curve::Trimmed(t) => {
            let d = t.domain();
            [d.lo(), d.hi()]
                .iter()
                .filter_map(|u| t.eval(*u).ok())
                .map(|p| [p.x, p.y])
                .collect()
        }
        other => panic!("a straight line, not {other:?}"),
    }
}

fn plot(bytes: &[u8], tag: &str) -> Vec<String> {
    let dir = scratch(tag);
    let out = PdfPlot::new(CadSource::Bytes(bytes), &dir.join("out.pdf"))
        .unit(SourceUnit::Millimeters)
        .view_profile(ViewProfile::print_profile(SHEET))
        .layouts([SHEET])
        .texts(true)
        .fills(true)
        .convert_with::<AcadrustProvider>()
        .unwrap_or_else(|e| panic!("the sheet plots: {e:?}"));
    let _ = fs::remove_dir_all(dir);
    out.notes
}

fn sheet_notes(out: &PvecConversionOutput) -> Vec<String> {
    out.report
        .sheet
        .as_ref()
        .expect("a sheet section")
        .notes
        .clone()
}

fn near(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-6
}

/// Whether some curve passes through `p`.
fn through(curves: &[Vec<[f64; 2]>], p: [f64; 2]) -> bool {
    curves
        .iter()
        .flatten()
        .any(|v| near(v[0], p[0]) && near(v[1], p[1]))
}

/// The block `name` with the frame of a 30 by 10 table (its upper-left corner at the origin) and the
/// text "Qty" in its first cell; its record's handle.
fn t_block(doc: &mut CadDocument, name: &str) -> Handle {
    let mut record = BlockRecord::new(name);
    record.handle = doc.allocate_handle();
    let owner = record.handle;
    doc.block_records.add(record).unwrap();
    let mut add = |mut e: EntityType| {
        e.common_mut().owner_handle = owner;
        doc.add_entity(e).unwrap();
    };
    for (a, b) in [
        ([0.0, 0.0], [30.0, 0.0]),
        ([0.0, 0.0], [0.0, -10.0]),
        ([30.0, 0.0], [30.0, -10.0]),
        ([0.0, -10.0], [30.0, -10.0]),
    ] {
        add(EntityType::Line(Line::from_coords(
            a[0], a[1], 0.0, b[0], b[1], 0.0,
        )));
    }
    add(EntityType::Text(
        Text::with_value("Qty", Vector3::new(2.0, -6.0, 0.0)).with_height(2.0),
    ));
    owner
}

/// A table at (100, 200) on the sheet that names `block` (and its record, when it has one).
fn table(block: &str, record: Option<Handle>) -> Table {
    let mut t = Table::new(Vector3::new(100.0, 200.0, 0.0), 1, 2);
    t.block_name = block.to_string();
    t.block_record_handle = record;
    t.rows[0].cells[0] = TableCell::text("Qty");
    t
}

fn write(mut doc: CadDocument, tables: Vec<Table>) -> Vec<u8> {
    for t in tables {
        doc.add_entity_to_layout(EntityType::Table(Box::new(t)), SHEET)
            .expect("the table");
    }
    DwgWriter::write_to_vec(&doc).expect("write")
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1748_table_drawn_from_t_block() {
    let mut doc = drawing();
    let record = t_block(&mut doc, "*T1");
    let bytes = write(doc, vec![table("*T1", Some(record))]);
    let (out, curves, texts) = convert(&bytes, "table");
    // The frame sits on the table's insertion point: its upper-left corner is (100, 200).
    for p in [
        [100.0, 200.0],
        [130.0, 200.0],
        [100.0, 190.0],
        [130.0, 190.0],
    ] {
        assert!(through(&curves, p), "no curve through {p:?}: {curves:?}");
    }
    // The rule, the four lines of the frame and the anchor line the text "Qty" hangs on.
    assert_eq!(curves.len(), 6, "{curves:?}");
    assert_eq!(texts, ["Qty"]);
    let counted = out
        .report
        .components
        .as_ref()
        .and_then(|c| c.annotations.get("ACAD_TABLE.expanded").copied());
    assert_eq!(
        counted,
        Some(1),
        "the table has no row of its own, the report counts it"
    );
    assert!(
        !out.report
            .entities
            .iter()
            .any(|r| r.source_class == "ACAD_TABLE"),
        "an expanded table has no row"
    );
    let notes = sheet_notes(&out);
    assert!(
        !notes.iter().any(|n| n.starts_with("table-")),
        "nothing to say about a table that drew: {notes:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1748_table_found_by_its_record_when_the_name_is_not_stored() {
    let mut doc = drawing();
    let record = t_block(&mut doc, "*T7");
    let bytes = write(doc, vec![table("", Some(record))]);
    let (_, curves, _) = convert(&bytes, "table-by-handle");
    assert!(through(&curves, [130.0, 190.0]), "{curves:?}");
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1748_table_turned_by_its_horizontal_direction() {
    let mut doc = drawing();
    let record = t_block(&mut doc, "*T1");
    let mut t = table("*T1", Some(record));
    // The table's x axis points along +y: the 30 mm top edge runs from (100, 200) up to (100, 230).
    t.horizontal_direction = Vector3::new(0.0, 1.0, 0.0);
    let (_, curves, _) = convert(&write(doc, vec![t]), "table-turned");
    assert!(through(&curves, [100.0, 230.0]), "{curves:?}");
    assert!(
        through(&curves, [110.0, 230.0]),
        "the 10 mm edge turns to -x: {curves:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1748_table_inside_own_block_guarded() {
    let mut doc = drawing();
    let record = t_block(&mut doc, "*T1");
    // The block holds a table that names the block itself, and one that names a block holding a
    // table that names *T1 back.
    let second = t_block(&mut doc, "*T2");
    let mut put = |t: Table, owner: Handle| {
        let mut e = EntityType::Table(Box::new(t));
        e.common_mut().owner_handle = owner;
        doc.add_entity(e).unwrap();
    };
    put(table("*T1", Some(record)), record);
    put(table("*T2", Some(second)), record);
    put(table("*T1", Some(record)), second);
    let bytes = write(doc, vec![table("*T1", Some(record))]);
    let (out, curves, _) = convert(&bytes, "table-nested");
    // *T1 holds four lines and *T2 four more: the outer table expands *T1, and the table inside it
    // that names *T2 is not followed.
    assert_eq!(
        curves.len(),
        6,
        "only the outer table's own block is drawn: {curves:?}"
    );
    let inner: Vec<_> = out
        .report
        .entities
        .iter()
        .filter(|r| r.source_class == "ACAD_TABLE")
        .collect();
    assert_eq!(
        inner.len(),
        2,
        "the two tables inside the block keep a row: {inner:?}"
    );
    for row in inner {
        assert_eq!(row.reason.as_deref(), Some("unmapped-source-class"));
    }
    // And the cursor says why: inside the block of the table that placed it, a table is not followed.
    let provider = AcadrustProvider::open(CadSource::Bytes(&bytes)).unwrap();
    let layout = provider
        .layouts()
        .unwrap()
        .into_iter()
        .find(|l| l.name == SHEET)
        .unwrap()
        .id;
    let outer = provider
        .entities(&EntityScope::Layout(layout))
        .unwrap()
        .collect_all()
        .unwrap()
        .into_iter()
        .find(|e| e.provenance.class_name == "ACAD_TABLE")
        .expect("the outer table");
    assert!(
        matches!(&outer.geometry, RawGeometry::Insert(b) if b.block_name == "*T1"),
        "{:?}",
        outer.geometry
    );
    let inside = EntityScope::BlockDefinition {
        name: "*T1".into(),
        reached_via: InstancePath::root().child("*T1", outer.provenance.handle.unwrap()),
    };
    let nested: Vec<_> = provider
        .entities(&inside)
        .unwrap()
        .collect_all()
        .unwrap()
        .into_iter()
        .filter(|e| e.provenance.class_name == "ACAD_TABLE")
        .collect();
    assert_eq!(nested.len(), 2);
    for e in nested {
        assert!(
            matches!(&e.geometry, RawGeometry::Unmapped { reason }
                if reason.contains("a table inside a table's block is not expanded")),
            "{:?}",
            e.geometry
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1748_missing_t_block_noted() {
    let mut doc = drawing();
    let _ = &mut doc;
    let bytes = write(doc, vec![table("*T9", None)]);
    let (out, curves, texts) = convert(&bytes, "table-missing");
    assert_eq!(curves.len(), 1, "only the rule: {curves:?}");
    assert!(texts.is_empty());
    assert!(
        sheet_notes(&out).iter().any(|n| n == "table-block-missing"),
        "{:?}",
        sheet_notes(&out)
    );
    let row = out
        .report
        .entities
        .iter()
        .find(|r| r.source_class == "ACAD_TABLE")
        .expect("the table keeps a row");
    assert_eq!(row.reason.as_deref(), Some("unmapped-source-class"));
    // The PDF plot says the same, once.
    let notes = plot(&bytes, "table-missing-pdf");
    assert_eq!(
        notes
            .iter()
            .filter(|n| n.starts_with("table-block-missing"))
            .count(),
        1,
        "{notes:?}"
    );
}

/// A table whose first cell is linked to `connection`.
fn linked(doc: &mut CadDocument, block: &str, connection: &str) -> Table {
    let record = t_block(doc, block);
    let handle = doc.allocate_handle();
    let mut object = ClassObject::new(ClassObjectData::DataLink(Box::new(DataLink {
        data_adapter: "AcExcel".to_string(),
        description: "Quantities".to_string(),
        connection_string: connection.to_string(),
        option: 2,
        ..DataLink::default()
    })));
    object.handle = handle;
    object.owner = doc.header.named_objects_dict_handle;
    doc.objects.insert(handle, ObjectType::ClassObject(object));
    let mut t = table(block, Some(record));
    t.rows[0].cells[0].has_linked_data = true;
    t.rows[0].cells[0].data_link_handle = Some(handle);
    t
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1748_datalink_noted_with_source() {
    let mut doc = drawing();
    let a = linked(
        &mut doc,
        "*T1",
        "C:\\Projects\\Costs\\quantities.xlsx!Sheet1!A1:C5",
    );
    // A second table linked to the same file adds nothing; one linked to another file adds a note.
    let b = linked(
        &mut doc,
        "*T2",
        "C:\\Projects\\Costs\\quantities.xlsx!Sheet2!A1:C5",
    );
    let c = linked(&mut doc, "*T3", "D:\\Other\\rates.xlsx");
    let bytes = write(doc, vec![a, b, c]);
    let (out, curves, texts) = convert(&bytes, "table-link");
    assert_eq!(
        curves.len(),
        16,
        "the rule and three frames with their text: {curves:?}"
    );
    assert_eq!(texts.len(), 3, "the cached cells draw: {texts:?}");
    let notes = sheet_notes(&out);
    let links: Vec<&String> = notes
        .iter()
        .filter(|n| n.starts_with("table-data-link"))
        .collect();
    assert_eq!(
        links,
        [
            "table-data-link quantities.xlsx",
            "table-data-link rates.xlsx"
        ],
        "{notes:?}"
    );
    let pdf = plot(&bytes, "table-link-pdf");
    assert!(
        pdf.contains(&"table-data-link quantities.xlsx".to_string()),
        "{pdf:?}"
    );
}
