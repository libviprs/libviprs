#![cfg(feature = "pvec-convert")]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use acadrust::entities::{Insert, Line, MText, Table, Text, TextHorizontalAlignment, Viewport};
use acadrust::objects::ObjectType;
use acadrust::tables::{BlockRecord, TextStyle};
use acadrust::{CadDocument, DwgWriter, EntityType, Vector3};
use libviprs::cad::CadSource;
use libviprs::pvec::components::StreamSelection;
use libviprs::pvec::publish::open_published;
use libviprs::pvec::{SourceUnit, ViewProfile};
use libviprs::pvec_convert::PvecConversion;
use pvec_facade::Curve;
use pvec_facade::components::TextStream;

struct Carried {
    text: String,
    x: f64,
    y: f64,
    height: f64,
    advance: f64,
}

fn carried(path: &Path) -> Vec<Carried> {
    let reader = open_published(path).unwrap();
    let (streams, _) = reader.streams().unwrap();
    let stream = streams
        .iter()
        .find(|s| s.capability == TextStream::CAPABILITY)
        .expect("a text stream");
    let entities = reader.entities().unwrap();
    TextStream::decode(&stream.payload)
        .unwrap()
        .records
        .into_iter()
        .map(|record| {
            let advance =
                entities
                    .iter()
                    .find(|(id, _)| *id == record.entity)
                    .map_or(0.0, |(_, curve)| match curve {
                        Curve::Polyline(p) => {
                            let v = p.vertices();
                            let (a, z) = (&v[0], &v[v.len() - 1]);
                            (z.x - a.x).hypot(z.y - a.y)
                        }
                        other => panic!("a text anchor is a polyline, not {other:?}"),
                    });
            Carried {
                text: record.text,
                x: record.x,
                y: record.y,
                height: record.height,
                advance,
            }
        })
        .collect()
}

static RUNS: AtomicUsize = AtomicUsize::new(0);

fn scratch() -> PathBuf {
    let run = RUNS.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("libviprs-2388b-{}-{run}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn convert(doc: &CadDocument, sheet: bool) -> Vec<Carried> {
    let bytes = DwgWriter::write_to_vec(doc).unwrap();
    let dir = scratch();
    let dest = dir.join("o.pvec");
    let mut job = PvecConversion::new(CadSource::Bytes(&bytes), &dest)
        .unit(SourceUnit::Millimeters)
        .components(StreamSelection {
            line_style: true,
            ..StreamSelection::NONE
        })
        .annotations(true);
    if sheet {
        job = job.view_profile(ViewProfile::print_profile("Sheet A"));
    }
    job.convert().unwrap();
    let out = carried(&dest);
    let _ = fs::remove_dir_all(dir);
    out
}

fn find<'a>(all: &'a [Carried], text: &str) -> Option<&'a Carried> {
    all.iter().find(|c| c.text == text)
}

fn height_of(all: &[Carried], text: &str) -> f64 {
    find(all, text).map_or(f64::NAN, |c| c.height)
}

fn say(case: &str, dwg: f64, pvec: f64) {
    eprintln!("CASE|{case}|{dwg}|{pvec}");
}

fn near(got: f64, want: f64) -> bool {
    (got - want).abs() < 1e-6 * want.abs().max(1.0)
}

fn frame(doc: &mut CadDocument) {
    doc.add_entity(EntityType::Line(Line::from_points(
        Vector3::new(-10.0, -10.0, 0.0),
        Vector3::new(400.0, 150.0, 0.0),
    )))
    .unwrap();
}

fn block(doc: &mut CadDocument, name: &str) -> acadrust::Handle {
    let mut record = BlockRecord::new(name);
    record.handle = doc.allocate_handle();
    let owner = record.handle;
    doc.block_records.add(record).unwrap();
    owner
}

fn mtext(value: &str, at: [f64; 2], height: f64) -> MText {
    MText::with_value(value, Vector3::new(at[0], at[1], 0.0)).with_height(height)
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_2388_an_mtext_keeps_its_own_height_whatever_its_style_says() {
    let mut doc = CadDocument::new();
    frame(&mut doc);
    let mut big = TextStyle::new("BIG10");
    big.height = 10.0;
    doc.text_styles.add(big).unwrap();
    let mut zero = TextStyle::new("ZERO");
    zero.height = 0.0;
    doc.text_styles.add(zero).unwrap();
    for (value, at, style) in [
        ("Plain", [0.0, 0.0], "Standard"),
        ("Big", [0.0, 20.0], "BIG10"),
        ("Zero", [0.0, 40.0], "ZERO"),
    ] {
        let mut m = mtext(value, at, 2.5);
        m.style = style.into();
        doc.add_entity(EntityType::MText(Box::new(m))).unwrap();
    }
    let all = convert(&doc, false);
    for value in ["Plain", "Big", "Zero"] {
        say(
            &format!("MTEXT 2.5, style {value}"),
            2.5,
            height_of(&all, value),
        );
        assert!(near(height_of(&all, value), 2.5), "{value}");
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_2388_an_mtext_with_a_height_code_over_all_its_text_is_drawn_at_that_height() {
    let mut doc = CadDocument::new();
    frame(&mut doc);
    for (value, at) in [
        (r"\H0.5x;Rel", [0.0, 0.0]),
        (r"\H2.5;Abs", [0.0, 20.0]),
        (r"{\H0.5x;Grp}", [0.0, 40.0]),
        (r"{\fArial|b0|i0|c0|p34;\H0.25x;Fnt}", [0.0, 60.0]),
    ] {
        doc.add_entity(EntityType::MText(Box::new(mtext(value, at, 10.0))))
            .unwrap();
    }
    let all = convert(&doc, false);
    for (value, want) in [("Rel", 5.0), ("Abs", 2.5), ("Grp", 5.0), ("Fnt", 2.5)] {
        say(
            &format!("MTEXT 10 with a height code, {value}"),
            want,
            height_of(&all, value),
        );
        assert!(
            near(height_of(&all, value), want),
            "{value}: {}",
            height_of(&all, value)
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_2388_an_mtext_with_a_height_code_over_part_of_its_text_is_drawn_at_the_height_most_of_it_has()
 {
    let mut doc = CadDocument::new();
    frame(&mut doc);
    doc.add_entity(EntityType::MText(Box::new(mtext(
        r"Revision {\H0.5x;a}",
        [0.0, 0.0],
        10.0,
    ))))
    .unwrap();
    doc.add_entity(EntityType::MText(Box::new(mtext(
        r"\H0.5x;Drawing {\H2x;a}",
        [0.0, 20.0],
        10.0,
    ))))
    .unwrap();
    let all = convert(&doc, false);
    for (value, want) in [("Revision a", 10.0), ("Drawing a", 5.0)] {
        say(
            &format!("MTEXT 10 with a height code over part of it, {value}"),
            want,
            height_of(&all, value),
        );
        assert!(
            near(height_of(&all, value), want),
            "{value}: {}",
            height_of(&all, value)
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_2388_a_table_draws_its_cells_at_the_heights_its_block_has() {
    let mut doc = CadDocument::new();
    frame(&mut doc);
    let owner = block(&mut doc, "*T1");
    for (value, at, height) in [
        ("Revisions", [0.0, 40.0], 3.5),
        ("No.", [2.0, 30.0], 2.5),
        ("Date", [20.0, 30.0], 2.5),
        (r"\H0.5x;Notes", [50.0, 30.0], 5.0),
    ] {
        let mut m = mtext(value, at, height);
        m.common.owner_handle = owner;
        doc.add_entity(EntityType::MText(Box::new(m))).unwrap();
    }
    let mut table = Table::new(Vector3::new(100.0, 50.0, 0.0), 2, 3);
    table.block_name = "*T1".into();
    doc.add_entity(EntityType::Table(Box::new(table))).unwrap();
    let all = convert(&doc, false);
    for (value, want) in [
        ("Revisions", 3.5),
        ("No.", 2.5),
        ("Date", 2.5),
        ("Notes", 2.5),
    ] {
        say(
            &format!("ACAD_TABLE block cell {value}"),
            want,
            height_of(&all, value),
        );
        assert!(
            near(height_of(&all, value), want),
            "{value}: {}",
            height_of(&all, value)
        );
    }
    let revisions = find(&all, "Revisions").unwrap();
    assert!(near(revisions.x, 100.0) && revisions.y < 90.0 && revisions.y > 90.0 - 2.0 * 3.5);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_2388_a_text_in_a_block_with_unequal_scales_is_drawn_at_the_height_the_y_scale_gives() {
    let mut doc = CadDocument::new();
    frame(&mut doc);
    let owner = block(&mut doc, "UNEVEN");
    for (value, at) in [("Up", [0.0, 0.0]), ("Down", [0.0, 5.0])] {
        let mut t = Text::with_value(value, Vector3::new(at[0], at[1], 0.0)).with_height(2.0);
        t.common.owner_handle = owner;
        doc.add_entity(EntityType::Text(t)).unwrap();
    }
    doc.add_entity(EntityType::Insert(
        Insert::new("UNEVEN", Vector3::new(100.0, 0.0, 0.0)).with_scale(4.0, 1.25, 1.0),
    ))
    .unwrap();
    let all = convert(&doc, false);
    say("TEXT 2 in a block at x4 y1.25", 2.5, height_of(&all, "Up"));
    assert!(near(height_of(&all, "Up"), 2.5));
    let up = find(&all, "Up").unwrap();
    let plain = 2.0 * 4.0 * 0.716;
    assert!(up.advance > plain, "{}", up.advance);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_2388_a_text_with_a_fixed_height_style_in_either_font_family_has_its_own_height() {
    let mut doc = CadDocument::new();
    frame(&mut doc);
    let mut shx = TextStyle::new("SHX10");
    shx.height = 10.0;
    shx.font_file = "txt.shx".into();
    doc.text_styles.add(shx).unwrap();
    let mut ttf = TextStyle::new("TTF10");
    ttf.height = 10.0;
    ttf.font_file = "arial.ttf".into();
    ttf.true_type_font = "Arial".into();
    doc.text_styles.add(ttf).unwrap();
    for (value, at, style) in [("Shx", [0.0, 0.0], "SHX10"), ("Ttf", [0.0, 20.0], "TTF10")] {
        let mut t = Text::with_value(value, Vector3::new(at[0], at[1], 0.0)).with_height(2.5);
        t.style = style.into();
        doc.add_entity(EntityType::Text(t)).unwrap();
    }
    let all = convert(&doc, false);
    for value in ["Shx", "Ttf"] {
        say(
            &format!("TEXT 2.5 in a fixed 10 style, {value}"),
            2.5,
            height_of(&all, value),
        );
        assert!(near(height_of(&all, value), 2.5), "{value}");
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_2388_a_model_text_through_a_viewport_is_drawn_at_the_height_the_viewport_scale_gives() {
    let mut doc = CadDocument::new();
    frame(&mut doc);
    doc.add_entity(EntityType::Text(
        Text::with_value("Scaled", Vector3::new(0.0, 0.0, 0.0)).with_height(125.0),
    ))
    .unwrap();
    doc.add_entity(EntityType::MText(Box::new(mtext(
        "Mscaled",
        [0.0, 500.0],
        125.0,
    ))))
    .unwrap();
    let layout = doc.add_layout("Sheet A").unwrap();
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
    let mut vp = Viewport::with_size(Vector3::new(200.0, 150.0, 0.0), 100.0, 80.0);
    vp.id = 2;
    vp.view_center = Vector3::new(0.0, 250.0, 0.0);
    vp.view_target = Vector3::new(0.0, 250.0, 0.0);
    vp.view_height = 4000.0;
    doc.add_entity_to_layout(EntityType::Viewport(Box::new(vp)), "Sheet A")
        .unwrap();
    let all = convert(&doc, true);
    for value in ["Scaled", "Mscaled"] {
        say(
            &format!("model text 125 through a 1:50 viewport, {value}"),
            2.5,
            height_of(&all, value),
        );
        assert!(
            near(height_of(&all, value), 2.5),
            "{value}: {}",
            height_of(&all, value)
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_2388_an_aligned_text_keeps_the_height_it_has_when_its_points_are_as_far_as_its_run() {
    let mut doc = CadDocument::new();
    frame(&mut doc);
    let natural = (0.722 + 0.556 + 0.278) / 0.716 * 2.5;
    let mut t = Text::with_value("No.", Vector3::new(0.0, 0.0, 0.0)).with_height(2.5);
    t.horizontal_alignment = TextHorizontalAlignment::Aligned;
    t.alignment_point = Some(Vector3::new(natural, 0.0, 0.0));
    doc.add_entity(EntityType::Text(t)).unwrap();
    let all = convert(&doc, false);
    say(
        "TEXT 2.5 aligned over its own run",
        2.5,
        height_of(&all, "No."),
    );
    assert!(near(height_of(&all, "No."), 2.5));
}
