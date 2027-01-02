#![cfg(feature = "pvec-raster-thumbnail")]

use std::f64::consts::FRAC_PI_4;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};

use acadrust::entities::{
    BoundaryEdge, BoundaryPath, BoundaryPathFlags, Hatch, HatchPattern, HatchPatternLine,
    PolylineEdge,
};
use acadrust::objects::ObjectType;
use acadrust::types::{Color, Vector2};
use acadrust::{CadDocument, DwgWriter, EntityType};
use libviprs::cad::CadSource;
use libviprs::pvec::components::StreamSelection;
use libviprs::pvec::dwg_acadrust::AcadrustProvider;
use libviprs::pvec::thumbnail::HATCH_SOLID_SPACING_PX;
use libviprs::pvec::{SourceUnit, ViewProfile};
use libviprs::pvec_convert::PvecConversion;

const SHEET: &str = "A3";
const WIDTH_PX: u32 = 1200;
const SIDE_MM: f64 = 100.0;
const ORIGIN_MM: f64 = 100.0;
const HOLE_MM: f64 = 40.0;

fn scratch(tag: &str) -> PathBuf {
    static NEXT: AtomicU32 = AtomicU32::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!(
        "libviprs-1989-solid-{tag}-{}-{n}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn ring(x0: f64, side: f64) -> BoundaryPath {
    let mut edge = PolylineEdge::new(
        vec![
            Vector2::new(x0, x0),
            Vector2::new(x0 + side, x0),
            Vector2::new(x0 + side, x0 + side),
            Vector2::new(x0, x0 + side),
        ],
        true,
    );
    edge.is_closed = true;
    let mut path = BoundaryPath::with_flags(BoundaryPathFlags::from_bits(2));
    path.add_edge(BoundaryEdge::Polyline(edge));
    path
}

fn family(angle: f64, step_mm: f64) -> HatchPatternLine {
    HatchPatternLine {
        angle,
        base_point: Vector2::new(0.0, 0.0),
        offset: Vector2::new(0.0, step_mm),
        dash_lengths: Vec::new(),
    }
}

fn patterned(name: &str, families: Vec<HatchPatternLine>, colour: u8, hole: bool) -> EntityType {
    let mut p = HatchPattern::new(name);
    for f in families {
        p.add_line(f);
    }
    let mut h = Hatch::with_pattern(p);
    h.common.color = Color::Index(colour);
    h.add_path(ring(ORIGIN_MM, SIDE_MM));
    if hole {
        h.add_path(ring(ORIGIN_MM + (SIDE_MM - HOLE_MM) / 2.0, HOLE_MM));
    }
    EntityType::Hatch(Box::new(h))
}

fn solid(colour: u8, hole: bool) -> EntityType {
    let mut h = Hatch::solid();
    h.common.color = Color::Index(colour);
    h.add_path(ring(ORIGIN_MM, SIDE_MM));
    if hole {
        h.add_path(ring(ORIGIN_MM + (SIDE_MM - HOLE_MM) / 2.0, HOLE_MM));
    }
    EntityType::Hatch(Box::new(h))
}

struct Picture {
    width: usize,
    height: usize,
    coverage: Vec<f64>,
}

fn draw(tag: &str, entity: EntityType) -> Picture {
    let mut doc = CadDocument::new();
    doc.add_layout(SHEET).unwrap();
    let Some(ObjectType::Layout(l)) = doc
        .objects
        .values_mut()
        .find(|o| matches!(o, ObjectType::Layout(l) if l.name == SHEET))
    else {
        panic!("the layout object");
    };
    l.paper_size = "ISO_A3_(420.00_x_297.00_MM)".into();
    l.paper_width = 420.0;
    l.paper_height = 297.0;
    l.plot_paper_units = 1;
    l.plot_type = 5;
    l.plot_scale_numerator = 1.0;
    l.plot_scale_denominator = 1.0;
    doc.add_entity_to_layout(entity, SHEET).unwrap();
    let bytes = DwgWriter::write_to_vec(&doc).unwrap();
    let dir = scratch(tag);
    let out = PvecConversion::new(CadSource::Bytes(&bytes), &dir.join("sheet.pvec"))
        .unit(SourceUnit::Millimeters)
        .view_profile(ViewProfile::print_profile(SHEET))
        .components(StreamSelection::ALL)
        .fills(true)
        .thumbnail(WIDTH_PX)
        .convert_with::<AcadrustProvider>()
        .unwrap();
    let _ = fs::remove_dir_all(dir);
    let png = out.thumbnail.expect("a thumbnail was asked for");
    let img = image::load_from_memory(&png).unwrap().to_luma8();
    Picture {
        width: img.width() as usize,
        height: img.height() as usize,
        coverage: img.pixels().map(|p| f64::from(255 - p[0])).collect(),
    }
}

impl Picture {
    fn bounds(&self) -> [usize; 4] {
        let mut b = [usize::MAX, usize::MAX, 0, 0];
        for y in 0..self.height {
            for x in 0..self.width {
                if self.coverage[y * self.width + x] > 10.0 {
                    b = [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)];
                }
            }
        }
        assert!(b[0] != usize::MAX, "the picture has ink");
        b
    }

    fn px_per_mm(&self) -> f64 {
        let b = self.bounds();
        (b[2] - b[0] + 1) as f64 / SIDE_MM
    }

    fn mean_at(&self, fx: f64, fy: f64, half_mm: f64) -> f64 {
        let b = self.bounds();
        let scale = self.px_per_mm();
        let cx = b[0] as f64 + fx * (b[2] - b[0] + 1) as f64;
        let cy = b[1] as f64 + fy * (b[3] - b[1] + 1) as f64;
        let half = half_mm * scale;
        let mut sum = 0.0;
        let mut n = 0.0;
        for y in (cy - half) as usize..=(cy + half) as usize {
            for x in (cx - half) as usize..=(cx + half) as usize {
                sum += self.coverage[y * self.width + x];
                n += 1.0;
            }
        }
        sum / n
    }

    fn centre(&self) -> f64 {
        self.mean_at(0.5, 0.5, 10.0)
    }
}

fn calibrated_px_per_mm() -> f64 {
    draw("calibrate", solid(7, false)).px_per_mm()
}

fn tint_for(spacing_px: f64) -> f64 {
    255.0 * (1.0 / spacing_px).clamp(0.08, 0.5)
}

fn ansi31(spacing_px: f64, colour: u8, hole: bool) -> EntityType {
    patterned(
        "ANSI31",
        vec![family(FRAC_PI_4, spacing_px / calibrated_px_per_mm())],
        colour,
        hole,
    )
}

const OVER: [f64; 3] = [0.6, 1.2, 1.9];
const UNDER: [f64; 3] = [2.1, 3.0, 6.0];

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1989_a_hatch_denser_than_the_threshold_comes_out_solid_ink() {
    for spacing in OVER {
        let pic = draw("over", ansi31(spacing, 1, false));
        let got = pic.centre();
        assert!(
            got >= 254.0,
            "lines {spacing} px apart: coverage {got}, wanted solid ink"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1989_a_hatch_sparser_than_the_threshold_keeps_its_tint() {
    for spacing in UNDER {
        let pic = draw("under", ansi31(spacing, 1, false));
        let got = pic.centre();
        let want = tint_for(spacing);
        assert!(
            (got - want).abs() <= 13.0,
            "lines {spacing} px apart: coverage {got}, wanted the tint {want}"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1989_the_switch_sits_at_two_pixels_between_lines() {
    let switched = |spacing: f64| draw("switch", ansi31(spacing, 1, false)).centre() >= 254.0;
    assert!(switched(1.95), "1.95 px apart is solid");
    assert!(!switched(2.05), "2.05 px apart is not");
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1989_the_solid_is_the_same_whatever_colour_the_hatch_has() {
    for colour in [1u8, 3, 5, 7, 250] {
        let pic = draw("colour", ansi31(1.5, colour, false));
        let got = pic.centre();
        assert!(
            got >= 254.0,
            "colour {colour}: coverage {got}, wanted solid ink"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1989_a_dense_hatch_with_a_hole_is_solid_around_the_hole_and_paper_in_it() {
    let pic = draw("hole-over", ansi31(1.5, 1, true));
    let ring_band = pic.mean_at(0.15, 0.5, 4.0);
    assert!(
        ring_band >= 254.0,
        "the ring of the hatch: coverage {ring_band}, wanted solid ink"
    );
    let hole = pic.mean_at(0.5, 0.5, 8.0);
    assert!(hole <= 1.0, "the hole stays paper: coverage {hole}");
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1989_a_sparse_hatch_with_a_hole_keeps_its_tint_and_its_hole() {
    let pic = draw("hole-under", ansi31(4.0, 1, true));
    let ring_band = pic.mean_at(0.15, 0.5, 4.0);
    let want = tint_for(4.0);
    assert!(
        (ring_band - want).abs() <= 13.0,
        "the ring: coverage {ring_band}, wanted {want}"
    );
    let hole = pic.mean_at(0.5, 0.5, 8.0);
    assert!(hole <= 1.0, "the hole stays paper: coverage {hole}");
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1989_the_closest_family_decides_when_a_pattern_has_several() {
    let scale = calibrated_px_per_mm();
    let two = |dense_px: f64| {
        patterned(
            "CUSTOM",
            vec![
                family(FRAC_PI_4, 8.0 / scale),
                family(3.0 * FRAC_PI_4, dense_px / scale),
            ],
            1,
            false,
        )
    };
    let dense = draw("two-over", two(1.5)).centre();
    assert!(
        dense >= 254.0,
        "one family 1.5 px apart: coverage {dense}, wanted solid ink"
    );
    let sparse = draw("two-under", two(4.0)).centre();
    let want = tint_for(4.0);
    assert!(
        (sparse - want).abs() <= 13.0,
        "closest family 4 px: coverage {sparse}, wanted {want}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1989_a_pattern_named_solid_is_solid_ink() {
    let pic = draw("named-solid", patterned("SOLID", Vec::new(), 1, false));
    let got = pic.centre();
    assert!(
        got >= 254.0,
        "a SOLID pattern: coverage {got}, wanted solid ink"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1989_a_plain_solid_hatch_stays_solid_ink() {
    let pic = draw("plain-solid", solid(3, false));
    let got = pic.centre();
    assert!(got >= 254.0, "a solid hatch: coverage {got}");
}

#[test]
fn issue_1989_the_solid_threshold_is_two_pixels_between_lines() {
    assert_eq!(HATCH_SOLID_SPACING_PX, 2.0);
}
