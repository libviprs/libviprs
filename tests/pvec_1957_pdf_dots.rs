#![cfg(feature = "pvec-write")]

#[path = "common/pdf_images.rs"]
mod fixture;

use fixture::*;
use libviprs::pvec::PdfToPvecError;
use libviprs::pvec::pdf_page_to_pvec;
use pvec_facade::components::{LineStyleStream, StrokePaintStream, StrokeWidth};
use pvec_facade::{Curve, PvecReader};

struct Dot {
    start: [f64; 2],
    end: [f64; 2],
}

struct Converted {
    dots: Vec<Dot>,
    paint: StrokePaintStream,
    styles: LineStyleStream,
}

fn try_convert(content: &str) -> Result<Vec<u8>, PdfToPvecError> {
    let page = page(&pdf(
        doc(),
        Resources::images(Vec::new()),
        content.as_bytes(),
    ));
    pdf_page_to_pvec(&page, "test", "0")
}

fn convert(content: &str) -> Converted {
    let bytes = try_convert(content).unwrap();
    let reader = PvecReader::open(bytes).unwrap();
    let (streams, _) = reader.streams().unwrap();
    let find = |cap| streams.iter().find(|s| s.capability == cap).unwrap();
    let dots = reader
        .entities()
        .unwrap()
        .iter()
        .filter_map(|(_, curve)| match curve {
            Curve::Polyline(line) => {
                let v = line.vertices();
                Some(Dot {
                    start: [v[0].x, v[0].y],
                    end: [v[v.len() - 1].x, v[v.len() - 1].y],
                })
            }
            _ => None,
        })
        .collect();
    Converted {
        dots,
        paint: StrokePaintStream::decode(&find(StrokePaintStream::CAPABILITY).payload).unwrap(),
        styles: LineStyleStream::decode(&find(LineStyleStream::CAPABILITY).payload).unwrap(),
    }
}

fn centre(dot: &Dot) -> [f64; 2] {
    [
        (dot.start[0] + dot.end[0]) / 2.0,
        (dot.start[1] + dot.end[1]) / 2.0,
    ]
}

fn length(dot: &Dot) -> f64 {
    (dot.end[0] - dot.start[0]).hypot(dot.end[1] - dot.start[1])
}

#[test]
fn issue_1957_a_round_cap_dot_is_one_painted_entity_at_its_position() {
    let c = convert("q 1 J 2 w 20 30 m 20 30 l S Q");
    assert_eq!(c.dots.len(), 1);
    let at = centre(&c.dots[0]);
    assert!((at[0] - 20.0 / 72.0).abs() < 1e-3, "{at:?}");
    assert!((at[1] - (792.0 - 30.0) / 72.0).abs() < 1e-3, "{at:?}");
}

#[test]
fn issue_1957_a_dot_segment_is_above_the_degenerate_length_and_stays_a_dot() {
    let c = convert("1 J 2 w 20 30 m 20 30 l S");
    let len = length(&c.dots[0]);
    assert!(len > 1e-9, "NP-06 refuses a zero length segment: {len}");
    assert!(len < 2.0 / 72.0 / 8.0, "the segment must stay a dot: {len}");
}

#[test]
fn issue_1957_a_dot_keeps_the_stroke_width() {
    let c = convert("1 J 2 w 20 30 m 20 30 l S");
    let StrokeWidth::Width(w) = c.styles.styles[0].width.unwrap() else {
        panic!("explicit width expected");
    };
    assert!((w - 2.0 / 72.0).abs() < 1e-12, "{w}");
    assert!(c.styles.styles[0].visible);
}

#[test]
fn issue_1957_a_zero_width_dot_is_the_thinnest_line() {
    let c = convert("1 J 0 w 20 30 m 20 30 l S");
    assert_eq!(c.styles.styles[0].width, Some(StrokeWidth::Thinnest));
}

#[test]
fn issue_1957_a_hatch_row_has_one_entity_per_dot_in_order() {
    let row: String = (0..10)
        .map(|i| format!("{} 50 m {} 50 l S ", 10 + i * 5, 10 + i * 5))
        .collect();
    let c = convert(&format!("1 J 0 w 1 0 0 RG {row}"));
    assert_eq!(c.dots.len(), 10);
    for (i, dot) in c.dots.iter().enumerate() {
        let at = centre(dot);
        assert!(
            (at[0] - (10.0 + i as f64 * 5.0) / 72.0).abs() < 1e-3,
            "{i} {at:?}"
        );
        assert!((at[1] - (792.0 - 50.0) / 72.0).abs() < 1e-3, "{i} {at:?}");
    }
    assert_eq!(c.paint.assignments.len(), 10);
    assert_eq!(c.paint.colours, vec![0xFF0000FF]);
    assert_eq!(c.styles.styles.len(), 1);
}

#[test]
fn issue_1957_a_dot_between_lines_keeps_the_paint_of_each() {
    let c = convert("0 0 1 RG 1 J 3 w 10 10 m 90 10 l S 1 0 0 RG 40 40 m 40 40 l S");
    assert_eq!(c.dots.len(), 2);
    assert_eq!(c.paint.colours.len(), 2);
    assert_eq!(c.styles.styles.len(), 1);
}

#[test]
fn issue_1957_a_closed_single_point_subpath_with_a_round_cap_is_a_dot() {
    let c = convert("1 J 2 w 20 30 m h S");
    assert_eq!(c.dots.len(), 1);
}

#[test]
fn issue_1957_a_butt_cap_zero_length_stroke_paints_nothing() {
    assert!(matches!(
        try_convert("2 w 20 30 m 20 30 l S").unwrap_err(),
        PdfToPvecError::NoPaths
    ));
    assert!(matches!(
        try_convert("0 J 2 w 20 30 m 20 30 l S").unwrap_err(),
        PdfToPvecError::NoPaths
    ));
}

#[test]
fn issue_1957_the_cap_is_restored_by_q() {
    let c = convert("q 1 J Q 2 w 20 30 m 20 30 l S 1 J 10 10 m 50 10 l S");
    assert_eq!(c.dots.len(), 1);
}

#[test]
fn issue_1957_a_dot_outside_its_clip_is_dropped_and_one_inside_is_kept() {
    let c = convert("q 0 0 50 100 re W n 1 J 2 w 20 30 m 20 30 l S 80 30 m 80 30 l S Q");
    assert_eq!(c.dots.len(), 1);
    assert!((centre(&c.dots[0])[0] - 20.0 / 72.0).abs() < 1e-3);
}

#[test]
fn issue_1957_a_dot_under_a_scaled_ctm_lands_scaled() {
    let c = convert("1 J 1 w 2 0 0 2 0 0 cm 10 20 m 10 20 l S");
    let at = centre(&c.dots[0]);
    assert!((at[0] - 20.0 / 72.0).abs() < 1e-3, "{at:?}");
    assert!((at[1] - (792.0 - 40.0) / 72.0).abs() < 1e-3, "{at:?}");
}

#[test]
fn issue_1957_the_file_with_dots_passes_the_container_checks() {
    let row: String = (0..200)
        .map(|i| {
            format!(
                "{} {} m {} {} l S ",
                i % 90,
                i / 90 * 3 + 5,
                i % 90,
                i / 90 * 3 + 5
            )
        })
        .collect();
    let bytes = try_convert(&format!("1 J 0 w {row}")).unwrap();
    let reader = PvecReader::open(bytes).unwrap();
    assert_eq!(reader.entity_count().unwrap(), 200);
    let (streams, _) = reader.streams().unwrap();
    assert!(!streams.is_empty());
    assert_eq!(reader.entities().unwrap().len(), 200);
}

#[test]
fn issue_1957_a_dot_within_the_edge_tolerance_of_a_clip_is_kept_and_stays_inside() {
    let c = convert("q 0 0 50 100 re W n 1 J 2 w 50.00005 30 m 50.00005 30 l S Q");
    assert_eq!(c.dots.len(), 1);
    let edge = 50.0 / 72.0;
    let dot = &c.dots[0];
    assert!(
        dot.start[0] <= edge + 1e-12 && dot.end[0] <= edge + 1e-12,
        "{:?} {:?}",
        dot.start,
        dot.end
    );
    assert!(length(dot) > 1e-9);
}

#[test]
fn issue_1957_a_dot_on_the_clip_edge_does_not_leave_the_clip() {
    let c = convert("q 0 0 50 100 re W n 1 J 2 w 50 30 m 50 30 l S Q");
    assert_eq!(c.dots.len(), 1);
    let edge = 50.0 / 72.0;
    let dot = &c.dots[0];
    assert!(
        dot.start[0] <= edge + 1e-12 && dot.end[0] <= edge + 1e-12,
        "{:?} {:?}",
        dot.start,
        dot.end
    );
    assert!(length(dot) > 1e-9);
}

#[test]
fn issue_1957_a_dot_past_the_edge_tolerance_is_dropped() {
    assert!(matches!(
        try_convert("q 0 0 50 100 re W n 1 J 2 w 50.001 30 m 50.001 30 l S Q").unwrap_err(),
        PdfToPvecError::NoPaths
    ));
}

#[test]
fn issue_1957_a_dot_is_solid_whatever_the_dash_phase() {
    let c = convert("[1 3] 2 d 1 J 2 w 20 30 m 20 30 l S");
    assert_eq!(c.dots.len(), 1);
    assert!(c.styles.styles[0].dashes.is_empty());
    assert_eq!(c.styles.styles[0].phase, 0.0);
}

#[test]
fn issue_1957_a_dashed_line_keeps_its_dashes_beside_a_solid_dot() {
    let c = convert("[4 2] 0 d 1 J 2 w 10 10 m 90 10 l S 20 30 m 20 30 l S");
    assert_eq!(c.styles.styles.len(), 2);
    assert!(c.styles.styles.iter().any(|s| !s.dashes.is_empty()));
    assert!(c.styles.styles.iter().any(|s| s.dashes.is_empty()));
}
