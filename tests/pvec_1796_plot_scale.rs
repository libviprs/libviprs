//! Issue #1796: where a converted layout lands against the AutoCAD plot of the same layout.
//!
//! The drawing and the plot are the owner's (MASTER_FLOOR_PLAN_Rev.6.0_OCT_06_2026 and its PDF) and
//! not ours to publish, so this runs only when both are named:
//!
//!   LIBVIPRS_SCALE_DWG=/path/drawing.dwg LIBVIPRS_SCALE_PDF=/path/plot.pdf
//!   LIBVIPRS_SCALE_LAYOUTS=3 (how many layouts from the first tab, default 3)
//!   LIBVIPRS_SCALE_PAGES=5   (how many pages of the plot to try, default 5)
//!
//! Each of the first layouts is plotted with `PdfPlot` and its stroked paths are measured against
//! each page of the same paper size in the AutoCAD PDF: the extent of everything stroked, as a width
//! and height ratio and the offset of the extent's centre, in points. The table is printed with
//! `--nocapture`. The plot has one page per paper layout in tab order (the owner's 79-page plot
//! starts with tabs 0.0, 1.0 - MAP and CW_2.0 - L0), so layout number k must match page k: the same
//! paper, both ratios within 0.1 percent and the extents' centres within half a point. Measured on
//! 2026-12-04 the first three differ by at most 0.0001 in ratio and 0.1 pt in centre. Needs `--features pvec-convert`.

#![cfg(feature = "pvec-convert")]

use libviprs::cad::CadSource;
use libviprs::pvec::dwg_acadrust::AcadrustProvider;
use libviprs::pvec::{PdfVectorLimits, SourceUnit, ViewProfile, extract_page_paths_from_bytes};
use libviprs::pvec_convert::{PdfPlot, paper_sheets};

/// How far the width and height ratios may sit from 1 for a layout to count as placed at the
/// plot's scale.
const RATIO_TOLERANCE: f64 = 0.001;
/// How far the extents' centres may sit apart, in points.
const CENTRE_TOLERANCE_PT: f64 = 0.5;

/// The extent of every stroked path on a page: `[min x, min y, max x, max y]`.
fn extent(bytes: &[u8], page: usize) -> Option<([f64; 4], [f64; 2])> {
    let p = extract_page_paths_from_bytes(bytes, page, &PdfVectorLimits::default()).ok()?;
    let mut e = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
    for entity in p.entities.iter().filter(|e| e.paint.stroke) {
        for s in &entity.segments {
            use libviprs::pvec::PdfPathSegment as S;
            let pts: Vec<[f64; 2]> = match *s {
                S::MoveTo(a) | S::LineTo(a) => vec![a],
                S::CurveTo { c1, c2, end } => vec![c1, c2, end],
                _ => vec![],
            };
            for q in pts {
                e = [
                    e[0].min(q[0]),
                    e[1].min(q[1]),
                    e[2].max(q[0]),
                    e[3].max(q[1]),
                ];
            }
        }
    }
    (e[0] <= e[2]).then_some((e, [p.width, p.height]))
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1796_a_converted_layout_lands_at_the_scale_of_the_autocad_plot() {
    let (Ok(dwg), Ok(pdf)) = (
        std::env::var("LIBVIPRS_SCALE_DWG"),
        std::env::var("LIBVIPRS_SCALE_PDF"),
    ) else {
        eprintln!("skipped: LIBVIPRS_SCALE_DWG and LIBVIPRS_SCALE_PDF are not set");
        return;
    };
    let number = |name: &str, default: usize| {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let (layouts, pages) = (
        number("LIBVIPRS_SCALE_LAYOUTS", 3),
        number("LIBVIPRS_SCALE_PAGES", 5),
    );
    let drawing = std::fs::read(&dwg).unwrap();
    let plot = std::fs::read(&pdf).unwrap();
    let sheets = paper_sheets::<AcadrustProvider>(CadSource::Bytes(&drawing)).unwrap();
    let dir = std::env::temp_dir().join(format!("libviprs-1796-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut checked = 0;
    for sheet in sheets.iter().filter(|s| s.skip.is_none()).take(layouts) {
        let dest = dir.join(format!("{}.pdf", sheet.tab_order));
        PdfPlot::new(CadSource::Bytes(&drawing), &dest)
            .unit(SourceUnit::Millimeters)
            .view_profile(ViewProfile::print_profile(sheet.layout.clone()))
            .layouts([sheet.layout.clone()])
            .convert_with::<AcadrustProvider>()
            .unwrap_or_else(|e| panic!("layout {} plots: {e:?}", sheet.layout));
        let mine = std::fs::read(&dest).unwrap();
        let Some((a, size_a)) = extent(&mine, 1) else {
            println!("layout {:?}: nothing stroked", sheet.layout);
            continue;
        };
        for page in 1..=pages {
            let Some((b, size_b)) = extent(&plot, page) else {
                continue;
            };
            let (wa, ha, wb, hb) = (a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1]);
            let (rw, rh) = (wa / wb, ha / hb);
            let centre = [
                ((a[0] + a[2]) - (b[0] + b[2])) / 2.0,
                ((a[1] + a[3]) - (b[1] + b[3])) / 2.0,
            ];
            let same_paper =
                (size_a[0] - size_b[0]).abs() < 1.0 && (size_a[1] - size_b[1]).abs() < 1.0;
            println!(
                "layout {:?} tab {} vs plot page {page}: paper {:?} vs {:?}, extent ratio w {rw:.5} h {rh:.5}, centre offset {:.2}, {:.2} pt",
                sheet.layout, sheet.tab_order, size_a, size_b, centre[0], centre[1]
            );
            if page == sheet.tab_order as usize {
                checked += 1;
                assert!(
                    same_paper,
                    "layout {:?}: paper {size_a:?} vs {size_b:?}",
                    sheet.layout
                );
                assert!(
                    (rw - 1.0).abs() < RATIO_TOLERANCE && (rh - 1.0).abs() < RATIO_TOLERANCE,
                    "layout {:?}: extent ratio {rw} x {rh} against page {page}",
                    sheet.layout
                );
                assert!(
                    centre.iter().all(|c| c.abs() < CENTRE_TOLERANCE_PT),
                    "layout {:?}: centre offset {centre:?} pt against page {page}",
                    sheet.layout
                );
            }
        }
    }
    assert!(
        checked > 0,
        "no layout was compared with its page of the plot"
    );
}
