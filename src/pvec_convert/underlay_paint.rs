//! The shading and tiling fills of a PDF underlay's page, as flat fills (#1742).
//!
//! A fill painted with a pattern goes in as its entity and its rings in page points (even-odd) and
//! comes out as flat fills in painting order, still in page points, for the caller to clip, shade and
//! place like any other fill.
//!
//! An axial or radial shading becomes bands of one colour each, cut to the fill: strips across the
//! axis, or the rings between two circles, at most [`MAX_BANDS`] of them. A tiling pattern's cell is
//! repeated over the fill, cut to its cell box and to the fill, at most [`MAX_TILES`] times; a cell
//! stroke becomes one quad per segment (butt ends, no joins) and an uncoloured cell takes the fill's
//! colour. Nothing is drawn in part and nothing is stood in for by a flat colour: a fill over a cap,
//! a radial shading whose circles are not nested, and a concave cell shape that crosses a concave
//! fill are all refused whole.

// The tests come first, nothing draws yet.
#![allow(dead_code, unused_variables)]

use crate::pvec::{PdfPathEntity, PdfVectorPage};

/// The most points the cuts of all the pattern fills of one page visit.
pub(super) const MAX_WORK: u64 = 1 << 26;

type Ring = Vec<[f64; 2]>;

/// One flat fill of a pattern: closed rings in page points, even-odd, and its colour.
pub(super) struct Flat {
    pub rings: Vec<Ring>,
    pub rgb: [u8; 3],
}

/// The flat fills that paint the pattern of `entity` over `rings`. `None` when the fill is not
/// drawn: a pattern this cannot band or tile, more than `room` fills, more tiles than the cap, or
/// more cutting than `work` has left, which the call spends.
pub(super) fn paint(
    entity: &PdfPathEntity,
    page: &PdfVectorPage,
    rings: &[Ring],
    room: usize,
    work: &mut u64,
) -> Option<Vec<Flat>> {
    None
}

#[cfg(test)]
mod tests {
    use lopdf::{Dictionary, Document, Object, Stream, dictionary};

    use super::super::underlay::inside;
    use super::*;
    use crate::pvec::{PdfVectorLimits, extract_page_paths_from_bytes};

    fn reals(v: &[f64]) -> Object {
        Object::Array(v.iter().map(|x| Object::Real(*x as f32)).collect())
    }

    /// A shading dictionary of `kind` along `coords`, from `c0` to `c1` in RGB.
    fn ramp(kind: i64, coords: &[f64], c0: [f64; 3], c1: [f64; 3], extend: bool) -> Dictionary {
        dictionary! {
            "ShadingType" => kind,
            "ColorSpace" => "DeviceRGB",
            "Coords" => reals(coords),
            "Extend" => vec![extend.into(), extend.into()],
            "Function" => dictionary! {
                "FunctionType" => 2, "Domain" => reals(&[0.0, 1.0]),
                "C0" => reals(&c0), "C1" => reals(&c1), "N" => 1,
            },
        }
    }

    /// A tiling pattern `(paint type, step, cell content)` with a square cell box of the step.
    fn cell(paint: i64, step: f64, content: &str) -> Stream {
        Stream::new(
            dictionary! {
                "Type" => "Pattern", "PatternType" => 1, "PaintType" => paint, "TilingType" => 1,
                "BBox" => reals(&[0.0, 0.0, step, step]),
                "XStep" => Object::Real(step as f32), "YStep" => Object::Real(step as f32),
                "Resources" => Dictionary::new(),
            },
            content.as_bytes().to_vec(),
        )
    }

    /// The fills of the pattern `/P` over what `path` outlines on a page 200 x 200 pt.
    struct Page(PdfVectorPage);

    impl Page {
        fn new(pattern: impl Into<Object>, content: &str) -> Self {
            let mut doc = Document::with_version("1.5");
            let pattern = match pattern.into() {
                Object::Stream(s) => Object::Reference(doc.add_object(s)),
                shading => {
                    Object::Dictionary(dictionary! { "PatternType" => 2, "Shading" => shading })
                }
            };
            let pages = doc.new_object_id();
            let contents =
                doc.add_object(Stream::new(Dictionary::new(), content.as_bytes().to_vec()));
            let leaf = doc.add_object(dictionary! {
                "Type" => "Page", "Parent" => pages, "Contents" => contents,
                "MediaBox" => vec![0.into(), 0.into(), 200.into(), 200.into()],
                "Resources" => dictionary! { "Pattern" => dictionary! { "P" => pattern } },
            });
            let tree = dictionary! { "Type" => "Pages", "Kids" => vec![leaf.into()], "Count" => 1 };
            doc.objects.insert(pages, Object::Dictionary(tree));
            let catalog = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages });
            doc.trailer.set("Root", catalog);
            let mut bytes = Vec::new();
            doc.save_to(&mut bytes).unwrap();
            Page(extract_page_paths_from_bytes(&bytes, 1, &PdfVectorLimits::default()).unwrap())
        }

        fn rings(&self) -> Vec<Ring> {
            let mut out: Vec<Ring> = Vec::new();
            for segment in &self.0.entities[0].segments {
                match *segment {
                    crate::pvec::PdfPathSegment::MoveTo(p) => out.push(vec![p]),
                    crate::pvec::PdfPathSegment::LineTo(p) => out.last_mut().unwrap().push(p),
                    _ => {}
                }
            }
            out
        }

        fn paint(&self, room: usize, work: &mut u64) -> Option<Vec<Flat>> {
            paint(&self.0.entities[0], &self.0, &self.rings(), room, work)
        }

        fn fills(&self) -> Vec<Flat> {
            let mut work = MAX_WORK;
            self.paint(usize::MAX, &mut work).expect("drawn")
        }
    }

    const FILL: &str = "/Pattern cs /P scn ";

    fn filled(pattern: impl Into<Object>, path: &str) -> Page {
        Page::new(pattern, &format!("{FILL}{path} f*"))
    }

    /// The colours of the fills that cover `p`, in painting order.
    fn at(fills: &[Flat], p: [f64; 2]) -> Vec<[u8; 3]> {
        fills
            .iter()
            .filter(|f| f.rings.iter().filter(|r| inside(r, p)).count() % 2 == 1)
            .map(|f| f.rgb)
            .collect()
    }

    const BLACK: [f64; 3] = [0.0, 0.0, 0.0];
    const WHITE: [f64; 3] = [1.0, 1.0, 1.0];
    const RED: [f64; 3] = [1.0, 0.0, 0.0];

    #[test]
    fn issue_1742_a_black_to_white_ramp_stops_at_64_bands() {
        let p = filled(
            ramp(2, &[0.0, 0.0, 200.0, 0.0], BLACK, WHITE, false),
            "0 0 200 100 re",
        );
        let fills = p.fills();
        assert_eq!(fills.len(), 64);
        let greys: Vec<u8> = fills.iter().map(|f| f.rgb[0]).collect();
        assert!(greys.windows(2).all(|w| w[0] < w[1]), "{greys:?}");
        for k in 0..100 {
            let x = 0.7 + 2.0 * f64::from(k);
            let here = at(&fills, [x, 50.3]);
            assert_eq!(here.len(), 1, "one band at {x}");
            assert!(
                (f64::from(here[0][0]) - x / 200.0 * 255.0).abs() <= 3.0,
                "{x} {here:?}"
            );
        }
    }

    #[test]
    fn issue_1742_the_extended_ends_count_among_the_64_bands() {
        let p = filled(
            ramp(2, &[50.0, 0.0, 150.0, 0.0], BLACK, WHITE, true),
            "0 0 200 100 re",
        );
        let fills = p.fills();
        assert!(fills.len() <= 64 && fills.len() >= 62, "{}", fills.len());
        assert_eq!(at(&fills, [10.0, 50.3]), [[0, 0, 0]]);
        assert_eq!(at(&fills, [190.0, 50.3]), [[255, 255, 255]]);
    }

    #[test]
    fn issue_1742_without_extend_nothing_is_painted_beyond_the_axis() {
        let p = filled(
            ramp(2, &[50.0, 0.0, 150.0, 0.0], BLACK, WHITE, false),
            "0 0 200 100 re",
        );
        let fills = p.fills();
        assert!(at(&fills, [10.0, 50.3]).is_empty());
        assert!(at(&fills, [190.0, 50.3]).is_empty());
        assert_eq!(at(&fills, [100.2, 50.3]).len(), 1);
    }

    #[test]
    fn issue_1742_a_flat_ramp_takes_few_bands() {
        let p = filled(
            ramp(2, &[0.0, 0.0, 200.0, 0.0], [0.2; 3], [0.24; 3], false),
            "0 0 200 100 re",
        );
        let n = p.fills().len();
        assert!((1..=4).contains(&n), "{n}");
    }

    #[test]
    fn issue_1742_bands_follow_a_turned_axis_and_keep_an_even_odd_hole() {
        let p = filled(
            ramp(2, &[0.0, 0.0, 100.0, 100.0], BLACK, RED, true),
            "0 0 100 100 re 30 30 40 40 re",
        );
        let fills = p.fills();
        assert!(at(&fills, [50.1, 50.3]).is_empty(), "the hole");
        for q in [[10.0, 15.3], [90.0, 80.2], [10.0, 90.4], [150.0, 50.0]] {
            let n = usize::from(q[0] < 100.0);
            assert_eq!(at(&fills, q).len(), n, "{q:?}");
        }
        // Points on one line across the axis take one colour.
        assert_eq!(at(&fills, [10.0, 90.0]), at(&fills, [90.1, 10.1]));
    }

    #[test]
    fn issue_1742_a_radial_shading_becomes_rings_that_do_not_overlap() {
        let p = filled(
            ramp(
                3,
                &[100.0, 100.0, 0.0, 100.0, 100.0, 50.0],
                BLACK,
                WHITE,
                false,
            ),
            "0 0 200 200 re",
        );
        let fills = p.fills();
        assert!(fills.len() <= 64 && fills.len() > 30, "{}", fills.len());
        for r in [1.3, 10.7, 25.2, 49.0] {
            let here = at(&fills, [100.0 + r * 0.6, 100.0 + r * 0.8]);
            assert_eq!(here.len(), 1, "{r}");
            assert!(
                (f64::from(here[0][0]) - r / 50.0 * 255.0).abs() <= 4.0,
                "{r} {here:?}"
            );
        }
        assert!(at(&fills, [160.0, 100.3]).is_empty(), "no extend");
    }

    #[test]
    fn issue_1742_a_radial_shading_extends_outward_and_shrinks_too() {
        let grow = filled(
            ramp(
                3,
                &[100.0, 100.0, 20.0, 110.0, 100.0, 60.0],
                BLACK,
                WHITE,
                true,
            ),
            "0 0 200 200 re",
        );
        let fills = grow.fills();
        assert!(fills.len() <= 64, "{}", fills.len());
        assert_eq!(at(&fills, [100.3, 100.1]), [[0, 0, 0]]);
        assert_eq!(at(&fills, [3.0, 3.1]), [[255, 255, 255]]);
        let shrink = filled(
            ramp(
                3,
                &[100.0, 100.0, 60.0, 100.0, 100.0, 20.0],
                BLACK,
                WHITE,
                true,
            ),
            "0 0 200 200 re",
        );
        let fills = shrink.fills();
        assert_eq!(at(&fills, [100.3, 100.1]), [[255, 255, 255]]);
        assert_eq!(at(&fills, [3.0, 3.1]), [[0, 0, 0]]);
        let mid = at(&fills, [140.2, 100.1]);
        assert_eq!(mid.len(), 1);
        assert!(mid[0][0].abs_diff(128) <= 6, "{mid:?}");
    }

    #[test]
    fn issue_1742_radial_circles_that_are_not_nested_are_not_drawn() {
        let p = filled(
            ramp(
                3,
                &[20.0, 100.0, 10.0, 180.0, 100.0, 20.0],
                BLACK,
                WHITE,
                true,
            ),
            "0 0 200 200 re",
        );
        assert!(p.paint(usize::MAX, &mut { MAX_WORK }).is_none());
    }

    /// A red square of half the step in each cell.
    fn dots(step: f64) -> Stream {
        cell(
            1,
            step,
            &format!("1 0 0 rg 0 0 {h} {h} re f", h = step / 2.0),
        )
    }

    #[test]
    fn issue_1742_4096_tiles_are_drawn_and_one_column_more_is_not() {
        let at_cap = filled(dots(2.0), "0 0 128 128 re");
        assert_eq!(at_cap.fills().len(), 4096);
        let over = filled(dots(2.0), "0 0 130 128 re");
        assert!(over.paint(usize::MAX, &mut { MAX_WORK }).is_none());
    }

    #[test]
    fn issue_1742_a_fill_over_the_room_left_is_not_drawn() {
        let p = filled(dots(10.0), "0 0 50 50 re");
        assert_eq!(p.paint(25, &mut { MAX_WORK }).map(|f| f.len()), Some(25));
        assert!(p.paint(24, &mut { MAX_WORK }).is_none());
    }

    #[test]
    fn issue_1742_a_fill_over_the_work_left_is_not_drawn_and_spends_it() {
        for p in [
            filled(dots(10.0), "0 0 50 50 re"),
            filled(
                ramp(2, &[0.0, 0.0, 50.0, 0.0], BLACK, WHITE, false),
                "0 0 50 50 re",
            ),
        ] {
            let mut work = 100;
            assert!(p.paint(usize::MAX, &mut work).is_none());
            assert_eq!(work, 0);
        }
    }

    #[test]
    fn issue_1742_tiles_are_cut_to_the_fill_and_to_the_cell_box() {
        // A cell 10 pt square holding a square that overhangs its box.
        let p = filled(cell(1, 10.0, "1 0 0 rg 5 5 20 20 re f"), "2 2 25 25 re");
        let fills = p.fills();
        assert_eq!(at(&fills, [7.1, 7.3]), [[255, 0, 0]]);
        assert!(at(&fills, [12.1, 12.3]).is_empty(), "past the cell box");
        assert_eq!(at(&fills, [17.1, 17.3]), [[255, 0, 0]]);
        assert!(at(&fills, [27.5, 27.4]).is_empty(), "past the fill");
    }

    #[test]
    fn issue_1742_an_uncoloured_cell_takes_the_colour_of_the_fill() {
        let p = Page::new(
            cell(2, 10.0, "0 0 5 5 re f"),
            "/CS cs 0 1 0 /P scn 0 0 20 20 re f",
        );
        let fills = p.fills();
        assert_eq!(fills.len(), 4);
        assert!(fills.iter().all(|f| f.rgb == [0, 255, 0]));
    }

    #[test]
    fn issue_1742_a_cell_stroke_becomes_a_quad_of_its_width() {
        let p = filled(cell(1, 10.0, "0 0 1 RG 2 w 0 5 m 10 5 l S"), "0 0 20 10 re");
        let fills = p.fills();
        assert_eq!(fills.len(), 2);
        assert_eq!(at(&fills, [3.0, 5.9]), [[0, 0, 255]]);
        assert!(at(&fills, [3.0, 6.1]).is_empty());
    }

    #[test]
    fn issue_1742_a_concave_shape_needs_a_convex_fill_or_one_it_does_not_cross() {
        const ELL: &str = "1 0 0 rg 1 1 m 9 1 l 9 3 l 3 3 l 3 9 l 1 9 l f";
        // A convex fill cuts the concave shape.
        let p = filled(cell(1, 10.0, ELL), "0 0 2 10 re");
        assert_eq!(at(&p.fills(), [1.5, 5.0]).len(), 1);
        // A concave fill that holds the shape whole keeps it.
        let held = filled(cell(1, 10.0, ELL), "0 0 m 30 0 l 30 30 l 15 15 l 0 30 l h");
        assert_eq!(at(&held.fills(), [2.0, 5.0]).len(), 1);
        // One that crosses it refuses.
        let crossed = filled(cell(1, 10.0, ELL), "0 0 m 30 0 l 2 2 l 0 30 l h");
        assert!(crossed.paint(usize::MAX, &mut { MAX_WORK }).is_none());
    }
}
