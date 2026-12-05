//! Issue #1748: an OLE2FRAME whose cached preview is a Windows metafile (WMF) is drawn, like one with
//! an EMF (#1705). The player reads the records Office writes (polyline, polygon, rectangle, text
//! out, pen, brush and font objects, window mapping) and gives the same shapes as `emf::play`, mapped
//! onto the frame's two corners, behind the same caps.
//!
//! Every metafile is written here, byte by byte. Needs `--features pvec-convert`.

#![cfg(feature = "pvec-convert")]

use libviprs::pvec::emf::{EmfDrawing, EmfRefusal, EmfShape};
use libviprs::pvec::wmf::play;

/// The frame's corners, millimetres: 50 wide, 25 high, y up from the lower-right corner.
const UPPER_LEFT: [f64; 2] = [100.0, 200.0];
const LOWER_RIGHT: [f64; 2] = [150.0, 175.0];

fn rec(func: u16, params: &[i16]) -> Vec<u8> {
    let mut out = ((3 + params.len()) as u32).to_le_bytes().to_vec();
    out.extend(func.to_le_bytes());
    out.extend(params.iter().flat_map(|p| p.to_le_bytes()));
    out
}

/// A record whose parameters are raw bytes (padded to a word).
fn rec_bytes(func: u16, params: &[u8]) -> Vec<u8> {
    let mut p = params.to_vec();
    if p.len() % 2 == 1 {
        p.push(0);
    }
    let mut out = ((3 + p.len() / 2) as u32).to_le_bytes().to_vec();
    out.extend(func.to_le_bytes());
    out.extend(p);
    out
}

fn window(org: [i16; 2], ext: [i16; 2]) -> Vec<Vec<u8>> {
    // Both records name y before x.
    vec![
        rec(0x020B, &[org[1], org[0]]),
        rec(0x020C, &[ext[1], ext[0]]),
    ]
}

fn create_pen(style: i16) -> Vec<u8> {
    rec(0x02FA, &[style, 1, 0, 0, 0])
}

fn create_brush(style: i16, rgb: [u8; 3]) -> Vec<u8> {
    rec(
        0x02FC,
        &[
            style,
            i16::from_le_bytes([rgb[0], rgb[1]]),
            i16::from_le_bytes([rgb[2], 0]),
            0,
        ],
    )
}

fn create_font(height: i16) -> Vec<u8> {
    let mut b = vec![0u8; 18];
    b[0..2].copy_from_slice(&height.to_le_bytes());
    b.extend(b"Arial\0\0\0");
    rec_bytes(0x02FB, &b)
}

fn select(i: i16) -> Vec<u8> {
    rec(0x012D, &[i])
}

fn polyline(func: u16, pts: &[[i16; 2]]) -> Vec<u8> {
    let mut p = vec![pts.len() as i16];
    p.extend(pts.iter().flatten());
    rec(func, &p)
}

/// RECTANGLE names bottom, right, top, left.
fn rectangle(left: i16, top: i16, right: i16, bottom: i16) -> Vec<u8> {
    rec(0x041B, &[bottom, right, top, left])
}

fn ext_text_out(x: i16, y: i16, s: &str) -> Vec<u8> {
    let mut p = Vec::new();
    p.extend(y.to_le_bytes());
    p.extend(x.to_le_bytes());
    p.extend((s.len() as i16).to_le_bytes());
    p.extend(0i16.to_le_bytes());
    p.extend(s.as_bytes());
    rec_bytes(0x0A32, &p)
}

fn text_out(x: i16, y: i16, s: &str) -> Vec<u8> {
    let mut p = (s.len() as i16).to_le_bytes().to_vec();
    p.extend(s.as_bytes());
    if p.len() % 2 == 1 {
        p.push(0);
    }
    p.extend(y.to_le_bytes());
    p.extend(x.to_le_bytes());
    rec_bytes(0x0521, &p)
}

/// A WMF: the standard header, the records and META_EOF; a placeable header when `bbox` is given.
fn wmf(records: &[Vec<u8>], bbox: Option<[i16; 4]>) -> Vec<u8> {
    let body: usize = records.iter().map(Vec::len).sum();
    let words = (18 + body + 6) / 2;
    let mut out = Vec::new();
    if let Some(b) = bbox {
        out.extend(0x9AC6_CDD7u32.to_le_bytes());
        out.extend(0u16.to_le_bytes());
        out.extend(b.iter().flat_map(|v| v.to_le_bytes()));
        out.extend(1440u16.to_le_bytes());
        out.extend(0u32.to_le_bytes());
        out.extend(0u16.to_le_bytes());
    }
    out.extend(1u16.to_le_bytes());
    out.extend(9u16.to_le_bytes());
    out.extend(0x0300u16.to_le_bytes());
    out.extend((words as u32).to_le_bytes());
    out.extend(8u16.to_le_bytes());
    out.extend(16u32.to_le_bytes());
    out.extend(0u16.to_le_bytes());
    for r in records {
        out.extend(r);
    }
    out.extend(rec(0, &[]));
    out
}

/// The window records, then `rest`, as one placeable metafile.
fn drawing(org: [i16; 2], ext: [i16; 2], rest: Vec<Vec<u8>>) -> Vec<u8> {
    let mut all = window(org, ext);
    all.extend(rest);
    wmf(
        &all,
        Some([org[0], org[1], org[0] + ext[0], org[1] + ext[1]]),
    )
}

fn near(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-6
}

fn near2(a: [f64; 2], b: [f64; 2]) -> bool {
    near(a[0], b[0]) && near(a[1], b[1])
}

fn lines(d: &EmfDrawing) -> Vec<&Vec<[f64; 2]>> {
    d.shapes
        .iter()
        .filter_map(|s| match s {
            EmfShape::Line(p) => Some(p),
            _ => None,
        })
        .collect()
}

fn fills(d: &EmfDrawing) -> Vec<(&Vec<[f64; 2]>, u32)> {
    d.shapes
        .iter()
        .filter_map(|s| match s {
            EmfShape::Fill { ring, rgba } => Some((ring, *rgba)),
            _ => None,
        })
        .collect()
}

#[test]
fn issue_1748_wmf_polyline_polygon_rectangle() {
    // A 200 by 100 window onto 50 by 25 mm: a unit is a quarter of a millimetre, y down the page.
    let bytes = drawing(
        [0, 0],
        [200, 100],
        vec![
            create_pen(0),
            create_brush(0, [255, 0, 0]),
            select(0),
            select(1),
            polyline(0x0325, &[[0, 0], [100, 50], [200, 100]]),
            polyline(0x0324, &[[20, 20], [60, 20], [40, 60]]),
            rectangle(100, 10, 160, 40),
            rec(0x0102, &[1]),
        ],
    );
    let d = play(&bytes, UPPER_LEFT, LOWER_RIGHT).expect("the metafile plays");
    let l = lines(&d);
    assert!(
        l.iter().any(|p| p.len() == 3
            && near2(p[0], [100.0, 200.0])
            && near2(p[1], [125.0, 187.5])
            && near2(p[2], [150.0, 175.0])),
        "the polyline, corner to corner: {l:?}"
    );
    // The polygon is a ring filled in the brush colour and an outline that closes.
    let f = fills(&d);
    let tri = f
        .iter()
        .find(|(r, _)| r.len() == 3)
        .unwrap_or_else(|| panic!("the polygon's fill: {f:?}"));
    assert_eq!(tri.1, 0xFF00_00FF, "red, opaque");
    assert!(near2(tri.0[2], [110.0, 185.0]));
    assert!(
        l.iter()
            .any(|p| p.len() == 4 && p.first() == p.last() && near2(p[0], [105.0, 195.0])),
        "the polygon's outline closes: {l:?}"
    );
    // The rectangle: a filled box and four edges, x 125 to 140 mm, y 197.5 to 190 mm.
    let rect = f
        .iter()
        .find(|(r, _)| r.len() == 4)
        .unwrap_or_else(|| panic!("the rectangle's fill: {f:?}"));
    let xs: Vec<f64> = rect.0.iter().map(|p| p[0]).collect();
    let ys: Vec<f64> = rect.0.iter().map(|p| p[1]).collect();
    assert!(xs.iter().any(|x| near(*x, 125.0)) && xs.iter().any(|x| near(*x, 140.0)));
    assert!(ys.iter().any(|y| near(*y, 197.5)) && ys.iter().any(|y| near(*y, 190.0)));
    // A record the player does not play is counted in the notes, never dropped silently.
    assert!(
        d.notes
            .iter()
            .any(|n| n.contains("WMF record type") && n.contains("0x0102")),
        "{:?}",
        d.notes
    );
}

#[test]
fn issue_1748_wmf_a_null_pen_draws_no_outline_and_a_null_brush_no_fill() {
    // Style 1 of a pen is PS_NULL; style 1 of a brush is BS_NULL.
    let bytes = drawing(
        [0, 0],
        [200, 100],
        vec![
            create_pen(5),
            create_brush(1, [0, 0, 0]),
            select(0),
            select(1),
            rectangle(10, 10, 60, 40),
        ],
    );
    let d = play(&bytes, UPPER_LEFT, LOWER_RIGHT).unwrap();
    assert!(d.shapes.is_empty(), "{:?}", d.shapes);
}

#[test]
fn issue_1748_wmf_text_out() {
    // A font 20 units tall (negative: the em), text aligned to its baseline (24).
    let bytes = drawing(
        [0, 0],
        [200, 100],
        vec![
            create_font(-20),
            select(0),
            rec(0x012E, &[24]),
            ext_text_out(20, 50, "Hello"),
            text_out(40, 80, "World"),
        ],
    );
    let d = play(&bytes, UPPER_LEFT, LOWER_RIGHT).expect("the metafile plays");
    let texts: Vec<_> = d
        .shapes
        .iter()
        .filter_map(|s| match s {
            EmfShape::Text {
                at,
                height,
                text,
                anchor,
                ..
            } => Some((*at, *height, text.as_str(), *anchor)),
            _ => None,
        })
        .collect();
    assert_eq!(texts.len(), 2, "{texts:?}");
    let (at, height, text, anchor) = texts[0];
    assert_eq!(text, "Hello");
    assert!(near2(at, [105.0, 187.5]), "{at:?}");
    // A capital is 0.716 of the em, and a unit is a quarter of a millimetre.
    assert!(near(height, 0.716 * 20.0 * 0.25), "{height}");
    assert!(near(anchor, 0.0));
    assert_eq!(texts[1].2, "World");
    assert!(near2(texts[1].0, [110.0, 180.0]), "{:?}", texts[1].0);
}

#[test]
fn issue_1748_wmf_window_viewport_mapping() {
    let point = |org: [i16; 2], ext: [i16; 2], from: [i16; 2], to: [i16; 2]| {
        let mut all = vec![
            // The viewport changes nothing about where the picture lands on the frame.
            rec(0x020D, &[7, 9]),
            rec(0x020E, &[3000, 4000]),
        ];
        all.push(create_pen(0));
        all.push(select(0));
        all.push(polyline(0x0325, &[from, to]));
        let bytes = drawing(org, ext, all);
        let d = play(&bytes, UPPER_LEFT, LOWER_RIGHT).expect("plays");
        lines(&d)[0].clone()
    };
    // A window of 200 by 100 starting at (1000, 2000): its origin is the upper-left corner and the far
    // corner the lower-right one.
    let p = point([1000, 2000], [200, 100], [1000, 2000], [1200, 2100]);
    assert!(
        near2(p[0], [100.0, 200.0]) && near2(p[1], [150.0, 175.0]),
        "{p:?}"
    );
    let p = point([1000, 2000], [200, 100], [1100, 2050], [1100, 2050]);
    assert!(near2(p[0], [125.0, 187.5]), "{p:?}");
    // A negative extent flips the axis: the origin is the lower-right corner.
    let p = point([1200, 2100], [-200, -100], [1200, 2100], [1000, 2000]);
    assert!(
        near2(p[0], [100.0, 200.0]) && near2(p[1], [150.0, 175.0]),
        "{p:?}"
    );
}

#[test]
fn issue_1748_wmf_without_window_records_the_placeable_box_maps() {
    let bytes = wmf(
        &[
            create_pen(0),
            select(0),
            polyline(0x0325, &[[0, 0], [2000, 1000]]),
        ],
        Some([0, 0, 2000, 1000]),
    );
    let d = play(&bytes, UPPER_LEFT, LOWER_RIGHT).expect("plays");
    let l = lines(&d);
    assert!(near2(l[0][1], [150.0, 175.0]), "{l:?}");
}

#[test]
fn issue_1748_wmf_more_records_than_the_limit_are_refused() {
    let mut all = window([0, 0], [200, 100]);
    all.extend((0..200_001).map(|_| rec(0x0102, &[1])));
    let bytes = wmf(&all, Some([0, 0, 200, 100]));
    assert_eq!(
        play(&bytes, UPPER_LEFT, LOWER_RIGHT),
        Err(EmfRefusal::TooManyRecords { limit: 200_000 })
    );
    // One fewer than the limit plays.
    let mut all = window([0, 0], [200, 100]);
    all.extend((0..199_990).map(|_| rec(0x0102, &[1])));
    let bytes = wmf(&all, Some([0, 0, 200, 100]));
    assert!(play(&bytes, UPPER_LEFT, LOWER_RIGHT).is_ok());
}

#[test]
fn issue_1748_wmf_more_shapes_objects_or_saves_than_the_limits_are_refused() {
    let line = polyline(0x0325, &[[0, 0], [1, 1]]);
    let mut all = vec![create_pen(0), select(0)];
    all.extend((0..4097).map(|_| line.clone()));
    let bytes = drawing([0, 0], [200, 100], all);
    assert!(matches!(
        play(&bytes, UPPER_LEFT, LOWER_RIGHT),
        Err(EmfRefusal::TooManyShapes { .. })
    ));
    let bytes = drawing(
        [0, 0],
        [200, 100],
        (0..4097).map(|_| create_pen(0)).collect(),
    );
    assert!(matches!(
        play(&bytes, UPPER_LEFT, LOWER_RIGHT),
        Err(EmfRefusal::TooManyObjects { .. })
    ));
    let bytes = drawing(
        [0, 0],
        [200, 100],
        (0..65).map(|_| rec(0x001E, &[])).collect(),
    );
    assert_eq!(
        play(&bytes, UPPER_LEFT, LOWER_RIGHT),
        Err(EmfRefusal::TooDeep)
    );
}

#[test]
fn issue_1748_wmf_hostile_sizes_are_refused_never_followed() {
    let good = drawing(
        [0, 0],
        [200, 100],
        vec![
            create_pen(0),
            select(0),
            polyline(0x0325, &[[0, 0], [9, 9]]),
        ],
    );
    assert!(play(&good, UPPER_LEFT, LOWER_RIGHT).is_ok());

    let bad = |why: &str, bytes: Vec<u8>| {
        let r = play(&bytes, UPPER_LEFT, LOWER_RIGHT);
        assert!(r.is_err(), "{why}: {r:?}");
    };
    // Not a metafile, and a metafile cut short.
    bad("empty", Vec::new());
    bad("ten bytes", good[..10].to_vec());
    bad("cut inside the header", good[..30].to_vec());
    bad("cut inside a record", good[..good.len() - 12].to_vec());
    // A record that claims more words than the file holds.
    let mut huge = drawing([0, 0], [200, 100], vec![rec(0x0102, &[1])]);
    let at = 22 + 18 + 2 * 10; // the third record, after the two window records
    huge[at..at + 4].copy_from_slice(&0x7FFF_FFF0u32.to_le_bytes());
    bad("record size past the end", huge);
    // A record of fewer than three words, and one of size zero.
    let mut tiny = drawing([0, 0], [200, 100], vec![rec(0x0102, &[1])]);
    let at = 22 + 18 + 2 * 10;
    tiny[at..at + 4].copy_from_slice(&1u32.to_le_bytes());
    bad("record of one word", tiny);
    let mut zero = drawing([0, 0], [200, 100], vec![rec(0x0102, &[1])]);
    zero[at..at + 4].copy_from_slice(&0u32.to_le_bytes());
    bad("record of zero words", zero);
    // A polyline that names 32767 points and carries two, a negative count and a text longer than its record.
    bad(
        "points past the record",
        drawing(
            [0, 0],
            [200, 100],
            vec![rec(0x0325, &[i16::MAX, 1, 1, 2, 2])],
        ),
    );
    bad(
        "negative count",
        drawing([0, 0], [200, 100], vec![rec(0x0325, &[-5, 1, 1])]),
    );
    bad(
        "polygon count zero then points",
        drawing([0, 0], [200, 100], vec![rec(0x0324, &[0])]),
    );
    bad(
        "text longer than its record",
        drawing(
            [0, 0],
            [200, 100],
            vec![rec_bytes(0x0A32, &[1, 0, 1, 0, 0x7F, 0x7F, 0, 0, b'a', 0])],
        ),
    );
    bad(
        "polypolygon counts past the record",
        drawing(
            [0, 0],
            [200, 100],
            vec![rec(0x0538, &[3, 9000, 9000, 9000])],
        ),
    );
    // A window with no width or height has nothing to map onto the corners.
    bad(
        "zero window",
        wmf(&window([0, 0], [0, 100]), Some([0, 0, 0, 100])),
    );
    bad("no window and no box", wmf(&[create_pen(0)], None));
    // A preview over the byte limit is refused before it is read.
    let mut big = good.clone();
    big.extend(vec![0u8; (8 << 20) + 1]);
    assert!(matches!(
        play(&big, UPPER_LEFT, LOWER_RIGHT),
        Err(EmfRefusal::TooLarge { .. })
    ));
    // Corners that are not numbers.
    assert!(play(&good, [f64::NAN, 0.0], LOWER_RIGHT).is_err());
}
