//! Issue #1742: what the page reader says about two things a plot of a PDF underlay needs. A path
//! filled while a pattern is selected that the reader does not read says so, so nobody paints it in
//! the flat colour that happens to be in force. Text runs and pictures carry their place in the
//! paint order, and a form's box says which of them were painted inside it. Every fixture is built
//! in memory.

use libviprs::pvec::pdf_vector::{PdfVectorLimits, PdfVectorPage, extract_page_paths_from_bytes};
use lopdf::{Document, Object, ObjectId, Stream, dictionary};

/// A one page PDF with these contents. Its resources hold a font `F`, a picture `Im`, the patterns
/// `Axial` and `Tile` (read), `Mesh`, `Function`, `TextCell` and `Hollow` (not read), the layer
/// `Off` that the default configuration hides, and the forms `Words` (a run and a picture),
/// `Outer` (a run, then `Words`, then a run), `Fills` (one square in the colour it is given) and
/// `Picks` (selects `Mesh` and fills a square).
fn page(content: &str) -> PdfVectorPage {
    let mut doc = Document::with_version("1.7");
    let font = doc.add_object(dictionary! {
        "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica",
    });
    let picture = doc.add_object(Stream::new(
        dictionary! {
            "Type" => "XObject", "Subtype" => "Image", "Width" => 1, "Height" => 1,
            "ColorSpace" => "DeviceGray", "BitsPerComponent" => 8,
        },
        vec![0],
    ));
    let ramp = dictionary! {
        "FunctionType" => 2, "Domain" => vec![0.into(), 1.into()], "N" => 1,
        "C0" => vec![0.into(), 0.into(), 0.into()], "C1" => vec![1.into(), 1.into(), 1.into()],
    };
    let axial = dictionary! {
        "PatternType" => 2,
        "Shading" => dictionary! {
            "ShadingType" => 2, "ColorSpace" => "DeviceRGB",
            "Coords" => vec![0.into(), 0.into(), 100.into(), 0.into()], "Function" => ramp.clone(),
        },
    };
    let mesh = doc.add_object(Stream::new(
        dictionary! {
            "ShadingType" => 4, "ColorSpace" => "DeviceRGB", "BitsPerCoordinate" => 8,
            "BitsPerComponent" => 8, "BitsPerFlag" => 8,
            "Decode" => vec![0.into(), 1.into(), 0.into(), 1.into(), 0.into(), 1.into(),
                0.into(), 1.into(), 0.into(), 1.into()],
        },
        vec![0; 18],
    ));
    let mesh = dictionary! { "PatternType" => 2, "Shading" => mesh };
    let function = dictionary! {
        "PatternType" => 2,
        "Shading" => dictionary! {
            "ShadingType" => 1, "ColorSpace" => "DeviceRGB", "Function" => ramp,
        },
    };
    let mut tiling = |cell: &str| {
        doc.add_object(Stream::new(
            dictionary! {
                "PatternType" => 1, "PaintType" => 1, "TilingType" => 1,
                "BBox" => vec![0.into(), 0.into(), 5.into(), 5.into()], "XStep" => 5, "YStep" => 5,
                "Resources" => dictionary! { "Font" => dictionary! { "F" => font } },
            },
            cell.as_bytes().to_vec(),
        ))
    };
    let tile = tiling("0 0 2 2 re f");
    let text_cell = tiling("BT /F 4 Tf (x) Tj ET");
    let patterns = dictionary! {
        "Axial" => axial, "Mesh" => mesh, "Function" => function, "Tile" => tile,
        "TextCell" => text_cell, "Hollow" => dictionary! { "PatternType" => 2 },
    };
    let layer =
        doc.add_object(dictionary! { "Type" => "OCG", "Name" => Object::string_literal("off") });
    let base = dictionary! {
        "Font" => dictionary! { "F" => font },
        "Pattern" => patterns,
        "Properties" => dictionary! { "Off" => layer },
    };
    let form = |doc: &mut Document, body: &str, forms: Vec<(&str, ObjectId)>| {
        let mut xobjects = dictionary! { "Im" => picture };
        for (name, id) in forms {
            xobjects.set(name, id);
        }
        let mut resources = base.clone();
        resources.set("XObject", xobjects);
        doc.add_object(Stream::new(
            dictionary! {
                "Type" => "XObject", "Subtype" => "Form", "Resources" => resources,
                "BBox" => vec![0.into(), 0.into(), 50.into(), 50.into()],
            },
            body.as_bytes().to_vec(),
        ))
    };
    let words = form(&mut doc, "BT /F 4 Tf (in) Tj ET /Im Do", vec![]);
    let outer = form(
        &mut doc,
        "BT /F 4 Tf (a) Tj ET /Words Do BT /F 4 Tf (b) Tj ET",
        vec![("Words", words)],
    );
    let fills = form(&mut doc, "0 0 5 5 re f", vec![]);
    let picks = form(&mut doc, "/Pattern cs /Mesh scn 0 0 5 5 re f", vec![]);
    let mut resources = base;
    resources.set(
        "XObject",
        dictionary! {
            "Im" => picture, "Words" => words, "Outer" => outer, "Fills" => fills, "Picks" => picks,
        },
    );
    let pages_id = doc.new_object_id();
    let contents = doc.add_object(Stream::new(dictionary! {}, content.as_bytes().to_vec()));
    let page = doc.add_object(dictionary! {
        "Type" => "Page", "Parent" => pages_id,
        "MediaBox" => vec![0.into(), 0.into(), 100.into(), 100.into()],
        "Contents" => contents, "Resources" => resources,
    });
    doc.objects.insert(
        pages_id,
        Object::Dictionary(dictionary! {
            "Type" => "Pages", "Kids" => vec![Object::from(page)], "Count" => 1,
        }),
    );
    let root = doc.add_object(dictionary! {
        "Type" => "Catalog", "Pages" => pages_id,
        "OCProperties" => dictionary! {
            "OCGs" => vec![Object::from(layer)],
            "D" => dictionary! { "OFF" => vec![Object::from(layer)] },
        },
    });
    doc.trailer.set("Root", root);
    let mut bytes = Vec::new();
    doc.save_to(&mut bytes).unwrap();
    extract_page_paths_from_bytes(&bytes, 1, &PdfVectorLimits::default()).unwrap()
}

/// `pattern_unread` of every path, in order.
fn unread(page: &PdfVectorPage) -> Vec<bool> {
    page.entities.iter().map(|e| e.pattern_unread).collect()
}

/// The paint order of every run and of every picture.
fn orders(page: &PdfVectorPage) -> (Vec<u64>, Vec<u64>) {
    (
        page.texts.iter().map(|t| t.paint_order).collect(),
        page.images.iter().map(|i| i.paint_order).collect(),
    )
}

#[test]
fn issue_1742_a_fill_with_a_pattern_that_is_not_read_says_so() {
    for name in ["Mesh", "Function", "TextCell", "Hollow", "Missing"] {
        let page = page(&format!("/Pattern cs /{name} scn 0 0 10 10 re f"));
        assert_eq!(unread(&page), [true], "{name}");
        assert_eq!(page.entities[0].fill_pattern, None, "{name}");
    }
}

#[test]
fn issue_1742_an_uncoloured_pattern_that_is_not_read_says_so_too() {
    let page = page("/Pattern cs 1 0 0 /TextCell scn 0 0 10 10 re f");
    assert_eq!(unread(&page), [true]);
    assert_eq!(page.entities[0].fill_colour, [255, 0, 0]);
}

#[test]
fn issue_1742_a_pattern_that_is_read_is_not_flagged() {
    let page = page("/Pattern cs /Axial scn 0 0 10 10 re f /Tile scn 0 0 10 10 re f");
    assert_eq!(unread(&page), [false, false]);
    assert!(page.entities.iter().all(|e| e.fill_pattern.is_some()));
}

#[test]
fn issue_1742_the_next_fill_colour_or_pattern_ends_the_flag() {
    for next in [
        "0.5 g",
        "1 0 0 rg",
        "0 0 0 1 k",
        "/DeviceRGB cs",
        "0 1 0 sc",
        "/Axial scn",
    ] {
        let page = page(&format!(
            "/Pattern cs /Mesh scn 0 0 10 10 re f {next} 0 0 10 10 re f"
        ));
        assert_eq!(unread(&page), [true, false], "{next}");
    }
}

#[test]
fn issue_1742_a_stroke_pattern_does_not_flag_the_fill() {
    let page = page("/Pattern CS /Mesh SCN 0 0 10 10 re B");
    assert_eq!(unread(&page), [false]);
}

#[test]
fn issue_1742_q_saves_and_restores_the_flag() {
    let page = page(
        "q /Pattern cs /Mesh scn 0 0 10 10 re f Q 0 0 10 10 re f \
         /Pattern cs /Mesh scn q 0.5 g 0 0 10 10 re f Q 0 0 10 10 re f",
    );
    assert_eq!(unread(&page), [true, false, false, true]);
}

#[test]
fn issue_1742_a_form_takes_the_flag_in_and_does_not_leak_its_own() {
    let page = page("/Picks Do 0 0 10 10 re f /Pattern cs /Mesh scn /Fills Do");
    assert_eq!(unread(&page), [true, false, true]);
}

#[test]
fn issue_1742_runs_and_pictures_share_one_paint_order_between_the_paths() {
    let page = page(
        "0 0 1 1 re f BT /F 4 Tf (a) Tj ET /Im Do BT /F 4 Tf (b) Tj [(c)] TJ ET \
         BI /W 1 /H 1 /CS /Gray /BPC 8 ID x EI 0 0 1 1 re f /Im Do BT /F 4 Tf (d) ' ET",
    );
    assert_eq!(orders(&page), (vec![0, 2, 3, 6], vec![1, 4, 5]));
    // `sequence` still counts the paths painted before, for both.
    let runs: Vec<u64> = page.texts.iter().map(|t| t.sequence).collect();
    let pictures: Vec<u64> = page.images.iter().map(|i| i.provenance.sequence).collect();
    assert_eq!((runs, pictures), (vec![1, 1, 1, 2], vec![1, 1, 2]));
}

#[test]
fn issue_1742_text_and_pictures_that_are_not_painted_take_no_place_in_the_order() {
    let page = page(
        "BT /F 4 Tf (a) Tj 3 Tr (unseen) Tj 0 Tr ET \
         /OC /Off BDC BT /F 4 Tf (hidden) Tj ET /Im Do /Words Do EMC /Im Do BT /F 4 Tf (b) Tj ET",
    );
    assert_eq!(orders(&page), (vec![0, 2], vec![1]));
}

#[test]
fn issue_1742_a_form_box_says_which_runs_and_pictures_it_holds() {
    // One run and one picture either side of a form that paints no path at all, so every
    // `sequence` is 0 and only the paint order tells them apart.
    let page = page("BT /F 4 Tf (before) Tj ET /Im Do /Words Do /Im Do BT /F 4 Tf (after) Tj ET");
    assert_eq!(orders(&page), (vec![0, 2, 5], vec![1, 3, 4]));
    let [form] = page.form_clips.as_slice() else {
        panic!("one form: {:?}", page.form_clips);
    };
    assert_eq!((form.first_sequence, form.end_sequence), (0, 0));
    assert_eq!((form.first_paint_order, form.end_paint_order), (2, 4));
}

#[test]
fn issue_1742_nested_form_boxes_nest_in_the_paint_order() {
    let page = page("/Im Do /Outer Do /Im Do");
    assert_eq!(orders(&page), (vec![1, 2, 4], vec![0, 3, 5]));
    let boxes: Vec<(u64, u64)> = page
        .form_clips
        .iter()
        .map(|f| (f.first_paint_order, f.end_paint_order))
        .collect();
    assert_eq!(boxes, [(1, 5), (2, 4)]);
}
