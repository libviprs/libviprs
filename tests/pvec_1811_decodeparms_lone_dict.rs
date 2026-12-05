//! Issue #1811: a lone `/DecodeParms` dictionary next to an array of filters.
//!
//! The PDF spec wants an array of parameters when there are several filters. A file that writes a
//! single dictionary anyway meant it for some stage, and the image path used to give it to filter
//! 0. With `[/ASCII85Decode /FlateDecode]` that is the ASCII stage, which reads no parameters, so
//! the Flate predictor was dropped and the samples still carried the PNG filter bytes. Guessing
//! which stage it was for is not on, so the image is refused by name instead of baked wrong.
//! Needs `--features pvec-raster`.

#![cfg(feature = "pvec-raster")]

#[path = "common/pdf_images.rs"]
mod fixture;

use std::io::Write;

use fixture::*;
use libviprs::pvec::pdf_image::{PdfImageError, PdfImageOptions, bake_page_images};
use lopdf::{Object, dictionary};

fn zlib(data: &[u8]) -> Vec<u8> {
    let mut e = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
    e.write_all(data).unwrap();
    e.finish().unwrap()
}

fn ascii_hex(data: &[u8]) -> Vec<u8> {
    let mut out: Vec<u8> = data
        .iter()
        .flat_map(|b| format!("{b:02X}").into_bytes())
        .collect();
    out.push(b'>');
    out
}

/// A 2 by 2 gray image, rows PNG-filtered with type 0 (None), Flate then hex-coded, so the
/// chain is `[/ASCIIHexDecode /FlateDecode]` and the predictor belongs to the Flate stage.
fn image_with(parms: Object) -> Vec<u8> {
    let rows = [0u8, 10, 20, 0, 30, 40];
    let s = image(
        2,
        2,
        dictionary! {
            "ColorSpace" => "DeviceGray", "BitsPerComponent" => 8,
            "Filter" => vec![name("ASCIIHexDecode"), name("FlateDecode")],
            "DecodeParms" => parms,
        },
        ascii_hex(&zlib(&rows)),
    );
    one(s, "q 2 0 0 2 0 0 cm /Im1 Do Q")
}

fn refused_with(bytes: &[u8]) -> PdfImageError {
    let b = bake_page_images(&page(bytes), &PdfImageOptions::default());
    assert!(
        b.written.is_empty(),
        "baked {} image(s) with wrong samples",
        b.written.len()
    );
    assert_eq!(b.refused.len(), 1);
    b.refused.into_iter().next().unwrap().error
}

#[test]
fn a_lone_predictor_dictionary_over_ascii_then_flate_is_refused() {
    let lone = dictionary! { "Predictor" => 15, "Columns" => 2, "Colors" => 1 };
    let err = refused_with(&image_with(Object::Dictionary(lone)));
    assert!(err.to_string().contains("DecodeParms"), "{err}");
}

#[test]
fn a_predictor_on_the_ascii_stage_of_an_array_is_refused() {
    let on_ascii = dictionary! { "Predictor" => 15, "Columns" => 2, "Colors" => 1 };
    let err = refused_with(&image_with(Object::Array(vec![
        Object::Dictionary(on_ascii),
        Object::Null,
    ])));
    assert!(err.to_string().contains("DecodeParms"), "{err}");
}

#[test]
fn the_predictor_on_the_flate_stage_of_an_array_still_bakes() {
    let on_flate = dictionary! { "Predictor" => 15, "Columns" => 2, "Colors" => 1 };
    let bytes = image_with(Object::Array(vec![
        Object::Null,
        Object::Dictionary(on_flate),
    ]));
    let b = bake_page_images(&page(&bytes), &PdfImageOptions::default());
    assert!(b.refused.is_empty(), "{:?}", b.refused);
    assert_eq!(b.written.len(), 1);
}
