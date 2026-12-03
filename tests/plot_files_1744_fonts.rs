//! Issue #1744: the fonts a drawing's text styles name, read from a directory the caller gives.
//! This file pins the loader, the stored default and the PC3's PMP name; `pvec_1744_fonts.rs` pins
//! what a plot does with them. Needs `--features pvec-convert`.

#![cfg(feature = "pvec-convert")]

use std::fs;
use std::path::PathBuf;

use libviprs::cad::plot_defaults::{self, PlotDefaultFile};
use libviprs::cad::plot_files::{
    MAX_PLOT_FONT_BYTES, Pc3File, PlotDevice, default_pc3, load_pc3, load_shx_font,
};

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("libviprs-1744-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

/// A shapes 1.0 file with one glyph, 'L', and the font info glyph 0 (above 10, below 3).
fn tiny_shx() -> Vec<u8> {
    let mut v = b"AutoCAD-86 shapes 1.0\r\n\x1a".to_vec();
    let info: Vec<u8> = [b"TINY\0".as_slice(), &[10, 3, 0, 0]].concat();
    let l: Vec<u8> = [b"L\0".as_slice(), &[0xA4, 0x50, 0]].concat();
    for n in [0u16, 76, 2] {
        v.extend_from_slice(&n.to_le_bytes());
    }
    for (n, d) in [(0u16, &info), (76, &l)] {
        v.extend_from_slice(&n.to_le_bytes());
        v.extend_from_slice(&(d.len() as u16).to_le_bytes());
    }
    v.extend_from_slice(&info);
    v.extend_from_slice(&l);
    v
}

#[test]
fn a_good_shx_loads_and_has_its_glyph() {
    let font = load_shx_font(&tiny_shx()).unwrap();
    assert!(font.glyph(76).is_some());
}

#[test]
fn a_font_over_the_byte_cap_is_refused_before_it_is_parsed() {
    let e = load_shx_font(&vec![0u8; MAX_PLOT_FONT_BYTES + 1]).unwrap_err();
    assert_eq!(e.code(), "plot-file-too-large");
}

#[test]
fn bytes_that_are_not_a_font_are_unreadable() {
    let e = load_shx_font(b"this is not a font at all.......").unwrap_err();
    assert_eq!(e.code(), "plot-file-unreadable");
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn the_fonts_directory_is_a_stored_default() {
    let cfg = scratch("default-cfg");
    let fonts = scratch("default-fonts");
    let text = fonts.to_str().unwrap().as_bytes().to_vec();
    plot_defaults::store(&cfg, PlotDefaultFile::Fonts, &text).unwrap();
    let back = plot_defaults::load(&cfg, PlotDefaultFile::Fonts)
        .unwrap()
        .unwrap();
    assert_eq!(
        PathBuf::from(String::from_utf8(back).unwrap()),
        fs::canonicalize(&fonts).unwrap()
    );
    assert!(cfg.join("plot/fonts.dir").is_file());
    assert!(plot_defaults::clear(&cfg, PlotDefaultFile::Fonts).unwrap());
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn a_relative_fonts_default_is_refused() {
    let cfg = scratch("default-rel");
    let e = plot_defaults::store(&cfg, PlotDefaultFile::Fonts, b"fonts").unwrap_err();
    assert_eq!(e.code(), "plot-default-unreadable");
}

fn pc3_with_pmp(name: &str) -> PlotDevice {
    let text = String::from_utf8(include_bytes!("../src/cad/default-pdf.pc3").to_vec()).unwrap();
    let text = text.replacen(
        "\"custom\" :",
        &format!("\"pmp_file_name\" : \"C:\\\\Plotters\\\\PMP Files\\\\{name}\",\n  \"custom\" :"),
        1,
    );
    let Pc3File::Json(pc3) = load_pc3(text.as_bytes()).unwrap() else {
        panic!("a JSON PC3");
    };
    PlotDevice::from_pc3(&pc3).unwrap()
}

#[test]
fn a_pc3_that_names_a_pmp_gives_its_bare_file_name() {
    assert_eq!(
        pc3_with_pmp("HP DesignJet.pmp").pmp.as_deref(),
        Some("HP DesignJet.pmp")
    );
}

#[test]
fn a_pc3_that_names_none_has_none() {
    assert_eq!(PlotDevice::from_pc3(&default_pc3()).unwrap().pmp, None);
}
