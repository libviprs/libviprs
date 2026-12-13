use std::path::{Path, PathBuf};

use libviprs::engine::{EngineConfig, raster_verify};
use libviprs::manifest::GenerationSettings;
use libviprs::observe::NoopObserver;
use libviprs::planner::{Layout, PyramidPlan, PyramidPlanner};
use libviprs::pmtiles::{Compression, LibviprsMetadata, Metadata, TileType, Writer, WriterOptions};
use libviprs::pyramid_reader::{PmTilesPyramidReader, PyramidReadError, PyramidReader};
use libviprs::sink::{SinkError, Tile, TileFormat, TileSink};
use libviprs::sink_pmtiles::PmTilesSink;
use libviprs::source::DecodeLimits;
use libviprs::stream_verify::verify_from_strip_source;
use libviprs::streaming::RasterStripSource;
use libviprs::{EngineBuilder, FsSink, PixelFormat, Raster};

fn gradient(w: u32, h: u32) -> Raster {
    let mut data = vec![0u8; w as usize * h as usize * 3];
    for y in 0..h {
        for x in 0..w {
            let off = (y as usize * w as usize + x as usize) * 3;
            data[off] = (x % 251) as u8;
            data[off + 1] = (y % 241) as u8;
            data[off + 2] = ((x * 7 + y * 13) % 239) as u8;
        }
    }
    Raster::new(w, h, PixelFormat::Rgb8, data).expect("a gradient raster is well formed")
}

fn plan(w: u32, h: u32, tile: u32, layout: Layout) -> PyramidPlan {
    PyramidPlanner::new(w, h, tile, 0, layout)
        .expect("a square plan is valid")
        .plan()
}

struct FormatBlind(FsSink);

impl TileSink for FormatBlind {
    fn write_tile(&self, tile: &Tile) -> Result<(), SinkError> {
        self.0.write_tile(tile)
    }

    fn finish(&self) -> Result<(), SinkError> {
        self.0.finish()
    }

    fn checkpoint_root(&self) -> Option<&Path> {
        self.0.checkpoint_root()
    }
}

fn webp_tree(dir: &Path, plan_: &PyramidPlan, src: &Raster) -> PathBuf {
    let root = dir.join("webp-tiles");
    let sink = FsSink::new(&root, plan_.clone()).with_format(TileFormat::Webp);
    EngineBuilder::new(src, plan_.clone(), sink)
        .run()
        .expect("a webp pyramid generates");
    root
}

#[test]
fn the_probe_set_is_derived_from_the_enum() {
    assert_eq!(TileFormat::Webp.extension(), "webp");

    assert_eq!(TileFormat::Webp.extensions(), &["webp"]);
    assert_eq!(
        TileFormat::Jpeg { quality: 80 }.extensions(),
        &["jpeg", "jpg"]
    );

    let probe = TileFormat::candidate_extensions();
    assert_eq!(
        probe,
        vec!["raw", "png", "jpeg", "jpg", "webp"],
        "the fallback probe set is the union of every variant's spellings, in \
         the order the hand-written copies used, with webp appended"
    );

    for fmt in TileFormat::ALL {
        for ext in fmt.extensions() {
            assert!(
                probe.contains(ext),
                "{fmt:?} can be stored as .{ext} and a blind probe would never look for it"
            );
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_webp_tree_verifies_through_a_format_blind_sink_streaming() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let p = plan(512, 512, 256, Layout::Xyz);
    let src = gradient(p.image_width, p.image_height);
    let root = webp_tree(dir.path(), &p, &src);

    let written = std::fs::read_dir(&root).expect("the tree exists").count();
    assert!(written > 0, "the webp run wrote nothing to {root:?}");

    let blind = FormatBlind(FsSink::new(&root, p.clone()).with_format(TileFormat::Webp));
    assert_eq!(
        blind.content_format(),
        None,
        "this cell is only about the None branch; a wrapper that pinned the \
         format would take the other one"
    );

    let strip = RasterStripSource::new(&src);
    let res = verify_from_strip_source(&strip, &p, &blind, &EngineConfig::default(), &NoopObserver)
        .expect("a webp tree verifies through a format-blind sink");
    assert_eq!(res.tiles_produced, 0, "verify must not write tiles");
    assert_eq!(res.levels_processed, p.levels.len() as u32);
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_webp_tree_verifies_through_a_format_blind_sink_monolithic() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let p = plan(512, 512, 256, Layout::Xyz);
    let src = gradient(p.image_width, p.image_height);
    let root = webp_tree(dir.path(), &p, &src);

    let blind = FormatBlind(FsSink::new(&root, p.clone()).with_format(TileFormat::Webp));
    let res = raster_verify(&src, &p, &blind, &EngineConfig::default(), &NoopObserver)
        .expect("a webp tree verifies through raster_verify too");
    assert_eq!(res.tiles_produced, 0, "verify must not write tiles");
    assert_eq!(res.levels_processed, p.levels.len() as u32);
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_webp_tree_with_a_hole_still_fails_through_a_format_blind_sink() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let p = plan(512, 512, 256, Layout::Xyz);
    let src = gradient(p.image_width, p.image_height);
    let root = webp_tree(dir.path(), &p, &src);

    let victim = p.tile_coords().next().expect("the plan has a tile");
    let rel = p
        .tile_path(victim, "webp")
        .expect("the victim is inside the plan");
    std::fs::remove_file(root.join(&rel)).expect("the victim tile was on disk as .webp");

    let blind = FormatBlind(FsSink::new(&root, p.clone()).with_format(TileFormat::Webp));
    let strip = RasterStripSource::new(&src);
    verify_from_strip_source(&strip, &p, &blind, &EngineConfig::default(), &NoopObserver)
        .expect_err("a missing webp tile must not verify");
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_pmtiles_webp_archive_round_trips_pixel_exact() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let p = plan(512, 512, 256, Layout::Xyz);
    let src = gradient(p.image_width, p.image_height);

    let archive = dir.path().join("pyramid.pmtiles");
    let sink = PmTilesSink::builder(&archive)
        .plan(p.clone())
        .tile_format(TileFormat::Webp)
        .build()
        .expect("a webp archive sink builds");
    EngineBuilder::new(&src, p.clone(), sink)
        .run()
        .expect("the webp archive run succeeds");

    let raw_root = dir.path().join("raw-tiles");
    EngineBuilder::new(
        &src,
        p.clone(),
        FsSink::new(&raw_root, p.clone()).with_format(TileFormat::Raw),
    )
    .run()
    .expect("the raw run succeeds");

    let reader = PmTilesPyramidReader::try_open(&archive).expect("the archive reopens");
    assert_eq!(
        reader.reader().tile_format(),
        TileType::Webp,
        "the header must record webp"
    );
    assert_eq!(
        reader.reader().tile_format().to_byte(),
        0x04,
        "webp is wire byte 0x04"
    );
    assert_eq!(
        reader
            .describe()
            .expect("the archive describes itself")
            .format,
        Some(TileFormat::Webp)
    );

    let mut compared = 0usize;
    for coord in p.tile_coords() {
        let stored = reader
            .tile(coord)
            .expect("reading a planned tile is not an error")
            .unwrap_or_else(|| panic!("the archive is missing {coord:?}"));
        let decoded = libviprs::decode_webp(&stored, DecodeLimits::default())
            .expect("the stored bytes are webp");

        let rel = p
            .tile_path(coord, "raw")
            .expect("the coord is inside the plan");
        let want = std::fs::read(raw_root.join(&rel)).expect("the raw sibling tile is on disk");

        assert_eq!(
            decoded.data(),
            want.as_slice(),
            "{coord:?} did not survive the webp round trip byte for byte"
        );
        compared += 1;
    }
    assert_eq!(
        compared,
        p.tile_coords().count(),
        "every planned coordinate must have been compared"
    );
    assert!(compared > 0, "the plan addressed no tiles");
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_foreign_webp_archive_reports_its_format() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let archive = dir.path().join("foreign.pmtiles");
    write_foreign_archive(&archive, TileType::Webp, Metadata::default());

    let reader = PmTilesPyramidReader::try_open(&archive).expect("the archive reopens");
    let meta = reader
        .reader()
        .metadata()
        .expect("a default Metadata parses");
    assert!(
        meta.vnd_libviprs.is_none(),
        "this cell is about an archive with no libviprs namespace"
    );
    assert_eq!(
        reader
            .describe()
            .expect("a foreign archive still describes itself")
            .format,
        Some(TileFormat::Webp)
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn an_archive_from_a_newer_libviprs_is_named_rather_than_blanked() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let archive = dir.path().join("from-the-future.pmtiles");

    let mut vnd = LibviprsMetadata::default();
    vnd.libviprs_version = "9.9.9".to_string();
    vnd.extra.insert(
        "generation".to_string(),
        serde_json::json!({
            "tile_size": 256,
            "overlap": 0,
            "layout": "xyz",
            "format": {"kind": "avif"},
            "concurrency": 4,
            "background_rgb": [0, 0, 0],
            "blank_strategy": {"kind": "emit"},
        }),
    );
    let mut meta = Metadata::default();
    meta.name = Some("written by a newer libviprs".to_string());
    meta.vnd_libviprs = Some(vnd);

    write_foreign_archive(&archive, TileType::Avif, meta);

    let reader = PmTilesPyramidReader::try_open(&archive).expect("the archive reopens");
    reader
        .reader()
        .metadata()
        .expect_err("this build must not be able to parse an avif format variant");

    let err = reader
        .describe()
        .expect_err("an unreadable libviprs namespace is an answer, not a blank");
    match &err {
        PyramidReadError::MetadataFromANewerLibviprs {
            libviprs_version, ..
        } => assert_eq!(
            libviprs_version, "9.9.9",
            "the error has to name the version that wrote the archive, \
             because that is the whole actionable content of it"
        ),
        other => panic!("expected MetadataFromANewerLibviprs, got {other:?}"),
    }
    assert!(
        err.to_string().contains("9.9.9"),
        "the rendered message names the writing version too, got: {err}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_foreign_archive_with_unparseable_metadata_still_describes() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let archive = dir.path().join("foreign-broken.pmtiles");

    let mut meta = Metadata::default();
    meta.extra.insert("type".to_string(), serde_json::json!(5));
    write_foreign_archive(&archive, TileType::Png, meta);

    let reader = PmTilesPyramidReader::try_open(&archive).expect("the archive reopens");
    reader
        .reader()
        .metadata()
        .expect_err("a numeric `type` is not parseable as the spec's string");

    let described = reader
        .describe()
        .expect("a foreign archive that libviprs never touched still describes itself");
    assert_eq!(
        described.format,
        Some(TileFormat::Png),
        "the header's tile type is still readable and still the answer"
    );
    assert_eq!(described.tile_size, None);
    assert_eq!(described.layout, None);
}

#[test]
fn the_manifest_wire_shape_for_webp_parses_back() {
    let wire = r#"{"tile_size":256,"overlap":0,"layout":"xyz","format":{"kind":"webp"},"#
        .to_string()
        + r#""concurrency":4,"background_rgb":[0,0,0],"blank_strategy":{"kind":"emit"}}"#;
    let settings: GenerationSettings =
        serde_json::from_str(&wire).expect("the webp wire shape parses");
    assert_eq!(settings.format, TileFormat::Webp);

    let back = serde_json::to_string(&settings).expect("it serialises back");
    assert!(
        back.contains(r#""format":{"kind":"webp"}"#),
        "expected a bare webp tag, got: {back}"
    );
}

fn write_foreign_archive(path: &Path, tile_type: TileType, metadata: Metadata) {
    let scratch = path.parent().expect("the archive has a parent directory");
    let options = WriterOptions::default()
        .with_tile_type(tile_type)
        .with_tile_compression(Compression::None)
        .with_metadata(metadata);
    let payload = b"not really an image".to_vec();
    let mut writer = Writer::new(
        std::fs::File::create(path).expect("the archive file is creatable"),
        scratch,
        options,
    )
    .expect("the writer opens its scratch files");
    writer
        .add_tile(0, 0, 0, &payload)
        .expect("one tile goes in");
    writer.finish().expect("the archive finalises");
}
