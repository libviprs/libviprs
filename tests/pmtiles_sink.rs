use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use libviprs::engine::{BlankTileStrategy, EngineConfig};
use libviprs::planner::{Layout, PyramidPlan, PyramidPlanner, TileCoord};
use libviprs::pmtiles::directory::deserialize_entries;
use libviprs::pmtiles::header::HEADER_BYTES;
use libviprs::pmtiles::tileid::zxy_to_tileid;
use libviprs::pmtiles::{
    Compression, Entry, Header, Layout as ArchiveLayout, Metadata, TileType, WriterOptions,
};
use libviprs::pyramid_reader::{DirectoryPyramidReader, PyramidReader};
use libviprs::resume::{ResumeMode, ResumePolicy};
use libviprs::sink::{EmissionOrder, SinkError, Tile, TileFormat, TileSink};
use libviprs::sink_pmtiles::{PmTilesSink, tile_coord_to_zxy};
use libviprs::{EngineBuilder, EngineError, EngineKind, FsSink, PixelFormat, Raster};

#[path = "common/pmtiles_oracle.rs"]
mod oracle;

const DECOMPRESS_CEILING: usize = 1 << 22;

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

fn uniform(w: u32, h: u32) -> Raster {
    Raster::new(
        w,
        h,
        PixelFormat::Rgb8,
        vec![0xf0; w as usize * h as usize * 3],
    )
    .expect("a uniform raster is well formed")
}

fn plan_for(w: u32, h: u32, tile: u32, layout: Layout) -> PyramidPlan {
    PyramidPlanner::new(w, h, tile, 0, layout)
        .expect("a square power-of-two plan is valid")
        .plan()
}

struct Walked {
    header: Header,
    tiles: BTreeMap<u64, Vec<u8>>,
}

impl Walked {
    fn tile(&self, coord: TileCoord) -> Option<&Vec<u8>> {
        let z = u8::try_from(coord.level).ok()?;
        self.tiles
            .get(&zxy_to_tileid(z, coord.col, coord.row).ok()?)
    }
}

fn section(bytes: &[u8], header: &Header, offset: u64, length: u64) -> Vec<u8> {
    let start = usize::try_from(offset).expect("a unit-scale archive fits in a usize");
    let end = start + usize::try_from(length).expect("a unit-scale section fits in a usize");
    header
        .internal_compression
        .decompress(&bytes[start..end], DECOMPRESS_CEILING)
        .expect("the writer compresses its own sections with something it can read back")
}

fn push_run(tiles: &mut BTreeMap<u64, Vec<u8>>, bytes: &[u8], header: &Header, entry: Entry) {
    let start = usize::try_from(header.tile_data_offset + entry.offset)
        .expect("a unit-scale archive fits in a usize");
    let blob = bytes[start..start + entry.length as usize].to_vec();
    for i in 0..u64::from(entry.run_length) {
        let previous = tiles.insert(entry.tile_id + i, blob.clone());
        assert!(
            previous.is_none(),
            "tile id {} was addressed twice by one archive",
            entry.tile_id + i
        );
    }
}

fn walk(path: &Path) -> Walked {
    let bytes =
        std::fs::read(path).unwrap_or_else(|e| panic!("{} unreadable: {e}", path.display()));
    let header = Header::try_decode(&bytes[..HEADER_BYTES]).expect("the sink wrote a v3 header");

    let root = section(&bytes, &header, header.root_offset, header.root_length);
    let mut tiles = BTreeMap::new();
    for entry in deserialize_entries(&root).expect("the root directory parses") {
        if entry.is_leaf() {
            let leaf = section(
                &bytes,
                &header,
                header.leaf_directories_offset + entry.offset,
                u64::from(entry.length),
            );
            for inner in deserialize_entries(&leaf).expect("a leaf directory parses") {
                assert!(!inner.is_leaf(), "this writer emits no leaves under leaves");
                push_run(&mut tiles, &bytes, &header, inner);
            }
        } else {
            push_run(&mut tiles, &bytes, &header, entry);
        }
    }
    Walked { header, tiles }
}

fn walk_metadata(path: &Path) -> Metadata {
    let bytes = std::fs::read(path).expect("the archive is readable");
    let header = Header::try_decode(&bytes[..HEADER_BYTES]).expect("the sink wrote a v3 header");
    let raw = section(
        &bytes,
        &header,
        header.metadata_offset,
        header.metadata_length,
    );
    Metadata::try_from_json(&raw).expect("the sink wrote parseable metadata")
}

fn walk_metadata_json(path: &Path) -> serde_json::Value {
    let bytes = std::fs::read(path).expect("the archive is readable");
    let header = Header::try_decode(&bytes[..HEADER_BYTES]).expect("the sink wrote a v3 header");
    let raw = section(
        &bytes,
        &header,
        header.metadata_offset,
        header.metadata_length,
    );
    serde_json::from_slice(&raw).expect("the sink wrote JSON metadata")
}

fn run_into_archive(src: &Raster, plan: &PyramidPlan, dir: &Path) -> PathBuf {
    let out = dir.join("pyramid.pmtiles");
    let sink = PmTilesSink::builder(&out)
        .plan(plan.clone())
        .build()
        .expect("a PNG XYZ sink builds");
    EngineBuilder::new(src, plan.clone(), sink)
        .run()
        .expect("a unit-scale run into a PMTiles archive succeeds");
    out
}

fn run_into_directory(src: &Raster, plan: &PyramidPlan, dir: &Path) -> PathBuf {
    let root = dir.join("tree");
    let sink = FsSink::new(&root, plan.clone());
    EngineBuilder::new(src, plan.clone(), sink)
        .run()
        .expect("a unit-scale run into a directory succeeds");
    root
}

#[test]
#[cfg_attr(miri, ignore)]
fn an_engine_run_produces_an_archive_holding_every_planned_tile() {
    let dir = tempfile::tempdir().expect("tempdir");
    let plan = plan_for(1024, 768, 256, Layout::Xyz);
    let src = gradient(1024, 768);

    let archive = run_into_archive(&src, &plan, dir.path());
    let tree = run_into_directory(&src, &plan, dir.path());

    let coords: Vec<TileCoord> = plan.tile_coords().collect();
    assert!(
        coords.len() >= 4,
        "the positive control: a plan with fewer than four tiles cannot tell a \
         working sink from one that writes nothing, got {}",
        coords.len()
    );

    let walked = walk(&archive);
    assert_eq!(
        walked.tiles.len(),
        coords.len(),
        "the archive addresses a different number of tiles than the plan has"
    );
    assert_eq!(
        walked.header.addressed_tiles_count,
        coords.len() as u64,
        "the header's addressed count disagrees with the plan"
    );

    let fs = DirectoryPyramidReader::try_open(&tree, plan.clone(), TileFormat::Png)
        .expect("the directory the run just filled opens");
    for coord in &coords {
        let from_archive = walked
            .tile(*coord)
            .unwrap_or_else(|| panic!("{coord:?} is missing from the archive"));
        let from_tree = fs
            .tile(*coord)
            .expect("the directory reader answers")
            .unwrap_or_else(|| panic!("{coord:?} is missing from the tree"));
        assert_eq!(
            from_archive, &from_tree,
            "{coord:?} differs between the archive and the loose-file tree"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_coordinate_mapping_matches_the_oracle_tile_ids() {
    let vectors = oracle::tileid_vectors();
    let rows = oracle::tile_id_rows(&vectors, "convention_discriminators");
    assert_eq!(
        rows.len(),
        12,
        "the discriminating set is twelve rows; a parse that found fewer would \
         pass every loop below vacuously"
    );

    for row in &rows {
        let coord = TileCoord {
            level: u32::from(row.z),
            col: row.x,
            row: row.y,
        };
        let (z, x, y) = tile_coord_to_zxy(coord).expect("a discriminator is addressable");
        assert_eq!(
            (z, x, y),
            (row.z, row.x, row.y),
            "level/col/row must map straight onto z/x/y"
        );
        assert_eq!(
            zxy_to_tileid(z, x, y).expect("a discriminator has an id"),
            row.tile_id,
            "({z}, {x}, {y}) must be tile id {}",
            row.tile_id
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn duplicate_tiles_collapse_to_one_payload_on_the_default_strategy() {
    let dir = tempfile::tempdir().expect("tempdir");
    let plan = plan_for(1024, 1024, 256, Layout::Xyz);
    let out = dir.path().join("dupes.pmtiles");

    assert_eq!(
        EngineConfig::default().dedupe_strategy,
        None,
        "this test is about the DEFAULT strategy; if the default changed the \
         trap it guards moved with it"
    );

    let sink = PmTilesSink::builder(&out)
        .plan(plan.clone())
        .build()
        .expect("the sink builds");
    let top = plan
        .levels
        .iter()
        .map(|level| level.level)
        .max()
        .expect("a plan has levels");
    let mut addressed = 0u64;
    for coord in plan.tile_coords().filter(|c| c.level == top) {
        sink.write_tile(&Tile {
            coord,
            raster: uniform(256, 256),
            blank: false,
        })
        .expect("the sink takes a tile");
        addressed += 1;
    }
    sink.finish().expect("the archive publishes");

    assert!(
        addressed > 1,
        "the negative control: one payload out of one tile proves nothing, got \
         {addressed} tiles"
    );

    let walked = walk(&out);
    assert_eq!(walked.header.addressed_tiles_count, addressed);
    assert_eq!(
        walked.header.tile_contents_count, 1,
        "{addressed} identical tiles are one stored payload"
    );
    let distinct: BTreeSet<&Vec<u8>> = walked.tiles.values().collect();
    assert_eq!(
        distinct.len(),
        1,
        "and every id resolves to that one payload"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn an_engine_run_collapses_its_identical_tiles() {
    let dir = tempfile::tempdir().expect("tempdir");
    let plan = plan_for(1024, 1024, 256, Layout::Xyz);
    let archive = run_into_archive(&uniform(1024, 1024), &plan, dir.path());
    let walked = walk(&archive);

    let mut groups: BTreeMap<&Vec<u8>, usize> = BTreeMap::new();
    for blob in walked.tiles.values() {
        *groups.entry(blob).or_default() += 1;
    }
    assert_eq!(
        walked.header.tile_contents_count as usize,
        groups.len(),
        "the header's payload count must be the number of distinct payloads \
         actually stored"
    );
    assert!(
        groups.len() < walked.tiles.len(),
        "a uniform pyramid that stores one payload per tile has deduped nothing"
    );
    let biggest = groups.values().copied().max().unwrap_or_default();
    assert!(
        biggest >= 16,
        "the sixteen tiles of the full-resolution level are the same bytes and \
         must share one payload, biggest group was {biggest}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn blank_tiles_are_stored_as_real_tiles_rather_than_skipped_or_marked() {
    let dir = tempfile::tempdir().expect("tempdir");
    let plan = plan_for(512, 512, 256, Layout::Xyz);
    let src = uniform(512, 512);
    let out = dir.path().join("blank.pmtiles");

    let sink = PmTilesSink::builder(&out)
        .plan(plan.clone())
        .build()
        .expect("the sink builds");
    EngineBuilder::new(&src, plan.clone(), sink)
        .with_blank_strategy(BlankTileStrategy::Placeholder)
        .run()
        .expect("a placeholder run into a PMTiles archive succeeds");

    let walked = walk(&out);
    let coords: Vec<TileCoord> = plan.tile_coords().collect();
    assert_eq!(
        walked.tiles.len(),
        coords.len(),
        "a blank tile is still a tile and still needs an id"
    );
    for coord in &coords {
        let blob = walked
            .tile(*coord)
            .unwrap_or_else(|| panic!("{coord:?} was skipped"));
        assert!(
            blob.starts_with(&[0x89, b'P', b'N', b'G']),
            "{coord:?} stored {} bytes that are not a PNG, so the placeholder \
             marker reached the archive",
            blob.len()
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn content_format_is_the_configured_format() {
    let dir = tempfile::tempdir().expect("tempdir");
    let plan = plan_for(256, 256, 256, Layout::Xyz);

    let png = PmTilesSink::builder(dir.path().join("a.pmtiles"))
        .plan(plan.clone())
        .build()
        .expect("a PNG sink builds");
    assert_eq!(png.content_format(), Some(TileFormat::Png));

    let jpeg = PmTilesSink::builder(dir.path().join("b.pmtiles"))
        .plan(plan.clone())
        .tile_format(TileFormat::Jpeg { quality: 71 })
        .build()
        .expect("a JPEG sink builds");
    assert_eq!(
        jpeg.content_format(),
        Some(TileFormat::Jpeg { quality: 71 })
    );

    let config = EngineConfig::default();
    let contract = libviprs::resume::PlanContract::from_engine(&config, &jpeg);
    assert_eq!(
        contract.format,
        Some(TileFormat::Jpeg { quality: 71 }),
        "the resume contract reads the format through the sink"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_engine_config_reaches_the_archive_metadata() {
    let dir = tempfile::tempdir().expect("tempdir");
    let plan = plan_for(512, 512, 256, Layout::Xyz);
    let archive = dir.path().join("meta.pmtiles");
    let sink = PmTilesSink::builder(&archive)
        .plan(plan.clone())
        .build()
        .expect("the sink builds");
    EngineBuilder::new(&gradient(512, 512), plan.clone(), sink)
        .with_concurrency(3)
        .run()
        .expect("a run with three workers succeeds");

    let meta = walk_metadata(&archive);
    let vnd = meta
        .vnd_libviprs
        .expect("the sink stamps its own namespace into the metadata");
    assert_eq!(vnd.coordinate_convention, "zxy");
    let generation = vnd
        .generation
        .expect("record_engine_config gives the namespace its generation block");
    assert_eq!(generation.tile_size, 256);
    assert_eq!(generation.layout, Layout::Xyz);
    assert_eq!(generation.format, TileFormat::Png);
    assert_eq!(
        generation.concurrency, 3,
        "the run's worker count comes from the engine config the hook captured, \
         and 3 is a value no fallback produces"
    );

    let source = vnd.source.expect("the source block records the raster");
    assert_eq!((source.width, source.height), (512, 512));
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_archive_metadata_records_centring_and_skip_blanks() {
    let dir = tempfile::tempdir().expect("tempdir");
    let src = gradient(500, 300);
    let flags = |name: &str, centre: bool, skip: bool| {
        let plan = PyramidPlanner::new(500, 300, 256, 0, Layout::Xyz)
            .expect("the plan is valid")
            .with_centre(centre)
            .plan();
        let archive = dir.path().join(name);
        let sink = PmTilesSink::builder(&archive)
            .plan(plan.clone())
            .build()
            .expect("the sink builds");
        EngineBuilder::new(&src, plan, sink)
            .with_skip_blanks(skip)
            .run()
            .expect("the run succeeds");
        let v = walk_metadata_json(&archive);
        let generation = &v["vnd.libviprs"]["generation"];
        assert!(
            generation.is_object(),
            "the archive carries a generation block"
        );
        let flag = |key: &str| generation[key].as_bool().unwrap_or(false);
        (flag("centre"), flag("skip_blanks"))
    };

    assert_eq!(
        flags("flagged.pmtiles", true, true),
        (true, true),
        "a centred skip_blanks run must say so in the archive"
    );
    assert_eq!(
        flags("plain.pmtiles", false, false),
        (false, false),
        "the control: a plain run records neither"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_archive_zoom_range_is_the_plan_level_range() {
    let dir = tempfile::tempdir().expect("tempdir");
    let plan = plan_for(512, 512, 256, Layout::Xyz);
    let archive = run_into_archive(&gradient(512, 512), &plan, dir.path());
    let walked = walk(&archive);

    let levels: Vec<u32> = plan.levels.iter().map(|l| l.level).collect();
    assert_eq!(
        u32::from(walked.header.min_zoom),
        *levels.iter().min().expect("a plan has levels")
    );
    assert_eq!(
        u32::from(walked.header.max_zoom),
        *levels.iter().max().expect("a plan has levels")
    );
    assert_eq!(walked.header.tile_type, TileType::Png);
    assert_eq!(walked.header.tile_compression, Compression::None);
}

#[test]
#[cfg_attr(miri, ignore)]
fn sync_pending_pushes_the_staged_payloads_out_of_the_buffer() {
    let dir = tempfile::tempdir().expect("tempdir");
    let plan = plan_for(512, 512, 256, Layout::Xyz);
    let out = dir.path().join("durable.pmtiles");
    let sink = PmTilesSink::builder(&out)
        .plan(plan.clone())
        .build()
        .expect("the sink builds");
    sink.arm_durability_tracking();

    let mut written = 0usize;
    for coord in plan.tile_coords().take(6) {
        let tile = Tile {
            coord,
            raster: gradient(64, 64),
            blank: false,
        };
        sink.write_tile(&tile).expect("the sink takes a tile");
        written += 1;
    }
    assert!(
        written >= 4,
        "the positive control: fewer than four tiles is not a buffer"
    );

    let (files, before) = staging(dir.path(), &out);
    assert!(
        files >= 1,
        "the positive control: no staging file means this test is measuring \
         nothing at all"
    );
    assert_eq!(
        before, 0,
        "the control: the staged payloads must still be in the writer's buffer, \
         otherwise the barrier below is not what put them on disk"
    );

    sink.sync_pending().expect("the durability barrier runs");

    let (_, after) = staging(dir.path(), &out);
    assert!(
        after > 0,
        "sync_pending left {after} staged bytes on disk for {written} tiles"
    );
}

fn staging(dir: &Path, archive: &Path) -> (usize, u64) {
    let mut files = 0;
    let mut bytes = 0;
    for entry in std::fs::read_dir(dir).expect("the output directory is readable") {
        let entry = entry.expect("a directory entry");
        if entry.path() == archive || entry.path().is_dir() {
            continue;
        }
        files += 1;
        bytes += entry.metadata().expect("stat").len();
    }
    (files, bytes)
}

#[test]
#[cfg_attr(miri, ignore)]
fn overwrite_leaves_the_unrelated_file_beside_the_archive_alone() {
    let dir = tempfile::tempdir().expect("tempdir");
    let bystander = dir.path().join("notes.txt");
    std::fs::write(&bystander, b"someone else's file").expect("write the bystander");

    let plan = plan_for(512, 512, 256, Layout::Xyz);
    let out = dir.path().join("over.pmtiles");
    let sink = PmTilesSink::builder(&out)
        .plan(plan.clone())
        .build()
        .expect("the sink builds");

    EngineBuilder::new(&gradient(512, 512), plan, sink)
        .with_resume(ResumePolicy::overwrite())
        .run()
        .expect("an Overwrite run into a PMTiles archive is not refused");

    assert_eq!(
        std::fs::read(&bystander).expect("the bystander survives"),
        b"someone else's file",
        "Overwrite wiped a file it does not own"
    );
    assert!(out.is_file(), "the archive was still produced");
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_sink_exposes_no_checkpoint_root() {
    let dir = tempfile::tempdir().expect("tempdir");
    let plan = plan_for(256, 256, 256, Layout::Xyz);
    let sink = PmTilesSink::builder(dir.path().join("cp.pmtiles"))
        .plan(plan)
        .build()
        .expect("the sink builds");

    assert!(
        sink.checkpoint_root().is_none(),
        "a single-file archive has no directory of tiles to checkpoint against, \
         and anything it returned here would be wiped on Overwrite"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_second_sink_on_one_archive_is_refused() {
    let dir = tempfile::tempdir().expect("tempdir");
    let plan = plan_for(256, 256, 256, Layout::Xyz);
    let out = dir.path().join("contended.pmtiles");

    let first = PmTilesSink::builder(&out)
        .plan(plan.clone())
        .build()
        .expect("the first sink takes the lock");
    assert!(
        first.job_dir().is_dir(),
        "the lock lives in a sidecar directory the sink owns"
    );

    let second = PmTilesSink::builder(&out).plan(plan.clone()).build();
    match second {
        Err(SinkError::RunLock(libviprs::ResumeError::Locked { .. })) => {}
        other => panic!("a second sink on one archive must be refused, got {other:?}"),
    }

    drop(first);
    PmTilesSink::builder(&out)
        .plan(plan)
        .build()
        .expect("the lock is released with the sink that held it");
}

#[test]
#[cfg_attr(miri, ignore)]
fn resume_is_refused_by_name() {
    let dir = tempfile::tempdir().expect("tempdir");
    let plan = plan_for(256, 256, 256, Layout::Xyz);

    let built = PmTilesSink::builder(dir.path().join("r.pmtiles"))
        .plan(plan)
        .resume_mode(ResumeMode::Resume)
        .build();
    match built {
        Err(SinkError::UnsupportedResumeMode {
            mode: ResumeMode::Resume,
        }) => {}
        other => panic!("Resume must be refused by name, got {other:?}"),
    }
    assert!(
        !dir.path().join("r.pmtiles").exists(),
        "a refused build leaves nothing behind"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn verify_builds_where_resume_does_not() {
    let dir = tempfile::tempdir().expect("tempdir");
    let plan = plan_for(256, 256, 256, Layout::Xyz);

    let verify = PmTilesSink::builder(dir.path().join("v.pmtiles"))
        .plan(plan.clone())
        .resume_mode(ResumeMode::Verify)
        .build()
        .expect("Verify reads the archive through PyramidReader, so it builds");
    assert!(
        verify.job_dir().is_dir(),
        "a Verify sink takes the advisory run lock like any other, so two jobs \
         aimed at one archive still cannot overlap"
    );
    drop(verify);

    let resumed = PmTilesSink::builder(dir.path().join("r2.pmtiles"))
        .plan(plan)
        .resume_mode(ResumeMode::Resume)
        .build();
    match resumed {
        Err(SinkError::UnsupportedResumeMode {
            mode: ResumeMode::Resume,
        }) => {}
        other => panic!(
            "Resume needs the writer's staging to be reconstructible from a \
             checkpoint and it is not, so it must still be refused by name, got \
             {other:?}"
        ),
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn an_engine_resume_is_refused_rather_than_silently_regenerating() {
    let dir = tempfile::tempdir().expect("tempdir");
    let plan = plan_for(512, 512, 256, Layout::Xyz);
    let src = gradient(512, 512);

    let refused = dir.path().join("refused.pmtiles");
    let sink = PmTilesSink::try_new(&refused, plan.clone(), TileFormat::Png)
        .expect("the plain constructor builds, exactly as a caller writes it");
    let err = EngineBuilder::new(&src, plan.clone(), &sink)
        .with_resume(ResumePolicy::resume())
        .run()
        .expect_err("a PMTiles run cannot resume, so asking it to must say so");
    match err {
        EngineError::Sink(SinkError::UnsupportedResumeMode {
            mode: ResumeMode::Resume,
        }) => {}
        other => panic!("the engine must surface the sink's own typed refusal, got {other:?}"),
    }
    assert!(
        !refused.exists(),
        "a refused resume must not publish an archive: the cost this refusal \
         exists to stop is the silent re-render, not the return value"
    );
    drop(sink);

    let written = dir.path().join("written.pmtiles");
    let sink = PmTilesSink::try_new(&written, plan.clone(), TileFormat::Png)
        .expect("the plain constructor builds");
    EngineBuilder::new(&src, plan.clone(), &sink)
        .with_resume(ResumePolicy::overwrite())
        .run()
        .expect("Overwrite is a mode this sink can honour, and still runs");
    assert!(
        written.exists(),
        "the refusal is about Resume alone, so Overwrite must still publish"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_resume_refusal_survives_the_sink_wrappers() {
    let dir = tempfile::tempdir().expect("tempdir");
    let plan = plan_for(256, 256, 256, Layout::Xyz);
    let src = gradient(256, 256);

    let boxed_at = dir.path().join("boxed.pmtiles");
    let boxed: Box<dyn TileSink> = Box::new(
        PmTilesSink::try_new(&boxed_at, plan.clone(), TileFormat::Png).expect("the sink builds"),
    );
    let err = EngineBuilder::new(&src, plan.clone(), boxed)
        .with_resume(ResumePolicy::resume())
        .run()
        .expect_err("a boxed PMTiles sink refuses a resume too");
    assert!(
        matches!(
            err,
            EngineError::Sink(SinkError::UnsupportedResumeMode {
                mode: ResumeMode::Resume
            })
        ),
        "Box<dyn TileSink> must forward the refusal, got {err:?}"
    );
    assert!(!boxed_at.exists(), "and publish nothing");

    let shared_at = dir.path().join("shared.pmtiles");
    let shared = std::sync::Arc::new(
        PmTilesSink::try_new(&shared_at, plan.clone(), TileFormat::Png).expect("the sink builds"),
    );
    let err = EngineBuilder::new(&src, plan.clone(), std::sync::Arc::clone(&shared))
        .with_resume(ResumePolicy::resume())
        .run()
        .expect_err("a shared PMTiles sink refuses a resume too");
    assert!(
        matches!(
            err,
            EngineError::Sink(SinkError::UnsupportedResumeMode {
                mode: ResumeMode::Resume
            })
        ),
        "Arc<T> must forward the refusal, got {err:?}"
    );
    assert!(!shared_at.exists(), "and publish nothing");
}

#[test]
#[cfg_attr(miri, ignore)]
fn seeding_a_completed_tile_is_refused_rather_than_accepted() {
    let dir = tempfile::tempdir().expect("tempdir");
    let plan = plan_for(256, 256, 256, Layout::Xyz);
    let sink = PmTilesSink::builder(dir.path().join("seed.pmtiles"))
        .plan(plan)
        .build()
        .expect("the sink builds");

    let tile = Tile {
        coord: TileCoord {
            level: 0,
            col: 0,
            row: 0,
        },
        raster: gradient(8, 8),
        blank: false,
    };
    match sink.seed_completed_tile(&tile) {
        Err(SinkError::UnsupportedResumeMode {
            mode: ResumeMode::Resume,
        }) => {}
        other => panic!("a skipped resume tile must be refused, got {other:?}"),
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_verify_run_reports_on_the_archive_in_both_directions() {
    let dir = tempfile::tempdir().expect("tempdir");
    let plan = plan_for(512, 512, 256, Layout::Xyz);
    let src = gradient(512, 512);

    let out = dir.path().join("verify.pmtiles");
    let sink = PmTilesSink::builder(&out)
        .plan(plan.clone())
        .build()
        .expect("the sink builds");
    EngineBuilder::new(&src, plan.clone(), sink)
        .with_engine(libviprs::EngineKind::Monolithic)
        .run()
        .expect("the archive run succeeds");

    let verifier = PmTilesSink::builder(&out)
        .plan(plan.clone())
        .resume_mode(ResumeMode::Verify)
        .build()
        .expect("a Verify-mode sink builds");
    let result = EngineBuilder::new(&src, plan.clone(), verifier)
        .with_engine(libviprs::EngineKind::Monolithic)
        .with_resume(ResumePolicy::verify())
        .run()
        .expect("a sound archive verifies against the plan that wrote it");
    assert_eq!(
        result.tiles_produced, 0,
        "Verify writes nothing, so it produced no tiles"
    );

    let short = dir.path().join("short.pmtiles");
    let narrow = plan_for(512, 256, 256, Layout::Xyz);
    let sink = PmTilesSink::builder(&short)
        .plan(narrow.clone())
        .build()
        .expect("the sink builds");
    EngineBuilder::new(&gradient(512, 256), narrow, sink)
        .with_engine(libviprs::EngineKind::Monolithic)
        .run()
        .expect("the short archive run succeeds");

    let mut relabelled = plan.clone();
    relabelled.image_width = 512;
    relabelled.image_height = 256;
    let verifier = PmTilesSink::builder(&short)
        .plan(relabelled.clone())
        .resume_mode(ResumeMode::Verify)
        .build()
        .expect("a Verify-mode sink builds");
    let err = EngineBuilder::new(&gradient(512, 256), relabelled, verifier)
        .with_engine(libviprs::EngineKind::Monolithic)
        .with_resume(ResumePolicy::verify())
        .run()
        .expect_err("an archive short of the plan cannot verify");
    let missing = TileCoord {
        level: 9,
        col: 0,
        row: 1,
    };
    assert!(
        err.to_string().contains(&format!("{missing:?}")),
        "the refusal must name the coordinate it could not resolve \
         ({missing:?}), got: {err}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_layout_that_is_not_addressed_by_zxy_is_refused() {
    let dir = tempfile::tempdir().expect("tempdir");
    for layout in [Layout::DeepZoom, Layout::Zoomify] {
        let plan = plan_for(512, 512, 256, layout);
        let built = PmTilesSink::builder(dir.path().join("layout.pmtiles"))
            .plan(plan)
            .build();
        match built {
            Err(SinkError::Unsupported(msg)) => {
                assert!(
                    msg.contains("layout"),
                    "the refusal must name the layout, got {msg}"
                );
            }
            other => panic!("{layout:?} must be refused, got {other:?}"),
        }
    }

    for layout in [Layout::Xyz, Layout::Google] {
        let plan = plan_for(512, 512, 256, layout);
        PmTilesSink::builder(dir.path().join(format!("{layout:?}.pmtiles")))
            .plan(plan)
            .build()
            .unwrap_or_else(|e| panic!("{layout:?} must still build, got {e}"));
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn raw_tiles_are_refused_because_the_format_cannot_describe_them() {
    let dir = tempfile::tempdir().expect("tempdir");
    let plan = plan_for(256, 256, 256, Layout::Xyz);
    let built = PmTilesSink::builder(dir.path().join("raw.pmtiles"))
        .plan(plan)
        .tile_format(TileFormat::Raw)
        .build();
    match built {
        Err(SinkError::PmTiles(libviprs::pmtiles::PmTilesError::UnsupportedTileFormat {
            format: "raw",
        })) => {}
        other => panic!("raw pixel bytes are not a PMTiles tile, got {other:?}"),
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_builder_refuses_to_build_without_a_plan() {
    let dir = tempfile::tempdir().expect("tempdir");
    match PmTilesSink::builder(dir.path().join("noplan.pmtiles")).build() {
        Err(SinkError::MissingField("PmTilesSinkBuilder::plan")) => {}
        other => panic!("a sink without a plan must not build, got {other:?}"),
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn finishing_twice_is_a_typed_error() {
    let dir = tempfile::tempdir().expect("tempdir");
    let plan = plan_for(512, 512, 256, Layout::Xyz);
    let out = dir.path().join("twice.pmtiles");
    let sink = PmTilesSink::builder(&out)
        .plan(plan.clone())
        .build()
        .expect("the sink builds");

    for coord in plan.tile_coords() {
        let tile = Tile {
            coord,
            raster: gradient(32, 32),
            blank: false,
        };
        sink.write_tile(&tile).expect("the sink takes a tile");
    }
    sink.finish()
        .expect("the first finish publishes the archive");
    assert!(out.is_file(), "the archive is there after the first finish");

    match sink.finish() {
        Err(SinkError::Unsupported(msg)) => {
            assert!(
                msg.contains("finished"),
                "the second finish must say the sink is finished, got {msg}"
            );
        }
        other => panic!("a second finish must be a typed error, got {other:?}"),
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn writing_after_finish_is_refused() {
    let dir = tempfile::tempdir().expect("tempdir");
    let plan = plan_for(256, 256, 256, Layout::Xyz);
    let out = dir.path().join("after.pmtiles");
    let sink = PmTilesSink::builder(&out)
        .plan(plan.clone())
        .build()
        .expect("the sink builds");

    for coord in plan.tile_coords() {
        sink.write_tile(&Tile {
            coord,
            raster: gradient(16, 16),
            blank: false,
        })
        .expect("the sink takes a tile");
    }
    sink.finish().expect("finish publishes");

    let late = sink.write_tile(&Tile {
        coord: TileCoord {
            level: 0,
            col: 0,
            row: 0,
        },
        raster: gradient(16, 16),
        blank: false,
    });
    assert!(
        late.is_err(),
        "a tile written after the archive was published has nowhere to go"
    );
}

#[test]
fn the_sink_hashes_a_tile_in_exactly_one_place() {
    let source = include_str!("../src/sink_pmtiles.rs");
    assert!(
        source.len() > 4_000,
        "the positive control: this assertion is worthless if the include \
         picked up an empty or truncated file ({} bytes)",
        source.len()
    );

    let code: Vec<&str> = source
        .lines()
        .filter(|line| !line.trim_start().starts_with("//"))
        .collect();
    let code = code.join("\n");

    let digests = code.matches("content_digest_for(").count();
    assert_eq!(
        digests, 1,
        "the sink derives its digest in exactly one place"
    );
    assert!(
        !code.contains("DedupeIndex"),
        "the sink holds the run's strategy, not an index, so the hash runs with \
         nothing locked"
    );
    for forbidden in ["blake3", "content_hash(", "hash_content"] {
        assert!(
            !code.contains(forbidden),
            "the sink must not hash a tile itself; found {forbidden:?}"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_directory_reader_returns_what_the_run_wrote_and_none_elsewhere() {
    let dir = tempfile::tempdir().expect("tempdir");
    let plan = plan_for(512, 512, 256, Layout::Xyz);
    let tree = run_into_directory(&gradient(512, 512), &plan, dir.path());

    let reader = DirectoryPyramidReader::try_open(&tree, plan.clone(), TileFormat::Png)
        .expect("the tree opens");

    let mut seen = 0usize;
    for coord in plan.tile_coords() {
        let bytes = reader
            .tile(coord)
            .expect("the reader answers")
            .unwrap_or_else(|| panic!("{coord:?} is missing"));
        let on_disk = std::fs::read(
            tree.join(
                plan.tile_path(coord, "png")
                    .expect("a planned coord has a path"),
            ),
        )
        .expect("the file is there");
        assert_eq!(bytes, on_disk);
        seen += 1;
    }
    assert!(
        seen >= 4,
        "the positive control: a reader that answered nothing would pass an \
         empty loop"
    );

    let off_the_end = TileCoord {
        level: 0,
        col: 4_000,
        row: 4_000,
    };
    assert_eq!(
        reader
            .tile(off_the_end)
            .expect("out of range is not an error"),
        None,
        "a coordinate the plan does not have is absent, not a failure"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_directory_reader_resolves_a_tile_through_the_plan_not_a_literal_path() {
    let dir = tempfile::tempdir().expect("tempdir");

    let deep = plan_for(512, 512, 256, Layout::DeepZoom);
    let deep_root = dir.path().join("deep");
    EngineBuilder::new(
        &gradient(512, 512),
        deep.clone(),
        FsSink::new(&deep_root, deep.clone()),
    )
    .run()
    .expect("a DeepZoom run into a directory succeeds");

    let reader = DirectoryPyramidReader::try_open(&deep_root, deep.clone(), TileFormat::Png)
        .expect("the DeepZoom tree opens");
    let mut seen = 0usize;
    for coord in deep.tile_coords() {
        assert!(
            reader.tile(coord).expect("the reader answers").is_some(),
            "{coord:?} is missing from a DeepZoom tree, so the reader is not              reading through the plan"
        );
        seen += 1;
    }
    assert!(
        seen >= 4,
        "the positive control: an empty loop proves nothing"
    );

    let jpeg = plan_for(512, 512, 256, Layout::Xyz);
    let jpeg_root = dir.path().join("jpeg");
    let quality = TileFormat::Jpeg { quality: 80 };
    EngineBuilder::new(
        &gradient(512, 512),
        jpeg.clone(),
        FsSink::new(&jpeg_root, jpeg.clone()).with_format(quality),
    )
    .run()
    .expect("a JPEG run into a directory succeeds");

    let reader = DirectoryPyramidReader::try_open(&jpeg_root, jpeg.clone(), quality)
        .expect("the JPEG tree opens");
    let mut seen = 0usize;
    for coord in jpeg.tile_coords() {
        let bytes = reader
            .tile(coord)
            .expect("the reader answers")
            .unwrap_or_else(|| panic!("{coord:?} is missing from a JPEG tree"));
        assert!(
            bytes.starts_with(&[0xff, 0xd8, 0xff]),
            "{coord:?} came back without a JPEG signature, so the extension the              reader used was not the one the sink wrote"
        );
        seen += 1;
    }
    assert!(
        seen >= 4,
        "the positive control: an empty loop proves nothing"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_directory_reader_describes_the_pyramid() {
    let dir = tempfile::tempdir().expect("tempdir");
    let plan = plan_for(512, 512, 256, Layout::Xyz);
    let tree = run_into_directory(&gradient(512, 512), &plan, dir.path());

    let reader = DirectoryPyramidReader::try_open(&tree, plan.clone(), TileFormat::Png)
        .expect("the tree opens");
    let described = reader.describe().expect("the plan describes itself");

    assert_eq!(described.tile_size, Some(256));
    assert_eq!(described.layout, Some(Layout::Xyz));
    assert_eq!(described.format, Some(TileFormat::Png));
    assert_eq!(
        described.max_level,
        plan.levels
            .iter()
            .map(|l| l.level)
            .max()
            .expect("a plan has levels")
    );
    assert_eq!(reader.tile_format(), Some(TileFormat::Png));
}

struct OrderProbe {
    order: EmissionOrder,
    seen: Mutex<Vec<TileCoord>>,
}

impl OrderProbe {
    fn new(order: EmissionOrder) -> Self {
        Self {
            order,
            seen: Mutex::new(Vec::new()),
        }
    }

    fn tile_ids(&self) -> Vec<u64> {
        self.seen
            .lock()
            .expect("the probe's mutex is never poisoned")
            .iter()
            .map(|c| {
                let z = u8::try_from(c.level).expect("a unit-scale plan stays under zoom 32");
                zxy_to_tileid(z, c.col, c.row).expect("a planned coordinate is addressable")
            })
            .collect()
    }
}

impl TileSink for OrderProbe {
    fn write_tile(&self, tile: &Tile) -> Result<(), SinkError> {
        self.seen
            .lock()
            .expect("the probe's mutex is never poisoned")
            .push(tile.coord);
        Ok(())
    }

    fn emission_order(&self) -> EmissionOrder {
        self.order
    }
}

fn planned_tile_ids(plan: &PyramidPlan) -> BTreeSet<u64> {
    let mut ids = BTreeSet::new();
    for level in &plan.levels {
        for row in 0..level.rows {
            for col in 0..level.cols {
                let z = u8::try_from(level.level).expect("a unit-scale plan stays under zoom 32");
                ids.insert(
                    zxy_to_tileid(z, col, row).expect("a planned coordinate is addressable"),
                );
            }
        }
    }
    ids
}

fn run_with_layout(
    src: &Raster,
    plan: &PyramidPlan,
    dir: &Path,
    layout: ArchiveLayout,
    ordered: bool,
    concurrency: usize,
) -> PathBuf {
    let out = dir.join("pyramid.pmtiles");
    let sink = PmTilesSink::builder(&out)
        .plan(plan.clone())
        .writer_options(WriterOptions::default().with_layout(layout))
        .ordered_emission(ordered)
        .build()
        .expect("a PNG XYZ sink builds");
    EngineBuilder::new(src, plan.clone(), sink)
        .with_concurrency(concurrency)
        .run()
        .expect("a unit-scale run into a PMTiles archive succeeds");
    out
}

fn ordered_plan() -> PyramidPlan {
    plan_for(1024, 1024, 256, Layout::Xyz)
}

#[test]
#[cfg_attr(miri, ignore)]
fn ordered_emission_hands_the_sink_every_tile_in_ascending_tile_id_order() {
    let plan = ordered_plan();
    let src = gradient(1024, 1024);
    let expected = planned_tile_ids(&plan);
    assert!(
        expected.len() > 16,
        "the positive control: a fixture with one level per tile could not tell the orders apart, \
         got {} tiles",
        expected.len()
    );

    let probe = Arc::new(OrderProbe::new(EmissionOrder::TileId));
    EngineBuilder::new(&src, plan.clone(), Arc::clone(&probe))
        .with_concurrency(4)
        .run()
        .expect("a run into a recording sink succeeds");

    let seen = probe.tile_ids();
    assert_eq!(
        seen.len(),
        expected.len(),
        "an ordered run must still hand over every planned tile exactly once"
    );
    assert_eq!(
        seen.iter().copied().collect::<BTreeSet<_>>(),
        expected,
        "an ordered run must hand over the same set of tiles as the plan holds"
    );
    for pair in seen.windows(2) {
        assert!(
            pair[0] < pair[1],
            "tile ids must ascend, got {} then {} in {seen:?}",
            pair[0],
            pair[1]
        );
    }

    let control = Arc::new(OrderProbe::new(EmissionOrder::Cascade));
    EngineBuilder::new(&src, plan, Arc::clone(&control))
        .with_concurrency(4)
        .run()
        .expect("a run into a recording sink succeeds");
    let control_seen = control.tile_ids();
    assert!(
        control_seen.windows(2).any(|p| p[0] > p[1]),
        "the control: the default order is not ascending, so this cell can fail"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_requested_order_survives_the_sink_wrappers() {
    let plan = ordered_plan();
    let src = gradient(1024, 1024);
    let expected = planned_tile_ids(&plan);

    let borrowed = OrderProbe::new(EmissionOrder::TileId);
    EngineBuilder::new(&src, plan.clone(), &borrowed)
        .with_concurrency(4)
        .run()
        .expect("a run into a borrowed recording sink succeeds");
    let seen = borrowed.tile_ids();
    assert_eq!(
        seen.iter().copied().collect::<BTreeSet<_>>(),
        expected,
        "the borrowed sink must still be handed every planned tile"
    );
    for pair in seen.windows(2) {
        assert!(
            pair[0] < pair[1],
            "`&T` must forward the requested order, got {} then {} in {seen:?}",
            pair[0],
            pair[1]
        );
    }

    let shared = Arc::new(OrderProbe::new(EmissionOrder::TileId));
    let boxed: Box<dyn TileSink> = Box::new(Arc::clone(&shared));
    EngineBuilder::new(&src, plan.clone(), boxed)
        .with_concurrency(4)
        .run()
        .expect("a run into a boxed recording sink succeeds");
    let seen = shared.tile_ids();
    assert_eq!(
        seen.iter().copied().collect::<BTreeSet<_>>(),
        expected,
        "the boxed sink must still be handed every planned tile"
    );
    for pair in seen.windows(2) {
        assert!(
            pair[0] < pair[1],
            "`Box<dyn TileSink>` must forward the requested order, got {} then {} in {seen:?}",
            pair[0],
            pair[1]
        );
    }

    let control = Arc::new(OrderProbe::new(EmissionOrder::Cascade));
    let boxed_control: Box<dyn TileSink> = Box::new(Arc::clone(&control));
    EngineBuilder::new(&src, plan, boxed_control)
        .with_concurrency(4)
        .run()
        .expect("a run into a boxed recording sink succeeds");
    let control_seen = control.tile_ids();
    assert!(
        control_seen.windows(2).any(|p| p[0] > p[1]),
        "the control: a wrapped sink that asks for `Cascade` must get `Cascade`, so a \
         wrapper carrying the order is what the assertions above measure"
    );
}

fn entries(path: &Path) -> Vec<Entry> {
    let bytes = std::fs::read(path).expect("the archive is readable");
    let header = Header::try_decode(&bytes[..HEADER_BYTES]).expect("the sink wrote a v3 header");
    let root = section(&bytes, &header, header.root_offset, header.root_length);
    let mut out = Vec::new();
    for entry in deserialize_entries(&root).expect("the root directory parses") {
        if entry.is_leaf() {
            let leaf = section(
                &bytes,
                &header,
                header.leaf_directories_offset + entry.offset,
                u64::from(entry.length),
            );
            out.extend(deserialize_entries(&leaf).expect("a leaf directory parses"));
        } else {
            out.push(entry);
        }
    }
    out
}

fn tile_data(path: &Path) -> Vec<u8> {
    let bytes = std::fs::read(path).expect("the archive is readable");
    let header = Header::try_decode(&bytes[..HEADER_BYTES]).expect("the sink wrote a v3 header");
    let start = usize::try_from(header.tile_data_offset).expect("a unit-scale archive fits");
    let length = usize::try_from(header.tile_data_length).expect("a unit-scale archive fits");
    bytes[start..start + length].to_vec()
}

#[test]
#[cfg_attr(miri, ignore)]
fn an_ordered_arrival_run_stores_what_the_tile_id_layout_would_have() {
    let plan = ordered_plan();
    let src = gradient(1024, 1024);

    let ordered_dir = tempfile::tempdir().expect("tempdir");
    let sorted_dir = tempfile::tempdir().expect("tempdir");
    let ordered = run_with_layout(
        &src,
        &plan,
        ordered_dir.path(),
        ArchiveLayout::Arrival,
        true,
        4,
    );
    let sorted = run_with_layout(
        &src,
        &plan,
        sorted_dir.path(),
        ArchiveLayout::TileId,
        false,
        4,
    );

    let a = walk(&ordered);
    let b = walk(&sorted);
    assert!(
        a.header.addressed_tiles_count > 16,
        "the positive control: two empty archives agree about everything"
    );
    assert_eq!(
        a.header.tile_contents_count, b.header.tile_contents_count,
        "the window held the whole job in both runs, or this comparison is about the window"
    );

    assert_eq!(
        tile_data(&ordered),
        tile_data(&sorted),
        "the data region an ordered arrival run writes must be the one the sort produces"
    );
    assert_eq!(
        entries(&ordered),
        entries(&sorted),
        "every entry must land at the same offset with the same run length"
    );
    assert_eq!(
        walk_metadata(&ordered),
        walk_metadata(&sorted),
        "the two archives must carry the same metadata object"
    );

    let mut expected = b.header;
    expected.tile_data_offset = a.header.tile_data_offset;
    expected.metadata_offset = a.header.metadata_offset;
    expected.leaf_directories_offset = a.header.leaf_directories_offset;
    expected.clustered = a.header.clustered;
    assert_eq!(
        a.header, expected,
        "an ordered arrival archive must differ from the sorted one only in where its \
         sections sit"
    );

    let ordered_len = std::fs::metadata(&ordered)
        .expect("the archive exists")
        .len();
    let sorted_len = std::fs::metadata(&sorted)
        .expect("the archive exists")
        .len();
    assert_eq!(a.header.tile_data_offset, 16384, "the reserved ceiling");
    assert_eq!(
        ordered_len - sorted_len,
        16384 - HEADER_BYTES as u64 - a.header.root_length,
        "the arrival archive is larger by the hole between the root's end and the ceiling, \
         and by nothing else"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn an_ordered_arrival_run_earns_the_clustered_flag() {
    let plan = ordered_plan();
    let src = gradient(1024, 1024);
    let dir = tempfile::tempdir().expect("tempdir");
    let archive = run_with_layout(&src, &plan, dir.path(), ArchiveLayout::Arrival, true, 4);

    let header = walk(&archive).header;
    assert!(
        header.addressed_tiles_count > 16,
        "the positive control: an empty archive has no order to be in"
    );
    assert!(
        header.clustered,
        "an ordered arrival run puts the data region in tile id order, so the flag is true"
    );

    let bytes = std::fs::read(&archive).expect("the archive is readable");
    assert_eq!(bytes[96], 1, "byte 96 is the clustered flag");

    let unordered_dir = tempfile::tempdir().expect("tempdir");
    let unordered = run_with_layout(
        &src,
        &plan,
        unordered_dir.path(),
        ArchiveLayout::Arrival,
        false,
        1,
    );
    let unordered_header = walk(&unordered).header;
    assert_eq!(
        unordered_header.addressed_tiles_count, header.addressed_tiles_count,
        "the two runs have to cover the same tiles for the comparison to mean anything"
    );
    assert!(
        !unordered_header.clustered,
        "an unordered arrival run is not in tile id order, so the flag must be false; \
         a `true` here means the flag is not measuring anything"
    );
    let unordered_bytes = std::fs::read(&unordered).expect("the archive is readable");
    assert_eq!(unordered_bytes[96], 0, "byte 96 follows the decoded field");
}

#[test]
#[cfg_attr(miri, ignore)]
fn two_ordered_arrival_runs_produce_the_same_archive() {
    let plan = ordered_plan();
    let src = gradient(1024, 1024);

    let first_dir = tempfile::tempdir().expect("tempdir");
    let second_dir = tempfile::tempdir().expect("tempdir");
    let first = run_with_layout(
        &src,
        &plan,
        first_dir.path(),
        ArchiveLayout::Arrival,
        true,
        4,
    );
    let second = run_with_layout(
        &src,
        &plan,
        second_dir.path(),
        ArchiveLayout::Arrival,
        true,
        4,
    );

    let left = std::fs::read(&first).expect("the first archive is readable");
    let right = std::fs::read(&second).expect("the second archive is readable");
    assert!(
        left.len() > 16384,
        "the positive control: an archive of nothing would match itself"
    );
    assert_eq!(
        left.len(),
        right.len(),
        "two ordered runs must produce archives of one size"
    );
    let differing = (0..left.len()).filter(|&i| left[i] != right[i]).count();
    assert_eq!(
        differing, 0,
        "two ordered runs must produce one archive, {differing} bytes differ"
    );
}

#[test]
fn an_ordered_sink_on_an_engine_that_cannot_walk_the_plan_is_refused() {
    let plan = plan_for(512, 512, 256, Layout::Xyz);
    let src = gradient(512, 512);

    let ordered = Arc::new(OrderProbe::new(EmissionOrder::TileId));
    let refused = EngineBuilder::new(&src, plan.clone(), Arc::clone(&ordered))
        .with_engine(EngineKind::Streaming)
        .run();
    match refused {
        Err(EngineError::UnsupportedEmissionOrder { kind, order }) => {
            assert_eq!(kind, EngineKind::Streaming);
            assert_eq!(order, EmissionOrder::TileId);
        }
        other => panic!(
            "an order no engine but the monolithic one can walk must be refused by name, got {other:?}"
        ),
    }
    assert!(
        ordered.tile_ids().is_empty(),
        "a refused run must not have written a tile first"
    );

    let cascade = Arc::new(OrderProbe::new(EmissionOrder::Cascade));
    EngineBuilder::new(&src, plan, Arc::clone(&cascade))
        .with_engine(EngineKind::Streaming)
        .run()
        .expect("the streaming engine runs an ordinary sink");
    assert!(
        !cascade.tile_ids().is_empty(),
        "the control has to have emitted something to be a control"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn ordered_emission_keeps_no_more_tiles_in_flight_than_the_queue_allows() {
    let plan = ordered_plan();
    let src = gradient(1024, 1024);
    let concurrency = 4;
    let buffer_size = 4;

    let probe = Arc::new(OrderProbe::new(EmissionOrder::TileId));
    let result = EngineBuilder::new(&src, plan, Arc::clone(&probe))
        .with_concurrency(concurrency)
        .with_buffer_size(buffer_size)
        .run()
        .expect("a run into a recording sink succeeds");

    let ceiling = buffer_size + 2 * concurrency;
    assert!(
        (result.queue_pressure_peak as usize) <= ceiling,
        "an ordered run must stay inside the queue's capacity, peaked at {} against {ceiling}",
        result.queue_pressure_peak
    );
    assert!(
        probe.tile_ids().len() > 16,
        "the positive control: a run that emitted nothing holds nothing"
    );
}

fn awkward_transform() -> libviprs::GeoTransform {
    libviprs::GeoTransform::new(
        0.1,
        -0.0,
        500_123.456_789_012_3,
        1.0 / 3.0,
        -2.5e-7,
        4_999_999.999_999_9,
    )
}

fn run_with_transform(
    dir: &Path,
    transform: Option<(libviprs::GeoTransform, libviprs::PixelOrigin)>,
) -> PathBuf {
    let plan = plan_for(512, 512, 256, Layout::Xyz);
    let out = dir.join("geo.pmtiles");
    let mut builder = PmTilesSink::builder(&out).plan(plan.clone());
    if let Some((t, origin)) = transform {
        builder = builder.geo_transform(t, origin);
    }
    let sink = builder.build().expect("the sink builds");
    EngineBuilder::new(&gradient(512, 512), plan, sink)
        .run()
        .expect("the run succeeds");
    out
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1328_the_archive_carries_the_geo_transform_bit_equal() {
    let dir = tempfile::tempdir().expect("tempdir");
    let t = awkward_transform();
    let out = run_with_transform(dir.path(), Some((t, libviprs::PixelOrigin::Corner)));

    let meta = walk_metadata(&out);
    let stored = meta
        .vnd_libviprs
        .expect("the namespace is there")
        .geo_transform
        .expect("the transform was handed to the sink, so the archive carries it");
    assert_eq!(stored.pixel_origin, libviprs::PixelOrigin::Corner);
    let want = [t.a, t.b, t.c, t.d, t.e, t.f];
    for (i, (got, want)) in stored.coefficients.iter().zip(want).enumerate() {
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "coefficient {i} must be bit-equal"
        );
    }

    let reader = libviprs::pmtiles::Reader::try_open(&out).expect("the archive opens");
    let read = reader
        .geo_transform()
        .expect("the metadata parses")
        .expect("the reader returns the stored transform");
    assert_eq!(read, &stored);
    let back = read.transform();
    assert_eq!(
        [back.a, back.b, back.c, back.d, back.e, back.f].map(f64::to_bits),
        want.map(f64::to_bits)
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1328_the_json_names_the_coefficient_order_and_the_pixel_origin() {
    let dir = tempfile::tempdir().expect("tempdir");
    let out = run_with_transform(
        dir.path(),
        Some((
            libviprs::GeoTransform::new(2.0, 0.0, 10.0, 0.0, -2.0, 20.0),
            libviprs::PixelOrigin::Centre,
        )),
    );
    let json = walk_metadata_json(&out);
    let geo = &json["vnd.libviprs"]["geo_transform"];
    assert_eq!(
        geo["coefficients"],
        serde_json::json!([2.0, 0.0, 10.0, 0.0, -2.0, 20.0])
    );
    assert_eq!(geo["pixel_origin"], "centre");
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1328_an_archive_without_a_transform_reads_as_before() {
    let dir = tempfile::tempdir().expect("tempdir");
    let out = run_with_transform(dir.path(), None);
    let json = walk_metadata_json(&out);
    assert!(
        json["vnd.libviprs"].get("geo_transform").is_none(),
        "no transform given, so no key written: {json}"
    );
    let reader = libviprs::pmtiles::Reader::try_open(&out).expect("the archive opens");
    assert_eq!(reader.geo_transform().expect("parses"), None);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1328_a_non_finite_transform_is_refused_when_the_sink_is_built() {
    let dir = tempfile::tempdir().expect("tempdir");
    let plan = plan_for(256, 256, 256, Layout::Xyz);
    let bad = libviprs::GeoTransform::new(f64::NAN, 0.0, 0.0, 0.0, 1.0, 0.0);
    let err = PmTilesSink::builder(dir.path().join("bad.pmtiles"))
        .plan(plan)
        .geo_transform(bad, libviprs::PixelOrigin::Corner)
        .build()
        .expect_err("JSON cannot hold a NaN, so the sink must say no up front");
    assert!(matches!(err, SinkError::Unsupported(_)), "got {err:?}");
}
