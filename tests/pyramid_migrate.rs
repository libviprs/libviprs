use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::{Path, PathBuf};

use libviprs::planner::{Layout, PyramidPlan, PyramidPlanner, TileCoord};
use libviprs::pmtiles::directory::deserialize_entries;
use libviprs::pmtiles::header::HEADER_BYTES;
use libviprs::pmtiles::writer::WriterOptions;
use libviprs::pmtiles::{Entry, Header, PmTilesError};
use libviprs::pyramid_migrate::{
    MigrateError, MigrateOptions, migrate_directory_to_pmtiles, migrate_to_pmtiles,
};
use libviprs::pyramid_reader::{
    DirectoryPyramidReader, PyramidDescription, PyramidReadError, PyramidReader,
};
use libviprs::resume::ResumeMode;
use libviprs::sink::{SinkError, TileFormat};
use libviprs::sink_pmtiles::PmTilesSink;
use libviprs::{EngineBuilder, FsSink, PixelFormat, Raster};

#[path = "common/pmtiles_oracle.rs"]
mod oracle;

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

fn generate_tree(root: &Path, plan: &PyramidPlan) {
    let src = gradient(plan.image_width, plan.image_height);
    EngineBuilder::new(&src, plan.clone(), FsSink::new(root, plan.clone()))
        .run()
        .expect("the engine writes the tree");
}

fn write_tree(
    root: &Path,
    plan: &PyramidPlan,
    format: TileFormat,
    tile: impl Fn(TileCoord) -> Option<Vec<u8>>,
) -> u64 {
    let mut written = 0;
    for coord in plan.tile_coords() {
        let Some(bytes) = tile(coord) else { continue };
        let relative = plan
            .tile_path(coord, format.extension())
            .expect("tile_coords only yields coordinates inside their level's grid");
        let path = root.join(relative);
        std::fs::create_dir_all(path.parent().expect("a tile path has a parent"))
            .expect("the tile's directory is creatable");
        std::fs::write(&path, &bytes).expect("the tile is writable");
        written += 1;
    }
    assert!(
        written > 0,
        "an empty tree makes every assertion downstream of it vacuous"
    );
    written
}

fn quad_plan(levels: u32) -> PyramidPlan {
    let edge = 256u32 << (levels - 1);
    let plan = PyramidPlanner::new(edge, edge, 256, 0, Layout::Google)
        .expect("a square power-of-two image plans")
        .plan();
    assert_eq!(
        plan.levels.len() as u32,
        levels,
        "a {edge}-pixel Google pyramid should have {levels} levels"
    );
    for level in &plan.levels {
        assert_eq!(
            (level.cols, level.rows),
            (1 << level.level, 1 << level.level),
            "level {} is not the full 2^z grid",
            level.level
        );
    }
    plan
}

fn self_describing(z: u8, x: u32, y: u32) -> Vec<u8> {
    let mut out = vec![b'T', z];
    out.extend_from_slice(
        &u16::try_from(x)
            .expect("x fits in a u16 here")
            .to_be_bytes(),
    );
    out.extend_from_slice(
        &u16::try_from(y)
            .expect("y fits in a u16 here")
            .to_be_bytes(),
    );
    let pad = 1 + (usize::from(z) * 7 + x as usize * 3 + y as usize) % 11;
    for i in 0..pad {
        out.push(
            (i as u8)
                .wrapping_mul(13)
                .wrapping_add((x as u8) ^ (y as u8)),
        );
    }
    out
}

fn described_coord(bytes: &[u8]) -> Option<(u8, u32, u32)> {
    if bytes.first() != Some(&b'T') || bytes.len() < 6 {
        return None;
    }
    Some((
        bytes[1],
        u32::from(u16::from_be_bytes([bytes[2], bytes[3]])),
        u32::from(u16::from_be_bytes([bytes[4], bytes[5]])),
    ))
}

fn oracle_tile_ids() -> BTreeMap<(u8, u32, u32), u64> {
    let vectors = oracle::tileid_vectors();
    let mut out = BTreeMap::new();
    for section in [
        "first_and_last_of_level",
        "orientation_boundaries",
        "off_grid",
        "hilbert_order_z2",
        "hilbert_order_z3",
        "convention_discriminators",
    ] {
        for row in oracle::tile_id_rows(&vectors, section) {
            assert!(
                row.roundtrip_ok,
                "{section} carries a masked row for z{} {},{}",
                row.z, row.x, row.y
            );
            if let Some(previous) = out.insert((row.z, row.x, row.y), row.tile_id) {
                assert_eq!(
                    previous, row.tile_id,
                    "two sections disagree about z{} {},{}",
                    row.z, row.x, row.y
                );
            }
        }
    }
    assert!(
        out.len() >= 85,
        "the oracle parse produced only {} pairs",
        out.len()
    );
    out
}

struct Archive {
    header: Header,
    entries: Vec<Entry>,
    bytes: Vec<u8>,
}

fn gunzip(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    flate2::read::GzDecoder::new(bytes)
        .read_to_end(&mut out)
        .expect("an archive's gzip members decompress");
    out
}

fn slice(bytes: &[u8], offset: u64, length: u64) -> &[u8] {
    let start = usize::try_from(offset).expect("an archive under test fits in memory");
    let end = start + usize::try_from(length).expect("an archive under test fits in memory");
    &bytes[start..end]
}

fn parse_archive(bytes: Vec<u8>, what: &str) -> Archive {
    let header = Header::try_decode(&bytes[..HEADER_BYTES])
        .unwrap_or_else(|e| panic!("{what} has a decodable header: {e}"));

    let mut entries = Vec::new();
    let root = gunzip(slice(&bytes, header.root_offset, header.root_length));
    for entry in deserialize_entries(&root).unwrap_or_else(|e| panic!("{what}'s root decodes: {e}"))
    {
        if entry.is_leaf() {
            let leaf = gunzip(slice(
                &bytes,
                header.leaf_directories_offset + entry.offset,
                u64::from(entry.length),
            ));
            entries.extend(
                deserialize_entries(&leaf).unwrap_or_else(|e| panic!("{what}'s leaf decodes: {e}")),
            );
        } else {
            entries.push(entry);
        }
    }

    let addressed: u64 = entries.iter().map(|e| u64::from(e.run_length)).sum();
    let contents: BTreeSet<(u64, u32)> = entries.iter().map(|e| (e.offset, e.length)).collect();
    assert_eq!(
        entries.len() as u64,
        header.tile_entries_count,
        "{what}: parsed a different number of entries than the header states"
    );
    assert_eq!(
        addressed, header.addressed_tiles_count,
        "{what}: the run lengths do not sum to the addressed tile count"
    );
    assert_eq!(
        contents.len() as u64,
        header.tile_contents_count,
        "{what}: parsed a different number of distinct blobs than the header states"
    );
    assert!(
        entries.windows(2).all(|w| w[0].tile_id < w[1].tile_id),
        "{what}: entries are not in ascending tile id order"
    );

    Archive {
        header,
        entries,
        bytes,
    }
}

impl Archive {
    fn tiles(&self) -> Vec<(u64, &[u8])> {
        let mut out = Vec::new();
        for entry in &self.entries {
            let payload = slice(
                &self.bytes,
                self.header.tile_data_offset + entry.offset,
                u64::from(entry.length),
            );
            for step in 0..u64::from(entry.run_length) {
                out.push((entry.tile_id + step, payload));
            }
        }
        out
    }
}

fn read_archive(path: &Path, what: &str) -> Archive {
    let bytes =
        std::fs::read(path).unwrap_or_else(|e| panic!("{what} is on disk at {path:?}: {e}"));
    parse_archive(bytes, what)
}

struct ForeignReader {
    tiles: BTreeMap<(u32, u32, u32), Vec<u8>>,
    format: Option<TileFormat>,
}

impl PyramidReader for ForeignReader {
    fn describe(&self) -> Result<PyramidDescription, PyramidReadError> {
        Err(PyramidReadError::NoDescription(
            "this backend carries no plan".to_string(),
        ))
    }

    fn tile(&self, coord: TileCoord) -> Result<Option<Vec<u8>>, PyramidReadError> {
        Ok(self
            .tiles
            .get(&(coord.level, coord.col, coord.row))
            .cloned())
    }

    fn tile_format(&self) -> Option<TileFormat> {
        self.format
    }
}

fn foreign(plan: &PyramidPlan, format: Option<TileFormat>) -> ForeignReader {
    let tiles = plan
        .tile_coords()
        .map(|c| {
            (
                (c.level, c.col, c.row),
                self_describing(c.level as u8, c.col, c.row),
            )
        })
        .collect();
    ForeignReader { tiles, format }
}

fn scratch() -> tempfile::TempDir {
    tempfile::tempdir().expect("a scratch directory")
}

fn refusal(error: MigrateError) -> SinkError {
    match error {
        MigrateError::Refused(e) => e,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_wrong_plan_reads_a_real_tile_from_the_wrong_coordinate() {
    let dir = scratch();
    let tree = dir.path().join("tiles");

    let plan = PyramidPlanner::new(512, 512, 256, 0, Layout::Xyz)
        .expect("a 512x512 pyramid plans")
        .plan();
    generate_tree(&tree, &plan);

    let top = plan.levels.last().expect("a plan has levels").clone();
    assert_eq!(
        (top.cols, top.rows),
        (2, 2),
        "the hazard needs a square grid wider than one tile"
    );
    let level = top.level;

    let at = |col: u32, row: u32| {
        std::fs::read(tree.join(format!("{level}/{col}/{row}.png")))
            .unwrap_or_else(|e| panic!("the tree has {level}/{col}/{row}.png: {e}"))
    };
    let upper_left = at(0, 1);
    let lower_right = at(1, 0);
    assert_ne!(
        upper_left, lower_right,
        "the two tiles this swaps are identical, so the swap would be invisible"
    );

    let mut guessed = plan.clone();
    guessed.layout = Layout::Google;
    let reader = DirectoryPyramidReader::try_open(&tree, guessed, TileFormat::Png)
        .expect("the tree opens under a plan that does not describe it");

    let coord = TileCoord {
        level,
        col: 0,
        row: 1,
    };
    let answered = reader
        .tile(coord)
        .expect("reading a tile through the wrong plan is not an error")
        .expect("and it is not a miss either");

    assert_eq!(
        answered, lower_right,
        "the wrong plan should have handed back the transposed tile"
    );
    assert_ne!(
        answered, upper_left,
        "and it should not have handed back the tile actually at {coord:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn every_migrated_tile_sits_at_the_tile_id_go_pmtiles_gives_its_coordinate() {
    let ids = oracle_tile_ids();
    let dir = scratch();
    let plan = quad_plan(4);
    let tree = dir.path().join("tiles");

    let coords: Vec<TileCoord> = plan.tile_coords().collect();
    assert_eq!(
        coords.len(),
        85,
        "a full z0..z3 pyramid is 85 tiles, and this plan is not one"
    );
    for coord in &coords {
        assert!(
            ids.contains_key(&(coord.level as u8, coord.col, coord.row)),
            "the oracle has no id for z{} {},{}, so that tile would go unchecked",
            coord.level,
            coord.col,
            coord.row
        );
    }

    write_tree(&tree, &plan, TileFormat::Png, |c| {
        Some(self_describing(c.level as u8, c.col, c.row))
    });

    let reader = DirectoryPyramidReader::try_open(&tree, plan.clone(), TileFormat::Png)
        .expect("the tree opens");
    let out = dir.path().join("quad.pmtiles");
    let report = migrate_directory_to_pmtiles(&reader, &out, MigrateOptions::default())
        .expect("a full pyramid migrates");

    assert_eq!(
        (
            report.coords_visited,
            report.tiles_written,
            report.tiles_absent,
            report.distinct_payloads
        ),
        (85, 85, 0, 85),
        "the migration did not do the work this cell then measures"
    );
    assert_eq!(report.tile_format, TileFormat::Png);
    assert_eq!(report.out_path, out);

    let archive = read_archive(&out, "the migrated quad pyramid");
    let tiles = archive.tiles();
    assert_eq!(tiles.len(), 85, "the archive does not hold 85 tiles");

    let mut checked = BTreeSet::new();
    for (tile_id, payload) in tiles {
        let (z, x, y) = described_coord(payload)
            .unwrap_or_else(|| panic!("the payload at id {tile_id} is not a record"));
        let want = *ids.get(&(z, x, y)).unwrap_or_else(|| {
            panic!("a tile claims to be z{z} {x},{y}, which is not a coordinate this plan has")
        });
        assert_eq!(
            tile_id, want,
            "the tile that says it is z{z} {x},{y} sits at id {tile_id}, and go-pmtiles \
             puts that coordinate at {want}"
        );
        assert!(
            checked.insert((z, x, y)),
            "z{z} {x},{y} appears twice in the archive"
        );
    }
    assert_eq!(
        checked.len(),
        85,
        "only {} tiles were pinned",
        checked.len()
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_distinct_golden_comes_back_at_the_ids_and_bytes_it_arrived_with() {
    let golden = parse_archive(
        oracle::golden("distinct-z0z7.pmtiles", oracle::DISTINCT_GOLDEN_SHA256),
        "the distinct golden",
    );
    assert_eq!(golden.header.addressed_tiles_count, 19858);
    assert_eq!(golden.header.tile_contents_count, 19843);

    let mut want: BTreeMap<(u8, u32, u32), (u64, Vec<u8>)> = BTreeMap::new();
    let mut blanks = 0;
    for (tile_id, payload) in golden.tiles() {
        match described_coord(payload) {
            Some(key) => {
                assert!(
                    want.insert(key, (tile_id, payload.to_vec())).is_none(),
                    "two payloads claim z{} {},{}",
                    key.0,
                    key.1,
                    key.2
                );
            }
            None => blanks += 1,
        }
    }
    assert_eq!(
        blanks, 16,
        "the golden's blank payloads were not the ones this cell expects to skip"
    );
    assert_eq!(want.len(), 19842, "the golden's records did not all parse");

    let dir = scratch();
    let plan = quad_plan(8);
    let tree = dir.path().join("tiles");
    let placed = write_tree(&tree, &plan, TileFormat::Png, |c| {
        want.get(&(c.level as u8, c.col, c.row))
            .map(|(_, bytes)| bytes.clone())
    });
    assert_eq!(
        placed as usize,
        want.len(),
        "the plan does not reach every coordinate the golden describes"
    );

    let reader = DirectoryPyramidReader::try_open(&tree, plan.clone(), TileFormat::Png)
        .expect("the unpacked tree opens");
    let out = dir.path().join("distinct.pmtiles");
    let report = migrate_directory_to_pmtiles(&reader, &out, MigrateOptions::default())
        .expect("a sparse tree migrates");

    assert_eq!(report.coords_visited, 21845);
    assert_eq!(report.tiles_written, 19842);
    assert_eq!(report.tiles_absent, 21845 - 19842);
    assert_eq!(
        report.distinct_payloads, 19842,
        "every record is its own payload, so nothing should have deduplicated"
    );

    let ours = read_archive(&out, "the re-migrated distinct archive");
    assert_eq!(ours.header.addressed_tiles_count, 19842);
    assert_eq!(ours.header.tile_contents_count, 19842);

    let mut compared = 0;
    for (tile_id, payload) in ours.tiles() {
        let key = described_coord(payload)
            .unwrap_or_else(|| panic!("we wrote a payload at id {tile_id} that is not a record"));
        let (golden_id, golden_bytes) = want
            .get(&key)
            .unwrap_or_else(|| panic!("we invented a tile at z{} {},{}", key.0, key.1, key.2));
        assert_eq!(
            tile_id, *golden_id,
            "z{} {},{} came back at id {tile_id}, and go-pmtiles had it at {golden_id}",
            key.0, key.1, key.2
        );
        assert_eq!(
            payload,
            golden_bytes.as_slice(),
            "z{} {},{} came back with different bytes",
            key.0,
            key.1,
            key.2
        );
        compared += 1;
    }
    assert_eq!(
        compared, 19842,
        "only {compared} tiles were compared against the golden"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_same_tree_migrates_differently_under_a_guessed_layout() {
    let dir = scratch();
    let plan = PyramidPlanner::new(2048, 2048, 256, 0, Layout::Xyz)
        .expect("a 2048x2048 pyramid plans")
        .plan();
    let tree = dir.path().join("tiles");
    let written = write_tree(&tree, &plan, TileFormat::Png, |c| {
        Some(self_describing(c.level as u8, c.col, c.row))
    });

    let migrate = |plan: PyramidPlan, name: &str| {
        let reader =
            DirectoryPyramidReader::try_open(&tree, plan, TileFormat::Png).expect("the tree opens");
        let out = dir.path().join(format!("{name}.pmtiles"));
        let report = migrate_directory_to_pmtiles(&reader, &out, MigrateOptions::default())
            .expect("the migration runs");
        (report, std::fs::read(&out).expect("the archive is on disk"))
    };

    let (right, right_bytes) = migrate(plan.clone(), "right");
    let mut guessed = plan.clone();
    guessed.layout = Layout::Google;
    let (wrong, wrong_bytes) = migrate(guessed, "guessed");

    assert_eq!(
        right.tiles_written, written,
        "the right plan did not find the whole tree"
    );
    assert_eq!(
        (
            wrong.coords_visited,
            wrong.tiles_written,
            wrong.tiles_absent
        ),
        (
            right.coords_visited,
            right.tiles_written,
            right.tiles_absent
        ),
        "the guessed plan found a different number of tiles, so the archives \
         would differ for a reason that is not the one under test"
    );
    assert_eq!(
        right.distinct_payloads, wrong.distinct_payloads,
        "both archives hold the same payloads; only their placement moves"
    );
    assert_ne!(
        right_bytes, wrong_bytes,
        "the two archives are identical, so the migration is not reading the \
         layout out of the plan at all"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_tree_of_duplicated_tiles_keeps_every_tile_and_stores_each_payload_once() {
    let ids = oracle_tile_ids();
    let by_id: BTreeMap<u64, (u8, u32, u32)> = ids
        .iter()
        .filter(|((z, _, _), _)| *z <= 3)
        .map(|(coord, id)| (*id, *coord))
        .collect();
    assert_eq!(by_id.len(), 85, "the oracle does not cover all of z0..z3");

    let golden = parse_archive(
        oracle::golden("dupes-z0z3.pmtiles", oracle::DUPES_GOLDEN_SHA256),
        "the dupes golden",
    );
    assert_eq!(golden.header.addressed_tiles_count, 85);
    assert_eq!(golden.header.tile_entries_count, 67);
    assert_eq!(golden.header.tile_contents_count, 63);

    let mut payloads: BTreeMap<(u8, u32, u32), Vec<u8>> = BTreeMap::new();
    for (tile_id, payload) in golden.tiles() {
        let coord = *by_id
            .get(&tile_id)
            .unwrap_or_else(|| panic!("the oracle has no coordinate for id {tile_id}"));
        assert!(
            payloads.insert(coord, payload.to_vec()).is_none(),
            "id {tile_id} resolved to a coordinate already taken"
        );
    }
    assert_eq!(payloads.len(), 85);

    let dir = scratch();
    let plan = quad_plan(4);
    let tree = dir.path().join("tiles");
    let placed = write_tree(&tree, &plan, TileFormat::Png, |c| {
        payloads.get(&(c.level as u8, c.col, c.row)).cloned()
    });
    assert_eq!(placed, 85);

    let reader = DirectoryPyramidReader::try_open(&tree, plan.clone(), TileFormat::Png)
        .expect("the tree opens");
    let out = dir.path().join("dupes.pmtiles");
    let report = migrate_directory_to_pmtiles(&reader, &out, MigrateOptions::default())
        .expect("the tree migrates");

    assert_eq!(
        report.tiles_written, 85,
        "the migration visited the archive's entries rather than the plan's coordinates"
    );
    assert_eq!(report.coords_visited, 85);
    assert_eq!(report.tiles_absent, 0);
    assert_eq!(report.distinct_payloads, 63);

    let ours = read_archive(&out, "the migrated dupes archive");
    assert_eq!(
        ours.header.addressed_tiles_count, 85,
        "the archive addresses fewer tiles than the tree held"
    );
    assert_eq!(
        ours.header.tile_contents_count, 63,
        "the content-hash dedupe did not collapse the duplicates"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_tree_of_identical_tiles_is_one_payload_addressed_by_all_of_them() {
    let dir = scratch();
    let plan = quad_plan(3);
    let tree = dir.path().join("tiles");
    let blank = b"one blank tile, repeated".to_vec();
    let written = write_tree(&tree, &plan, TileFormat::Png, |_| Some(blank.clone()));
    assert_eq!(written, 21, "a full z0..z2 pyramid is 21 tiles");

    let reader = DirectoryPyramidReader::try_open(&tree, plan.clone(), TileFormat::Png)
        .expect("the tree opens");
    let out = dir.path().join("blank.pmtiles");
    let report = migrate_directory_to_pmtiles(&reader, &out, MigrateOptions::default())
        .expect("the tree migrates");

    assert_eq!(report.tiles_written, 21);
    assert_eq!(report.distinct_payloads, 1);

    let ours = read_archive(&out, "the migrated blank archive");
    assert_eq!(
        ours.header.addressed_tiles_count, 21,
        "the tiles were collapsed away rather than collapsed together"
    );
    assert_eq!(ours.header.tile_contents_count, 1);
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_small_sort_buffer_spills_runs_and_produces_the_same_archive() {
    let dir = scratch();
    let plan = quad_plan(4);
    let tree = dir.path().join("tiles");
    write_tree(&tree, &plan, TileFormat::Png, |c| {
        Some(self_describing(c.level as u8, c.col, c.row))
    });
    let reader = DirectoryPyramidReader::try_open(&tree, plan.clone(), TileFormat::Png)
        .expect("the tree opens");

    let bounded = dir.path().join("bounded.pmtiles");
    let bounded_report = migrate_directory_to_pmtiles(
        &reader,
        &bounded,
        MigrateOptions::default().with_writer(WriterOptions::default().with_sort_buffer_records(8)),
    )
    .expect("the bounded migration runs");

    let roomy = dir.path().join("roomy.pmtiles");
    let roomy_report = migrate_directory_to_pmtiles(&reader, &roomy, MigrateOptions::default())
        .expect("the default migration runs");

    assert!(
        bounded_report.spilled_run_count > 0,
        "an 85-tile migration with an 8-record sort buffer never spilled a run, \
         so it exercised the in-memory sort while claiming the external merge"
    );
    assert_eq!(
        roomy_report.spilled_run_count, 0,
        "the default buffer holds the whole index, so a spill here means the \
         option is not being read"
    );
    assert_eq!(bounded_report.tiles_written, roomy_report.tiles_written);
    assert_eq!(
        std::fs::read(&bounded).expect("the bounded archive is on disk"),
        std::fs::read(&roomy).expect("the roomy archive is on disk"),
        "the sort buffer changed the bytes of the archive, which it is not \
         supposed to reach"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_layout_pmtiles_cannot_address_is_refused_by_name() {
    let dir = scratch();
    let plan = PyramidPlanner::new(1024, 1024, 256, 0, Layout::DeepZoom)
        .expect("a DeepZoom pyramid plans")
        .plan();
    let tree = dir.path().join("tiles");
    write_tree(&tree, &plan, TileFormat::Png, |c| {
        Some(self_describing(c.level as u8, c.col, c.row))
    });

    let reader = DirectoryPyramidReader::try_open(&tree, plan.clone(), TileFormat::Png)
        .expect("a DeepZoom tree opens; it is the destination that cannot hold it");
    let out = dir.path().join("deepzoom.pmtiles");
    let error = refusal(
        migrate_directory_to_pmtiles(&reader, &out, MigrateOptions::default())
            .expect_err("a DeepZoom tree has no PMTiles tile ids"),
    );
    match &error {
        SinkError::Unsupported(message) => assert_eq!(
            message,
            "DeepZoom layout is not addressed by (z, x, y), so it has no PMTiles \
             tile ids; use Layout::Xyz or Layout::Google",
            "the refusal does not carry the sink's own sentence"
        ),
        other => panic!("expected SinkError::Unsupported, got {other:?}"),
    }
    assert!(!out.exists(), "the refusal left an archive behind");

    let from_the_sink = PmTilesSink::builder(dir.path().join("sink.pmtiles"))
        .plan(plan.clone())
        .build()
        .expect_err("the sink refuses a DeepZoom plan too");
    assert_eq!(
        from_the_sink.to_string(),
        error.to_string(),
        "the sink and the migration refuse the same layout in different words"
    );

    let foreign = foreign(&plan, Some(TileFormat::Png));
    assert!(
        foreign.describe().is_err(),
        "this reader is supposed to have no description to gate on"
    );
    let foreign_out = dir.path().join("foreign.pmtiles");
    assert!(matches!(
        refusal(
            migrate_to_pmtiles(&foreign, &plan, &foreign_out, MigrateOptions::default())
                .expect_err("the layout is still the layout")
        ),
        SinkError::Unsupported(_)
    ));
    assert!(!foreign_out.exists());
}

#[test]
#[cfg_attr(miri, ignore)]
fn raw_tiles_are_refused_because_the_format_cannot_describe_them() {
    let dir = scratch();
    let plan = quad_plan(3);
    let tree = dir.path().join("tiles");
    write_tree(&tree, &plan, TileFormat::Raw, |c| {
        Some(self_describing(c.level as u8, c.col, c.row))
    });

    let reader = DirectoryPyramidReader::try_open(&tree, plan, TileFormat::Raw)
        .expect("a raw tree opens; it is the destination that cannot hold it");
    let out = dir.path().join("raw.pmtiles");
    let error = refusal(
        migrate_directory_to_pmtiles(&reader, &out, MigrateOptions::default())
            .expect_err("PMTiles has no tile type for raw pixels"),
    );
    match &error {
        SinkError::PmTiles(PmTilesError::UnsupportedTileFormat { format }) => {
            assert_eq!(*format, "raw");
        }
        other => panic!("expected the tile-type conversion's own refusal, got {other:?}"),
    }
    assert!(!out.exists(), "the refusal left an archive behind");
}

#[test]
#[cfg_attr(miri, ignore)]
fn resume_and_verify_are_refused_by_name() {
    let dir = scratch();
    let plan = quad_plan(3);
    let tree = dir.path().join("tiles");
    write_tree(&tree, &plan, TileFormat::Png, |c| {
        Some(self_describing(c.level as u8, c.col, c.row))
    });
    let reader =
        DirectoryPyramidReader::try_open(&tree, plan, TileFormat::Png).expect("the tree opens");

    for mode in [ResumeMode::Resume, ResumeMode::Verify] {
        let out = dir.path().join(format!("{mode:?}.pmtiles"));
        let error = refusal(
            migrate_directory_to_pmtiles(
                &reader,
                &out,
                MigrateOptions::default().with_resume_mode(mode),
            )
            .expect_err("only Overwrite runs"),
        );
        match &error {
            SinkError::UnsupportedResumeMode { mode: refused } => assert_eq!(*refused, mode),
            other => panic!("expected SinkError::UnsupportedResumeMode, got {other:?}"),
        }
        assert!(!out.exists(), "the {mode:?} refusal left an archive behind");
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_reader_that_will_not_say_what_its_tiles_are_is_refused_rather_than_guessed() {
    let dir = scratch();
    let plan = quad_plan(3);
    let silent = foreign(&plan, None);

    let out = dir.path().join("silent.pmtiles");
    let error = refusal(
        migrate_to_pmtiles(&silent, &plan, &out, MigrateOptions::default())
            .expect_err("nobody said what these bytes are"),
    );
    match &error {
        SinkError::MissingField(field) => assert_eq!(*field, "MigrateOptions::tile_format"),
        other => panic!("expected SinkError::MissingField, got {other:?}"),
    }
    assert!(!out.exists(), "the refusal left an archive behind");

    let told = dir.path().join("told.pmtiles");
    let report = migrate_to_pmtiles(
        &silent,
        &plan,
        &told,
        MigrateOptions::default().with_tile_format(TileFormat::Png),
    )
    .expect("the same reader migrates once the caller says what the bytes are");
    assert_eq!(report.tiles_written, 21);
    assert_eq!(report.tile_format, TileFormat::Png);

    let speaking = foreign(&plan, Some(TileFormat::Png));
    let spoken = dir.path().join("spoken.pmtiles");
    let report = migrate_to_pmtiles(&speaking, &plan, &spoken, MigrateOptions::default())
        .expect("a reader that commits to a format needs no override");
    assert_eq!(report.tile_format, TileFormat::Png);
    assert_eq!(
        std::fs::read(&told).expect("the told archive is on disk"),
        std::fs::read(&spoken).expect("the spoken archive is on disk"),
        "the two routes to the same tile format produced different archives"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_directory_entry_point_migrates_through_the_plan_its_reader_holds() {
    let dir = scratch();
    let plan = quad_plan(3);
    let tree = dir.path().join("tiles");
    write_tree(&tree, &plan, TileFormat::Png, |c| {
        Some(self_describing(c.level as u8, c.col, c.row))
    });
    let reader = DirectoryPyramidReader::try_open(&tree, plan.clone(), TileFormat::Png)
        .expect("the tree opens");

    let wrapped = dir.path().join("wrapped.pmtiles");
    let explicit = dir.path().join("explicit.pmtiles");
    let a = migrate_directory_to_pmtiles(&reader, &wrapped, MigrateOptions::default())
        .expect("the wrapper runs");
    let b = migrate_to_pmtiles(&reader, &plan, &explicit, MigrateOptions::default())
        .expect("the explicit call runs");

    assert_eq!(a.tiles_written, b.tiles_written);
    assert_eq!(a.tiles_written, 21);
    assert_eq!(
        std::fs::read(&wrapped).expect("the wrapped archive is on disk"),
        std::fs::read(&explicit).expect("the explicit archive is on disk"),
        "the wrapper is not migrating through the reader's own plan"
    );

    assert_eq!(a.out_path, PathBuf::from(&wrapped));
    assert_eq!(b.out_path, PathBuf::from(&explicit));
}
