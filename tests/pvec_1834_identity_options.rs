#![cfg(all(feature = "pvec-convert", feature = "dwg-acadrust"))]

use acadrust::entities::Line;
use acadrust::types::Handle;
use acadrust::{CadDocument, DwgWriter, EntityType};
use libviprs::cad::CadSource;
use libviprs::pvec::SourceUnit;
use libviprs::pvec::publish::open_published;
use libviprs::pvec_convert::{IdentityOptions, PvecConversion};

fn drawing(lines: &[(u64, f64)]) -> Vec<u8> {
    let mut doc = CadDocument::new();
    for (handle, x) in lines {
        let mut l = Line::from_coords(*x, 0.0, 0.0, *x + 10.0, 0.0, 0.0);
        l.common.handle = Handle::new(*handle);
        doc.add_entity(EntityType::Line(l)).unwrap();
    }
    DwgWriter::write_to_vec(&doc).unwrap()
}

fn scratch(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("libviprs-1834-opt-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1834_the_id_map_goes_to_the_path_asked_for() {
    let dir = scratch("map");
    let map_path = dir.join("ids.map");
    let done = PvecConversion::new(
        CadSource::Bytes(&drawing(&[(0x100, 0.0)])),
        &dir.join("o.pvec"),
    )
    .unit(SourceUnit::Millimeters)
    .identity_options(IdentityOptions {
        previous: None,
        id_map_out: Some(&map_path),
        embed: false,
    })
    .unwrap()
    .convert()
    .unwrap();
    let written = std::fs::read(&map_path).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(Some(written), done.id_map);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1834_embed_keeps_the_map_in_the_artifact() {
    let dir = scratch("embed");
    let convert = |embed: bool, name: &str| {
        let dest = dir.join(name);
        PvecConversion::new(CadSource::Bytes(&drawing(&[(0x100, 0.0)])), &dest)
            .unit(SourceUnit::Millimeters)
            .identity_options(IdentityOptions {
                previous: None,
                id_map_out: None,
                embed,
            })
            .unwrap()
            .convert()
            .unwrap();
        open_published(&dest)
            .unwrap()
            .identity()
            .unwrap()
            .unwrap()
            .flags
    };
    let kept = convert(true, "a.pvec");
    let left = convert(false, "b.pvec");
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(kept & 8, 8);
    assert_eq!(left & 8, 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1834_a_previous_revision_given_as_paths_carries_the_ids() {
    let dir = scratch("prev");
    let first = dir.join("a.pvec");
    let map_path = dir.join("a.map");
    let done = PvecConversion::new(
        CadSource::Bytes(&drawing(&[(0x100, 0.0), (0x101, 20.0)])),
        &first,
    )
    .unit(SourceUnit::Millimeters)
    .identity(None)
    .convert()
    .unwrap();
    std::fs::write(&map_path, done.id_map.as_ref().unwrap()).unwrap();
    let by_paths = PvecConversion::new(
        CadSource::Bytes(&drawing(&[(0x100, 0.0), (0x101, 20.0), (0x102, 40.0)])),
        &dir.join("b.pvec"),
    )
    .unit(SourceUnit::Millimeters)
    .identity_options(IdentityOptions {
        previous: Some((&first, &map_path)),
        id_map_out: None,
        embed: false,
    })
    .unwrap()
    .convert()
    .unwrap();
    let by_bytes = PvecConversion::new(
        CadSource::Bytes(&drawing(&[(0x100, 0.0), (0x101, 20.0), (0x102, 40.0)])),
        &dir.join("c.pvec"),
    )
    .unit(SourceUnit::Millimeters)
    .identity(Some((
        std::fs::read(&first).unwrap(),
        done.id_map.clone().unwrap(),
    )))
    .convert()
    .unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(by_paths.id_map, by_bytes.id_map);
}
