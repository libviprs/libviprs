//! Attachment fixtures (#1745, part of EPIC D, #1740).
//!
//! EPIC D's red tests need tiny inputs for every family a drawing can attach, link or embed. The
//! DXFs under `tests/fixtures/attachments/<family>/` are written by `generate.py` (ezdxf at a
//! pinned version, run in a container) and listed in a README per family. These tests guard the
//! set: the committed bytes are the generator's bytes, every file is listed and small, and every
//! DXF opens through the acadrust provider.
//!
//! `generator_is_reproducible` always checks the committed bytes against `MANIFEST.sha256`, which
//! the generator writes. When `python3` can import ezdxf it also runs the generator into a scratch
//! directory and compares byte for byte; the container run in `check-reproducible.sh` does that
//! twice on every host the gate uses, so a drift in ezdxf or in the script shows up there.

#![cfg(feature = "dwg-acadrust")]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use libviprs::cad::CadSource;
use libviprs::pvec::dwg_acadrust::AcadrustProvider;
use libviprs::pvec::{DwgProvider, EntityScope, LayoutKind};
use sha2::{Digest, Sha256};

/// Family directory and the least number of DXF files it must hold. `tables`, `proxy` and `ole`
/// hold none: ezdxf can't author them, so their README says which in-test drawing covers them.
const FAMILIES: [(&str, usize); 14] = [
    ("xrefs", 7),
    ("xclip", 3),
    ("images", 5),
    ("underlays", 3),
    ("wipeouts", 1),
    ("masks", 2),
    ("draw-order", 1),
    ("tables", 0),
    ("proxy", 0),
    ("ole", 0),
    ("hyperlinks", 1),
    ("fonts", 3),
    ("linetypes", 1),
    ("layers", 3),
];

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/attachments")
}

/// Every file under `dir` (relative, `/` separated), sorted.
fn walk(dir: &Path, base: &Path, out: &mut Vec<String>) {
    let mut entries: Vec<_> = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .map(|e| e.unwrap().path())
        .collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            walk(&p, base, out);
        } else {
            let rel = p.strip_prefix(base).unwrap();
            out.push(rel.to_string_lossy().replace('\\', "/"));
        }
    }
}

fn all_files(dir: &Path) -> Vec<String> {
    let mut v = Vec::new();
    walk(dir, dir, &mut v);
    v
}

fn sha(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// The files the generator writes: everything except the README files, the script, the shell
/// scripts and the manifest itself.
fn generated(dir: &Path) -> Vec<String> {
    all_files(dir)
        .into_iter()
        .filter(|f| {
            !(f.ends_with("README.md")
                || f == "MANIFEST.sha256"
                || f == "generate.py"
                || f.ends_with(".sh")
                || f.ends_with(".py"))
        })
        .collect()
}

fn read_manifest(dir: &Path) -> BTreeMap<String, String> {
    let text = fs::read_to_string(dir.join("MANIFEST.sha256"))
        .unwrap_or_else(|e| panic!("MANIFEST.sha256 is missing: {e}"));
    text.lines()
        .map(|l| {
            let (h, f) = l.split_once("  ").expect("hash, two spaces, path");
            (f.to_string(), h.to_string())
        })
        .collect()
}

#[test]
#[cfg_attr(miri, ignore)] // reads the fixtures from disk
fn generator_is_reproducible() {
    let dir = root();
    let manifest = read_manifest(&dir);
    let files = generated(&dir);
    assert!(
        !files.is_empty(),
        "no generated fixtures under {}",
        dir.display()
    );
    let listed: Vec<&String> = manifest.keys().collect();
    let found: Vec<&String> = files.iter().collect();
    assert_eq!(
        listed, found,
        "MANIFEST.sha256 lists exactly the generated files"
    );
    for f in &files {
        let bytes = fs::read(dir.join(f)).unwrap();
        assert_eq!(sha(&bytes), manifest[f], "{f} differs from the manifest");
    }

    // The rerun, where the tool is installed: the generator into a scratch directory must write
    // the same bytes as the committed set.
    let has_ezdxf = std::process::Command::new("python3")
        .args(["-I", "-c", "import ezdxf"])
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    if has_ezdxf {
        let scratch = std::env::temp_dir().join(format!("attach-1745-{}", std::process::id()));
        let _ = fs::remove_dir_all(&scratch);
        let status = std::process::Command::new("python3")
            .arg("-I")
            .arg(dir.join("generate.py"))
            .arg(&scratch)
            .status()
            .expect("run generate.py");
        assert!(status.success(), "generate.py failed");
        assert_eq!(
            generated(&scratch),
            files,
            "the rerun writes the same file set"
        );
        for f in &files {
            assert_eq!(
                fs::read(scratch.join(f)).unwrap(),
                fs::read(dir.join(f)).unwrap(),
                "{f}: the rerun wrote different bytes"
            );
        }
        let _ = fs::remove_dir_all(&scratch);
    }
}

#[test]
#[cfg_attr(miri, ignore)] // reads the fixtures from disk
fn every_fixture_is_listed_in_its_readme() {
    let dir = root();
    for (family, _) in FAMILIES {
        let fam = dir.join(family);
        let readme = fs::read_to_string(fam.join("README.md"))
            .unwrap_or_else(|e| panic!("{family}/README.md: {e}"));
        for f in all_files(&fam) {
            if f == "README.md" {
                continue;
            }
            let name = f.rsplit('/').next().unwrap();
            assert!(
                readme.contains(name),
                "{family}/{f} is not listed in {family}/README.md"
            );
        }
        for (name, floor) in [(family, FAMILIES.iter().find(|x| x.0 == family).unwrap().1)] {
            let dxfs = all_files(&fam)
                .iter()
                .filter(|f| f.ends_with(".dxf"))
                .count();
            assert!(
                dxfs >= floor,
                "{name} holds {dxfs} DXF files, wants at least {floor}"
            );
        }
        for line in ["Reference", "Licence"] {
            assert!(
                readme.contains(line),
                "{family}/README.md has no \"{line}\" line"
            );
        }
    }
    // No stray family directory, no stray file at the root.
    let mut dirs: Vec<String> = fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap())
        .filter(|e| e.path().is_dir())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    dirs.sort();
    let mut want: Vec<String> = FAMILIES.iter().map(|f| f.0.to_string()).collect();
    want.sort();
    assert_eq!(dirs, want, "the family directories");
}

#[test]
#[cfg_attr(miri, ignore)] // reads the fixtures from disk
fn fixture_set_is_small() {
    let dir = root();
    let mut total = 0u64;
    for f in all_files(&dir) {
        let len = fs::metadata(dir.join(&f)).unwrap().len();
        assert!(len <= 64 * 1024, "{f} is {len} bytes, the cap is 65536");
        if f.ends_with(".png") {
            assert!(
                len <= 4 * 1024,
                "{f} is {len} bytes, a PNG stays under 4096"
            );
        }
        total += len;
    }
    assert!(total > 0, "the set is empty");
    assert!(
        total <= 1024 * 1024,
        "the set is {total} bytes, the cap is 1048576"
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reads the fixtures from disk
fn every_dxf_opens_through_the_acadrust_provider() {
    let dir = root();
    let mut opened = 0;
    for f in all_files(&dir).iter().filter(|f| f.ends_with(".dxf")) {
        let path = dir.join(f);
        assert!(
            AcadrustProvider::probe(CadSource::Path(&path)).unwrap(),
            "{f}: not sniffed as a drawing"
        );
        let p =
            AcadrustProvider::open(CadSource::Path(&path)).unwrap_or_else(|e| panic!("{f}: {e}"));
        let layouts = p.layouts().unwrap();
        let model = layouts
            .iter()
            .find(|l| l.kind == LayoutKind::Model)
            .unwrap_or_else(|| panic!("{f}: no model space"));
        let n = p
            .entities(&EntityScope::Layout(model.id))
            .unwrap()
            .collect_all()
            .unwrap_or_else(|e| panic!("{f}: {e}"))
            .len();
        // A child xref may hold only a few entities, but every file draws something.
        assert!(n > 0, "{f}: model space is empty");
        opened += 1;
    }
    assert!(opened >= 25, "only {opened} DXF files opened");
}
