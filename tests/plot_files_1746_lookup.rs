//! One lookup for the files a drawing names (#1746, EPIC D).
//!
//! `cad::support_files::SupportDir` finds the tail of a stored path under a directory the caller
//! named, confined to it. Each test builds its own directory under the temp dir.

use std::fs;
use std::path::{Path, PathBuf};

use libviprs::cad::support_files::{Found, Lookup, SupportDir};

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("libviprs-1746-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn put(root: &Path, rel: &str, bytes: &[u8]) {
    let p = root.join(rel);
    fs::create_dir_all(p.parent().unwrap()).unwrap();
    fs::write(p, bytes).unwrap();
}

fn found(l: Lookup) -> Found {
    match l {
        Lookup::Found(f) => f,
        other => panic!("expected a file, got {other:?}"),
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn suffix_walk_finds_dotdot_path_by_its_tail() {
    let root = scratch("dotdot");
    put(&root, "4-Drawings Template/Outlook-bghlrb35.png", b"png");
    let mut d = SupportDir::open(&root).unwrap();
    let stored = "..\\4-Drawings Template\\Outlook-bghlrb35.png";
    let f = found(d.lookup(stored, None).unwrap());
    assert!(
        f.path()
            .ends_with("4-Drawings Template/Outlook-bghlrb35.png"),
        "{:?}",
        f.path()
    );
    // The bare name is the last candidate.
    let root2 = scratch("dotdot-bare");
    put(&root2, "Outlook-bghlrb35.png", b"png");
    let mut d2 = SupportDir::open(&root2).unwrap();
    let f2 = found(d2.lookup(stored, None).unwrap());
    assert!(f2.path().ends_with("Outlook-bghlrb35.png"));
    // The longest suffix wins when both are there.
    put(&root, "Outlook-bghlrb35.png", b"other");
    let mut d3 = SupportDir::open(&root).unwrap();
    let f3 = found(d3.lookup(stored, None).unwrap());
    assert!(
        f3.path()
            .ends_with("4-Drawings Template/Outlook-bghlrb35.png")
    );
    assert_eq!(d3.read(&f3, 100).unwrap(), b"png");
}

#[test]
#[cfg_attr(miri, ignore)]
fn absolute_windows_path_found_by_suffix() {
    let root = scratch("abs");
    put(&root, "xrefs/core.dwg", b"x");
    let mut d = SupportDir::open(&root).unwrap();
    let f = found(d.lookup("C:\\Projects\\X\\xrefs\\core.dwg", None).unwrap());
    assert!(f.path().ends_with("xrefs/core.dwg"));
    // Forward slashes and a lower case drive are the same path.
    let g = found(d.lookup("d:/Projects/X/xrefs/core.dwg", None).unwrap());
    assert_eq!(f.path(), g.path());
}

#[test]
#[cfg_attr(miri, ignore)]
fn unc_path_found_by_suffix() {
    let root = scratch("unc");
    put(&root, "xrefs/core.dwg", b"x");
    let mut d = SupportDir::open(&root).unwrap();
    // The host and the share are dropped, so "xrefs" is not mistaken for the share.
    let f = found(
        d.lookup("\\\\server\\share\\xrefs\\core.dwg", None)
            .unwrap(),
    );
    assert!(f.path().ends_with("xrefs/core.dwg"));
    // A share with the file directly in it is the bare name, which is not under the root here.
    assert!(matches!(
        d.lookup("//server/share/core.dwg", None).unwrap(),
        Lookup::NotFound
    ));
}

#[test]
#[cfg_attr(miri, ignore)]
fn case_differs_still_found() {
    let root = scratch("case");
    put(&root, "Logos/LOGO.PNG", b"png");
    let mut d = SupportDir::open(&root).unwrap();
    let f = found(d.lookup("logos\\logo.png", None).unwrap());
    assert!(f.path().ends_with("Logos/LOGO.PNG"));
    assert_eq!(f.ambiguous, None);
}

#[test]
#[cfg_attr(miri, ignore)]
fn two_case_variants_pick_smallest_and_note() {
    let root = scratch("ambiguous");
    put(&root, "a.png", b"lower");
    put(&root, "A.png", b"upper");
    // A case-insensitive file system holds one of them, and there is nothing to be ambiguous about.
    if fs::read_dir(&root).unwrap().count() < 2 {
        return;
    }
    let mut d = SupportDir::open(&root).unwrap();
    let f = found(d.lookup("A.PNG", None).unwrap());
    assert!(
        f.path().ends_with("A.png"),
        "the byte-wise smallest: {:?}",
        f.path()
    );
    assert_eq!(f.ambiguous.as_deref(), Some("support-file-ambiguous A.png"));
    // The exact name wins without a note.
    let g = found(d.lookup("a.png", None).unwrap());
    assert!(g.path().ends_with("a.png"));
    assert_eq!(g.ambiguous, None);
}

#[cfg(unix)]
#[test]
#[cfg_attr(miri, ignore)]
fn symlink_out_of_root_is_unsafe() {
    let base = scratch("link-out");
    let (root, outside) = (base.join("root"), base.join("outside"));
    fs::create_dir_all(&root).unwrap();
    put(&outside, "real.png", b"png");
    std::os::unix::fs::symlink(outside.join("real.png"), root.join("logo.png")).unwrap();
    let mut d = SupportDir::open(&root).unwrap();
    let err = d.lookup("logo.png", None).unwrap_err();
    assert_eq!(err.code(), "plot-file-unsafe");
    // A directory that is a link out of the root is the same.
    std::os::unix::fs::symlink(&outside, root.join("dir")).unwrap();
    let mut d = SupportDir::open(&root).unwrap();
    let err = d.lookup("dir/real.png", None).unwrap_err();
    assert_eq!(err.code(), "plot-file-unsafe");
}

#[cfg(unix)]
#[test]
#[cfg_attr(miri, ignore)]
fn symlink_inside_root_is_followed() {
    let root = scratch("link-in");
    put(&root, "real/logo.png", b"png");
    std::os::unix::fs::symlink(root.join("real/logo.png"), root.join("logo.png")).unwrap();
    let mut d = SupportDir::open(&root).unwrap();
    let f = found(d.lookup("logo.png", None).unwrap());
    assert!(f.path().ends_with("real/logo.png"), "{:?}", f.path());
    assert_eq!(d.read(&f, 10).unwrap(), b"png");
}

#[cfg(unix)]
#[test]
#[cfg_attr(miri, ignore)]
fn fifo_or_directory_is_unsafe() {
    let root = scratch("kinds");
    fs::create_dir(root.join("dir.png")).unwrap();
    let ok = std::process::Command::new("mkfifo")
        .arg(root.join("fifo.png"))
        .status()
        .expect("mkfifo")
        .success();
    assert!(ok);
    let mut d = SupportDir::open(&root).unwrap();
    for name in ["dir.png", "fifo.png"] {
        let err = d.lookup(name, None).unwrap_err();
        assert_eq!(err.code(), "plot-file-unsafe", "{name}");
    }
}

#[cfg(unix)]
#[test]
#[cfg_attr(miri, ignore)]
fn swapped_after_check_is_unsafe() {
    let root = scratch("swap");
    put(&root, "logo.png", b"first");
    let mut d = SupportDir::open(&root).unwrap();
    let f = found(d.lookup("logo.png", None).unwrap());
    assert_eq!(d.read(&f, 100).unwrap(), b"first");
    // Another file takes the name between the check and the read.
    put(&root, "other.png", b"second");
    fs::rename(root.join("other.png"), root.join("logo.png")).unwrap();
    let err = d.read(&f, 100).unwrap_err();
    assert_eq!(err.code(), "plot-file-unsafe");
    // A file that is over the cap is the loader's refusal, not the lookup's.
    let g = found(d.lookup("logo.png", None).unwrap());
    assert_eq!(d.read(&g, 3).unwrap_err().code(), "plot-file-too-large");
}

#[test]
#[cfg_attr(miri, ignore)]
fn nul_or_too_long_path_is_refused_with_note() {
    let root = scratch("refused");
    put(&root, "a.png", b"x");
    let mut d = SupportDir::open(&root).unwrap();
    let long = format!("{}a.png", "d/".repeat(600));
    let deep = format!("{}a.png", "d/".repeat(65));
    for stored in [
        "a\0.png".to_owned(),
        long,
        deep,
        "x/../a.png".to_owned(),
        String::new(),
        "..\\..\\".to_owned(),
        "C:\\".to_owned(),
    ] {
        match d.lookup(&stored, None).unwrap() {
            Lookup::Refused(note) => assert_eq!(note, format!("support-path-refused {stored}")),
            other => panic!("{stored:?}: {other:?}"),
        }
    }
    // Leading climbs and a dot in the middle are fine.
    assert!(matches!(
        d.lookup("..\\.\\a.png", None).unwrap(),
        Lookup::Found(_)
    ));
}

#[test]
#[cfg_attr(miri, ignore)]
fn huge_directory_is_refused() {
    let root = scratch("huge");
    for i in 0..=65_536u32 {
        fs::File::create(root.join(format!("f{i}"))).unwrap();
    }
    let mut d = SupportDir::open(&root).unwrap();
    let err = d.lookup("a.png", None).unwrap_err();
    assert_eq!(err.code(), "plot-file-dir-too-large");
    // One entry fewer is listable.
    fs::remove_file(root.join("f0")).unwrap();
    let mut d = SupportDir::open(&root).unwrap();
    assert!(matches!(d.lookup("a.png", None).unwrap(), Lookup::NotFound));
}

#[test]
#[cfg_attr(miri, ignore)]
fn xref_relative_image_found_under_xref_folder_first() {
    let root = scratch("near");
    put(&root, "logo.png", b"host");
    put(&root, "xrefs/site/logo.png", b"xref");
    let mut d = SupportDir::open(&root).unwrap();
    let near = Path::new("xrefs/site");
    let f = found(d.lookup("..\\img\\logo.png", Some(near)).unwrap());
    assert_eq!(d.read(&f, 10).unwrap(), b"xref");
    // Without the xref's folder, or when it has no such file, the root answers.
    let g = found(d.lookup("logo.png", None).unwrap());
    assert_eq!(d.read(&g, 10).unwrap(), b"host");
    let h = found(d.lookup("logo.png", Some(Path::new("xrefs/none"))).unwrap());
    assert_eq!(d.read(&h, 10).unwrap(), b"host");
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_missing_root_is_unreadable() {
    let err = SupportDir::open(Path::new("/no/such/directory/1746")).unwrap_err();
    assert_eq!(err.code(), "plot-file-unreadable");
    let root = scratch("file-root");
    put(&root, "f", b"x");
    assert_eq!(
        SupportDir::open(&root.join("f")).unwrap_err().code(),
        "plot-file-unreadable"
    );
}
