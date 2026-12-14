//! Issue #1819: libviprs goes to crates.io with every PVec crate it builds against taken from the
//! registry, so a crates.io consumer and a git consumer build the same code (#981 was the bug where
//! they didn't). The nine crates are published at 0.1.0 (libviprs/pvec#326) and pinned with `=`,
//! because they release together. `pvec-scene` is the one PVec crate that is not published: it is a
//! dev-dependency only, by git and with no `version`, which is what makes `cargo publish` strip it.

use toml::Value;

fn manifest() -> Value {
    toml::from_str(include_str!("../Cargo.toml")).expect("Cargo.toml parses")
}

const REGISTRY_PVEC: &[&str] = &[
    "pvec-numeric",
    "pvec-geometry",
    "pvec-entity",
    "pvec-capabilities",
    "pvec-facade",
    "pvec-container",
    "pvec-components",
];

#[test]
fn issue_1819_every_pvec_crate_libviprs_builds_against_comes_from_crates_io() {
    let m = manifest();
    let deps = m["workspace"]["dependencies"].as_table().unwrap();
    for name in REGISTRY_PVEC {
        let d = deps
            .get(*name)
            .unwrap_or_else(|| panic!("{name} is not in [workspace.dependencies]"));
        let t = d.as_table().unwrap_or_else(|| panic!("{name}: {d}"));
        assert!(t.get("git").is_none(), "{name} still has a git source: {d}");
        assert!(t.get("rev").is_none(), "{name} still has a rev: {d}");
        assert_eq!(
            t.get("version").and_then(Value::as_str),
            Some("=0.1.0"),
            "{name} is not pinned to the published 0.1.0: {d}"
        );
    }
    // The facade's package is `pvec-facade` on crates.io (`pvec` there is somebody else's crate).
    assert_eq!(
        deps["pvec-facade"].get("package").and_then(Value::as_str),
        Some("pvec-facade")
    );
}

#[test]
fn issue_1819_pvec_scene_is_a_git_only_dev_dependency_that_publish_strips() {
    let m = manifest();
    let scene = &m["dev-dependencies"]["pvec-scene"];
    let t = scene.as_table().expect("pvec-scene is a table");
    assert!(t.get("git").is_some(), "{scene}");
    assert!(
        t.get("version").is_none(),
        "pvec-scene carries a version, so cargo publish would keep it and ask crates.io for it: {scene}"
    );
    for section in ["dependencies", "build-dependencies"] {
        if let Some(table) = m.get(section).and_then(Value::as_table) {
            assert!(
                !table.contains_key("pvec-scene"),
                "pvec-scene in [{section}]"
            );
        }
    }
}
