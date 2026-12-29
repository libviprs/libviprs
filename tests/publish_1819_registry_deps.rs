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
            Some("=0.2.1"),
            "{name} is not pinned to the published 0.2.1: {d}"
        );
    }
    assert_eq!(
        deps["pvec-facade"].get("package").and_then(Value::as_str),
        Some("pvec-facade")
    );
}

#[test]
fn issue_1954_acadrust_is_the_fork_by_git_at_an_exact_rev() {
    let m = manifest();
    let d = &m["workspace"]["dependencies"]["acadrust"];
    let t = d.as_table().unwrap_or_else(|| panic!("acadrust: {d}"));
    assert_eq!(
        t.get("git").and_then(Value::as_str),
        Some("https://github.com/libviprs/acadrust"),
        "acadrust is not taken from the libviprs fork: {d}"
    );
    let rev = t
        .get("rev")
        .and_then(Value::as_str)
        .unwrap_or_else(|| panic!("acadrust has no rev: {d}"));
    assert!(
        rev.len() == 40 && rev.chars().all(|c| c.is_ascii_hexdigit()),
        "acadrust rev is not a full commit sha: {rev}"
    );
    assert!(t.get("branch").is_none(), "acadrust has a branch: {d}");
    assert!(t.get("tag").is_none(), "acadrust has a tag: {d}");
    assert!(
        t.get("version").is_none(),
        "acadrust still has a version: {d}"
    );
    assert!(
        t.get("package").is_none(),
        "the fork's package is already named acadrust, so no alias is needed: {d}"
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
