use toml::Value;

fn root() -> Value {
    toml::from_str(include_str!("../Cargo.toml")).expect("Cargo.toml parses")
}

fn companion() -> Value {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("crates/libviprs-dwg-acadsharp/Cargo.toml");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("{} is not there: {e}", path.display()));
    toml::from_str(&text).expect("the companion's Cargo.toml parses")
}

#[test]
fn issue_1826_libviprs_names_acadsharp_rs_in_no_dependency_and_no_feature() {
    let m = root();
    for section in ["dependencies", "build-dependencies"] {
        if let Some(t) = m.get(section).and_then(Value::as_table) {
            assert!(
                !t.contains_key("acadsharp-rs"),
                "libviprs [{section}] names acadsharp-rs"
            );
        }
    }
    let features = m["features"].as_table().unwrap();
    for (name, list) in features {
        assert!(
            !name.contains("acadsharp"),
            "libviprs still has the feature {name}"
        );
        for item in list.as_array().unwrap() {
            let s = item.as_str().unwrap();
            assert!(!s.contains("acadsharp"), "feature {name} enables {s}");
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)] // reads a file, which Miri's isolation refuses
fn issue_1826_the_companion_carries_the_provider_and_is_never_published() {
    let c = companion();
    assert_eq!(
        c["package"]["name"].as_str(),
        Some("libviprs-dwg-acadsharp")
    );
    assert_eq!(
        c["package"]["publish"].as_bool(),
        Some(false),
        "the companion must never go to crates.io"
    );
    let deps = c["dependencies"].as_table().unwrap();
    assert!(deps.contains_key("acadsharp-rs"), "{deps:?}");
    assert!(deps.contains_key("libviprs"), "{deps:?}");
    let m = root();
    let members: Vec<&str> = m["workspace"]["members"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(
        members.contains(&"crates/libviprs-dwg-acadsharp"),
        "the companion is not a workspace member: {members:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reads a file, which Miri's isolation refuses
fn issue_1826_the_changelog_says_it_breaks() {
    let log = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("CHANGELOG.md"),
    )
    .unwrap();
    let unreleased = log.split("\n## [").nth(1).expect("an Unreleased section");
    assert!(
        unreleased.starts_with("Unreleased]"),
        "{}",
        &unreleased[..40]
    );
    let breaking = unreleased
        .split("\n### ")
        .find(|s| s.starts_with("Breaking"))
        .expect("the Unreleased section has a Breaking heading");
    assert!(
        breaking.contains("dwg-acadsharp") && breaking.contains("libviprs-dwg-acadsharp"),
        "the Breaking entry names neither the feature that went nor where it went: {breaking}"
    );
}
