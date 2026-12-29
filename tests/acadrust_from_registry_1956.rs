fn dependency_tables<'a>(v: &'a toml::Value, out: &mut Vec<&'a toml::Table>) {
    let Some(t) = v.as_table() else { return };
    for (k, v) in t {
        if k.ends_with("dependencies") {
            if let Some(d) = v.as_table() {
                out.push(d);
            }
        } else {
            dependency_tables(v, out);
        }
    }
}

fn manifest_complaints(text: &str) -> Vec<String> {
    let doc: toml::Value = text.parse().expect("a Cargo.toml parses");
    let mut tables = Vec::new();
    dependency_tables(&doc, &mut tables);
    let mut out = Vec::new();
    for deps in tables {
        for (name, spec) in deps {
            let renamed = spec.get("package").and_then(toml::Value::as_str);
            if name != "acadrust"
                && renamed != Some("acadrust")
                && renamed != Some("libviprs-acadrust")
            {
                continue;
            }
            if spec.get("workspace").and_then(toml::Value::as_bool) == Some(true) {
                continue;
            }
            if spec.get("path").is_some() {
                continue;
            }
            if spec.get("git").is_some() {
                out.push("acadrust comes by git".into());
            }
            if spec.get("registry").is_some() {
                out.push("acadrust names a registry".into());
            }
            if spec.get("package").is_some() {
                out.push("acadrust carries a package alias".into());
            }
            let version = spec
                .as_str()
                .or_else(|| spec.get("version").and_then(toml::Value::as_str));
            if !version.is_some_and(|v| v.starts_with('=') && v[1..].split('.').count() == 3) {
                out.push("acadrust is not pinned to an exact version".into());
            }
        }
    }
    out
}

fn lock_complaints(text: &str) -> Vec<String> {
    let doc: toml::Value = text.parse().expect("a Cargo.lock parses");
    let mut out = Vec::new();
    for pkg in doc
        .get("package")
        .and_then(toml::Value::as_array)
        .into_iter()
        .flatten()
    {
        let name = pkg.get("name").and_then(toml::Value::as_str);
        if name != Some("acadrust") && name != Some("libviprs-acadrust") {
            continue;
        }
        match pkg.get("source").and_then(toml::Value::as_str) {
            Some("registry+https://github.com/rust-lang/crates.io-index")
                if name == Some("acadrust") => {}
            other => out.push(format!("a lockfile resolves {name:?} from {other:?}")),
        }
    }
    out
}

#[test]
fn acadrust_is_only_ever_the_crates_io_release_at_an_exact_version() {
    let manifests = [
        ("Cargo.toml", include_str!("../Cargo.toml")),
        ("fuzz/Cargo.toml", include_str!("../fuzz/Cargo.toml")),
        (
            "docs/spikes/view-context/acadrust-probe/Cargo.toml",
            include_str!("../docs/spikes/view-context/acadrust-probe/Cargo.toml"),
        ),
        (
            "docs/spikes/pdf-normalization/pair/Cargo.toml",
            include_str!("../docs/spikes/pdf-normalization/pair/Cargo.toml"),
        ),
    ];
    for (name, text) in manifests {
        let complaints = manifest_complaints(text);
        assert!(complaints.is_empty(), "{name}: {complaints:?}");
    }
    assert!(
        include_str!("../Cargo.toml").contains("\nacadrust = { version = \"=0.7.0\" }\n"),
        "the root manifest must take acadrust from crates.io at =0.7.0"
    );
}

#[test]
fn the_scan_catches_a_git_branch_range_or_aliased_acadrust() {
    assert!(!manifest_complaints("[dependencies]\nacadrust = \"0.7\"\n").is_empty());
    assert!(!manifest_complaints("[dependencies]\nacadrust = \"^0.7.0\"\n").is_empty());
    assert!(
        !manifest_complaints(
            "[workspace.dependencies]\nacadrust = { version = \"0.7\", optional = true }\n"
        )
        .is_empty()
    );
    assert!(!manifest_complaints("[dependencies]\nacadrust = { git = \"https://github.com/libviprs/acadrust\", rev = \"4b2fea6a5819fe18eb6d498e2aa0fa0b7d2d3927\" }\n").is_empty());
    assert!(!manifest_complaints("[dependencies]\nacadrust = { git = \"https://github.com/hakanaktt/acadrust\", branch = \"main\" }\n").is_empty());
    assert!(
        !manifest_complaints(
            "[target.'cfg(unix)'.dependencies]\nx = { package = \"acadrust\", version = \"=1.0.0\" }\n"
        )
        .is_empty()
    );
    assert!(
        !manifest_complaints(
            "[dependencies]\nacadrust = { package = \"libviprs-acadrust\", version = \"=0.1.0\" }\n"
        )
        .is_empty()
    );
    assert!(
        !manifest_complaints(
            "[dependencies]\nacadrust = { version = \"=0.7.0\", registry = \"other\" }\n"
        )
        .is_empty()
    );
    assert!(
        manifest_complaints("[dependencies]\nacadrust = { version = \"=0.7.0\" }\n").is_empty()
    );
    assert!(manifest_complaints("[dependencies]\nacadrust = \"=0.7.0\"\n").is_empty());
    assert!(
        manifest_complaints("[dependencies]\nacadrust = { workspace = true, optional = true }\n")
            .is_empty()
    );
    assert!(
        manifest_complaints("[dependencies]\nacadrust = { path = \"../acadrust\" }\n").is_empty()
    );
    let registry = "[[package]]\nname = \"acadrust\"\nversion = \"0.7.0\"\nsource = \"registry+https://github.com/rust-lang/crates.io-index\"\n";
    assert!(lock_complaints(registry).is_empty());
    let git = "[[package]]\nname = \"acadrust\"\nversion = \"0.6.9\"\nsource = \"git+https://github.com/libviprs/acadrust?rev=4b2fea6a5819fe18eb6d498e2aa0fa0b7d2d3927#4b2fea6a5819fe18eb6d498e2aa0fa0b7d2d3927\"\n";
    assert!(!lock_complaints(git).is_empty());
    let alias = "[[package]]\nname = \"libviprs-acadrust\"\nversion = \"0.1.0\"\nsource = \"registry+https://github.com/rust-lang/crates.io-index\"\n";
    assert!(!lock_complaints(alias).is_empty());
}
