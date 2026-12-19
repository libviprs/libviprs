const CHANGELOG: &str = include_str!("../CHANGELOG.md");

#[test]
fn issue_1949_the_crate_is_version_0_8_0() {
    assert_eq!(env!("CARGO_PKG_VERSION"), "0.8.0");
}

#[test]
fn issue_1949_the_changelog_files_the_notes_under_0_8_0_below_a_bare_unreleased() {
    let unreleased = CHANGELOG
        .find("\n## [Unreleased]\n")
        .expect("CHANGELOG.md must have an `## [Unreleased]` block");
    let rest = &CHANGELOG[unreleased + "\n## [Unreleased]\n".len()..];
    let next_heading = rest.trim_start().lines().next().unwrap();
    assert_eq!(next_heading, "## [0.8.0] - 2026-12-19");
}

#[test]
fn issue_1949_the_changelog_says_0_7_0_was_never_published() {
    let start = CHANGELOG.find("\n## [0.8.0]").expect("a `## [0.8.0]` heading");
    let section = &CHANGELOG[start + 1..];
    let end = section[3..].find("\n## ").map_or(section.len(), |i| i + 3);
    assert!(section[..end].contains("0.7.0 was never published to crates.io"));
}
