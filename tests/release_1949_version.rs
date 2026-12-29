const CHANGELOG: &str = include_str!("../CHANGELOG.md");

#[test]
fn issue_1949_the_crate_version_is_the_newest_changelog_release() {
    let newest = CHANGELOG
        .lines()
        .find_map(|line| {
            let rest = line.strip_prefix("## [")?;
            let (version, _) = rest.split_once(']')?;
            version
                .starts_with(|c: char| c.is_ascii_digit())
                .then_some(version)
        })
        .expect("CHANGELOG.md must have a released `## [x.y.z]` heading");
    assert_eq!(env!("CARGO_PKG_VERSION"), newest);
}

#[test]
fn issue_1949_the_changelog_keeps_a_0_8_0_section_that_says_0_7_0_was_never_published() {
    let start = CHANGELOG
        .find("\n## [0.8.0] - 2026-12-19\n")
        .expect("a `## [0.8.0] - 2026-12-19` heading");
    let section = &CHANGELOG[start + 1..];
    let end = section[3..].find("\n## ").map_or(section.len(), |i| i + 3);
    assert!(section[..end].contains("0.7.0 was never published to crates.io"));
}
