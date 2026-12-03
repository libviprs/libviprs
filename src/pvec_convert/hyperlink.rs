//! Which hyperlinks a plot keeps, and what they point at (issue #1750).
//!
//! A drawing's hyperlink is whatever a person typed into the attach-URL command, and a PDF viewer
//! follows it when the page is clicked, so only the web and mail schemes are kept: `http`,
//! `https` and `mailto`. A relative link is joined to the drawing's HYPERLINKBASE when that is an
//! `http` or `https` address, and refused otherwise. Everything else (`file:`, `javascript:`, a path
//! on a disk, a scheme nobody asked for) is refused with a note that names the scheme, never followed.

/// The most bytes of a link's URI.
pub(super) const MAX_URI: usize = 2048;
/// The most links one page carries.
pub(super) const MAX_PER_PAGE: usize = 10_000;
/// The most bytes of a link's description.
pub(super) const MAX_DESCRIPTION: usize = 1024;

/// The scheme of `s`, lower-cased, when it starts with one. One letter is a drive, not a scheme.
fn scheme(s: &str) -> Option<String> {
    let end = s.find(':')?;
    let name = &s[..end];
    let mut chars = name.chars();
    (name.len() >= 2
        && chars.next().is_some_and(|c| c.is_ascii_alphabetic())
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.')))
    .then(|| name.to_ascii_lowercase())
}

/// What a relative `link` points at under the web address `base`, or `None` when `base` is not one.
fn join(base: &str, link: &str) -> Option<String> {
    let base = base.trim();
    if !matches!(scheme(base).as_deref(), Some("http" | "https")) {
        return None;
    }
    // The base without its query and fragment; the authority ends at the next slash.
    let base = base.split(['?', '#']).next().unwrap_or(base);
    let after = base.find("://").map_or(0, |i| i + 3);
    let origin_end = base[after..].find('/').map_or(base.len(), |i| after + i);
    if link.starts_with("//") {
        return None;
    }
    if link.starts_with('/') {
        return Some(format!("{}{link}", &base[..origin_end]));
    }
    if link.starts_with(['?', '#']) {
        return Some(format!("{base}{link}"));
    }
    let dir_end = base[origin_end..]
        .rfind('/')
        .map_or(base.len(), |i| origin_end + i + 1);
    let dir = &base[..dir_end];
    Some(if dir.len() == origin_end {
        format!("{dir}/{link}")
    } else {
        format!("{dir}{link}")
    })
}

/// The URI a link keeps, or why it is refused: the scheme it names, `relative` for one that cannot be
/// joined to a web base, `invalid` for control characters and `too-long` past [`MAX_URI`] bytes.
pub(super) fn target(raw: &str, base: &str) -> Result<String, String> {
    let link = raw.trim();
    if link.chars().any(|c| c.is_control()) {
        return Err("invalid".to_owned());
    }
    let kept = match scheme(link) {
        Some(s) if matches!(s.as_str(), "http" | "https" | "mailto") => link.to_owned(),
        Some(s) => return Err(s),
        None => join(base, link).ok_or_else(|| "relative".to_owned())?,
    };
    if kept.len() > MAX_URI {
        return Err("too-long".to_owned());
    }
    Ok(kept)
}

#[cfg(test)]
mod tests {
    use super::target;

    #[test]
    fn only_web_and_mail_schemes_are_kept() {
        for ok in ["http://a/b", "HTTPS://a/b", "mailto:x@y.z"] {
            assert_eq!(target(ok, ""), Ok(ok.to_owned()));
        }
        for (raw, why) in [
            ("javascript:alert(1)", "javascript"),
            ("JavaScript:x", "javascript"),
            ("file:///etc/passwd", "file"),
            ("ftp://a", "ftp"),
            ("data:text/html,x", "data"),
            ("C:\\x\\y.pdf", "relative"),
            ("plans/a.pdf", "relative"),
            ("//host/x", "relative"),
            ("a\u{0}b", "invalid"),
        ] {
            assert_eq!(target(raw, ""), Err(why.to_owned()), "{raw}");
        }
    }

    #[test]
    fn a_relative_link_joins_only_a_web_base() {
        let base = "https://example.com/docs/index.html?x=1#top";
        assert_eq!(
            target("plan.pdf", base).unwrap(),
            "https://example.com/docs/plan.pdf"
        );
        assert_eq!(
            target("/abs/p.pdf", base).unwrap(),
            "https://example.com/abs/p.pdf"
        );
        assert_eq!(
            target("#sec", base).unwrap(),
            "https://example.com/docs/index.html#sec"
        );
        assert_eq!(
            target("p.pdf", "http://example.com").unwrap(),
            "http://example.com/p.pdf"
        );
        assert_eq!(
            target("p.pdf", "https://example.com/docs/").unwrap(),
            "https://example.com/docs/p.pdf"
        );
        assert_eq!(target("p.pdf", "file:///srv/"), Err("relative".to_owned()));
        assert_eq!(target("p.pdf", "docs/"), Err("relative".to_owned()));
    }

    #[test]
    fn the_cap_is_two_thousand_and_forty_eight_bytes() {
        let at = format!("https://e.com/{}", "a".repeat(2048 - 14));
        assert_eq!(at.len(), 2048);
        assert!(target(&at, "").is_ok());
        assert_eq!(target(&format!("{at}a"), ""), Err("too-long".to_owned()));
    }
}
