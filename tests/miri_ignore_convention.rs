use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

const INVENTORY: &str = include_str!("miri_fs_test_inventory.txt");

const SCANNED_DIRS: [&str; 2] = ["src", "tests"];

const FS_MARKERS: &[&str] = &[
    "tempfile::",
    "TempDir",
    "NamedTempFile",
    "std::fs::",
    "fs::canonicalize(",
    "fs::copy(",
    "fs::create_dir(",
    "fs::create_dir_all(",
    "fs::exists(",
    "fs::hard_link(",
    "fs::metadata(",
    "fs::read(",
    "fs::read_dir(",
    "fs::read_link(",
    "fs::read_to_string(",
    "fs::remove_dir(",
    "fs::remove_dir_all(",
    "fs::remove_file(",
    "fs::rename(",
    "fs::set_permissions(",
    "fs::symlink_metadata(",
    "fs::write(",
    "fs::File",
    "fs::OpenOptions",
    "File::open(",
    "File::create(",
    "File::create_new(",
    "OpenOptions::new(",
    "read_dir(",
    "symlink(",
    "symlink_file(",
    "symlink_dir(",
    "hard_link(",
    "std::os::unix::fs::",
    "std::os::windows::fs::",
    ".canonicalize()",
    ".exists()",
    ".try_exists()",
    ".is_file()",
    ".is_dir()",
    ".is_symlink()",
    ".metadata()",
    ".read_dir()",
    ".symlink_metadata()",
    "File::options(",
];

const PROCESS_MARKERS: &[&str] = &["Command::new(", "process::Command"];

const UNSUPPORTED_TEST_ATTRS: &[&str] = &["::test]", "#[test(", "#[test_case"];

const MIN_FILES: usize = 50;
const MIN_TESTS: usize = 1000;

const ANCHOR_FILES: &[&str] = &[
    "src/lib.rs",
    "src/checksum.rs",
    "src/engine.rs",
    "tests/non_exhaustive_enums.rs",
    "tests/workspace_layout.rs",
];

const EXPECTED_SRC_ANNOTATIONS: usize = 268;
const EXPECTED_SRC_MODULES: usize = 32;

const EXPECTED_PROCESS_SPAWNING_TESTS: usize = 73;

const UNANNOTATED_FS_EXCEPTIONS: &[&str] = &[];

const EXPECTED_FS_TOUCHING_TESTS: usize = 1973;

fn repo_root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
struct TestFn {
    file: String,
    name: String,
    annotated: bool,
    touches_fs: bool,
    spawns_process: bool,
}

impl TestFn {
    fn ledger_line(&self) -> String {
        let ann = if self.annotated {
            "annotated"
        } else {
            "unannotated"
        };
        let det = if self.touches_fs {
            "fs-detected"
        } else {
            "not-detected"
        };
        let (file, name) = (&self.file, &self.name);
        format!("{ann:<11} {det:<12} {file}::{name}")
    }

    fn is_tracked(&self) -> bool {
        self.touches_fs || self.annotated
    }
}

fn mask_literals_and_comments(src: &str) -> String {
    let c: Vec<char> = src.chars().collect();
    let n = c.len();
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    let mut prev_ident = false;

    fn blank(out: &mut String, c: &[char], from: usize, to: usize) {
        for &ch in &c[from..to] {
            out.push(if ch == '\n' { '\n' } else { ' ' });
        }
    }

    fn end_of_quoted(c: &[char], start: usize, quote: char) -> usize {
        let n = c.len();
        let mut j = start + 1;
        while j < n {
            if c[j] == '\\' {
                j += 2;
                continue;
            }
            if c[j] == quote {
                return j + 1;
            }
            j += 1;
        }
        n
    }

    while i < n {
        let ch = c[i];

        if ch == '/' && i + 1 < n && c[i + 1] == '/' {
            let mut j = i;
            while j < n && c[j] != '\n' {
                j += 1;
            }
            blank(&mut out, &c, i, j);
            i = j;
            prev_ident = false;
            continue;
        }

        if ch == '/' && i + 1 < n && c[i + 1] == '*' {
            let mut depth = 0usize;
            let mut j = i;
            while j < n {
                if c[j] == '/' && j + 1 < n && c[j + 1] == '*' {
                    depth += 1;
                    j += 2;
                    continue;
                }
                if c[j] == '*' && j + 1 < n && c[j + 1] == '/' {
                    depth -= 1;
                    j += 2;
                    if depth == 0 {
                        break;
                    }
                    continue;
                }
                j += 1;
            }
            blank(&mut out, &c, i, j);
            i = j;
            prev_ident = false;
            continue;
        }

        if !prev_ident && (ch == 'r' || ch == 'b') {
            let mut j = i;
            if c[j] == 'b' {
                j += 1;
            }
            let raw = j < n && c[j] == 'r';
            if raw {
                j += 1;
                let hash_start = j;
                while j < n && c[j] == '#' {
                    j += 1;
                }
                if j < n && c[j] == '"' {
                    let hashes = j - hash_start;
                    let mut k = j + 1;
                    let mut end = n;
                    while k < n {
                        if c[k] == '"' && c[k + 1..].iter().take(hashes).all(|&h| h == '#') {
                            end = (k + 1 + hashes).min(n);
                            break;
                        }
                        k += 1;
                    }
                    blank(&mut out, &c, i, end);
                    i = end;
                    prev_ident = false;
                    continue;
                }
            } else if j > i && j < n && (c[j] == '"' || c[j] == '\'') {
                let end = end_of_quoted(&c, j, c[j]);
                blank(&mut out, &c, i, end);
                i = end;
                prev_ident = false;
                continue;
            }
        }

        if ch == '"' {
            let end = end_of_quoted(&c, i, '"');
            blank(&mut out, &c, i, end);
            i = end;
            prev_ident = false;
            continue;
        }

        if ch == '\'' {
            let is_char_literal = (i + 1 < n && c[i + 1] == '\\')
                || (i + 2 < n && c[i + 2] == '\'')
                || (i + 1 < n && c[i + 1] == '\'');
            if is_char_literal {
                let end = end_of_quoted(&c, i, '\'');
                blank(&mut out, &c, i, end);
                i = end;
                prev_ident = false;
                continue;
            }
        }

        out.push(ch);
        prev_ident = ch.is_alphanumeric() || ch == '_';
        i += 1;
    }

    out
}

fn function_name(header: &str) -> Option<String> {
    let mut rest = header.trim();
    loop {
        let stripped = [
            "pub(crate) ",
            "pub(super) ",
            "pub ",
            "async ",
            "unsafe ",
            "const ",
        ]
        .iter()
        .find_map(|kw| rest.strip_prefix(kw));
        match stripped {
            Some(s) => rest = s.trim_start(),
            None => break,
        }
    }
    let rest = rest.strip_prefix("fn ")?.trim_start();
    let name: String = rest
        .chars()
        .take_while(|ch| ch.is_alphanumeric() || *ch == '_')
        .collect();
    if name.is_empty() { None } else { Some(name) }
}

fn fn_bodies(masked: &str) -> Vec<(String, usize, String)> {
    let lines: Vec<&str> = masked.lines().collect();
    let mut out: Vec<(String, usize, String)> = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        let Some(name) = function_name(line) else {
            continue;
        };
        let mut body = String::new();
        let mut depth = 0i64;
        let mut nesting = 0i64;
        let mut opened = false;
        let mut declaration = false;
        for line in &lines[i..] {
            for ch in line.chars() {
                match ch {
                    '{' => {
                        depth += 1;
                        opened = true;
                    }
                    '}' => depth -= 1,
                    '[' | '(' if !opened => nesting += 1,
                    ']' | ')' if !opened => nesting -= 1,
                    ';' if !opened && nesting == 0 => declaration = true,
                    _ => {}
                }
            }
            body.push_str(line);
            body.push('\n');
            if declaration || (opened && depth == 0) {
                break;
            }
        }
        if !declaration {
            out.push((name, i, body));
        }
    }
    out
}

fn mentions_ident(body: &str, ident: &str) -> bool {
    let bytes = body.as_bytes();
    let word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    body.match_indices(ident).any(|(at, _)| {
        let before = at == 0 || !word(bytes[at - 1]);
        let end = at + ident.len();
        let after = end == bytes.len() || !word(bytes[end]);
        before && after
    })
}

fn process_spawning_fns(masked: &str) -> BTreeSet<String> {
    reaching_fns(masked, PROCESS_MARKERS, &|_| true)
}

fn cfg_test_item_ranges(masked: &str) -> Vec<(usize, usize)> {
    let lines: Vec<&str> = masked.lines().collect();
    let mut out = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        if line.trim() != "#[cfg(test)]" {
            continue;
        }
        let mut j = i + 1;
        while j < lines.len() && lines[j].trim().starts_with("#[") {
            j += 1;
        }
        if j >= lines.len() {
            continue;
        }
        let mut depth = 0i64;
        let mut nesting = 0i64;
        let mut opened = false;
        let mut ended = false;
        let mut k = j;
        while k < lines.len() {
            for ch in lines[k].chars() {
                match ch {
                    '{' => {
                        depth += 1;
                        opened = true;
                    }
                    '}' => depth -= 1,
                    '[' | '(' if !opened => nesting += 1,
                    ']' | ')' if !opened => nesting -= 1,
                    ';' if !opened && nesting == 0 => ended = true,
                    _ => {}
                }
                if ended {
                    break;
                }
            }
            if ended || (opened && depth == 0) {
                break;
            }
            k += 1;
        }
        out.push((j, k.min(lines.len().saturating_sub(1))));
    }
    out
}

fn reaching_fns(
    masked: &str,
    markers: &[&str],
    in_scope: &dyn Fn(usize) -> bool,
) -> BTreeSet<String> {
    let bodies: Vec<(String, usize, String)> = fn_bodies(masked)
        .into_iter()
        .filter(|(_, at, _)| in_scope(*at))
        .collect();
    let mut reaching: BTreeSet<String> = bodies
        .iter()
        .filter(|(_, _, body)| markers.iter().any(|m| body.contains(m)))
        .map(|(name, _, _)| name.clone())
        .collect();
    loop {
        let mut grew = false;
        for (name, _, body) in &bodies {
            if reaching.contains(name) {
                continue;
            }
            if reaching.iter().any(|callee| mentions_ident(body, callee)) {
                reaching.insert(name.clone());
                grew = true;
            }
        }
        if !grew {
            return reaching;
        }
    }
}

fn scan_source(rel: &str, src: &str) -> Vec<TestFn> {
    let masked = mask_literals_and_comments(src);
    assert_eq!(
        masked.chars().count(),
        src.chars().count(),
        "{rel}: masking changed the character count, so line numbers no longer line up"
    );

    for bad in UNSUPPORTED_TEST_ATTRS {
        assert!(
            !masked.contains(bad),
            "{rel}: found a test attribute spelled `{bad}`, which this scanner does not \
             understand. Teach `tests/miri_ignore_convention.rs` about it rather than \
             letting it skip the test."
        );
    }

    let spawning = process_spawning_fns(&masked);
    let ranges = cfg_test_item_ranges(&masked);
    let whole_file_is_test_scaffolding = rel.starts_with("tests/");
    let fs_reaching = reaching_fns(&masked, FS_MARKERS, &|at| {
        whole_file_is_test_scaffolding || ranges.iter().any(|(a, b)| at >= *a && at <= *b)
    });
    let lines: Vec<&str> = masked.lines().collect();
    let raw: Vec<&str> = src.lines().collect();

    let mut depth = 0i64;
    for (idx, line) in lines.iter().enumerate() {
        for ch in line.chars() {
            match ch {
                '{' => depth += 1,
                '}' => depth -= 1,
                _ => {}
            }
        }
        assert!(
            depth >= 0,
            "{rel}:{}: brace depth went negative, so the masker mishandled a literal or \
             comment above this line",
            idx + 1
        );
    }
    assert_eq!(
        depth, 0,
        "{rel}: braces do not balance over the whole file, so the masker mishandled a \
         literal or comment somewhere in it"
    );

    let mut found = Vec::new();
    let mut i = 0usize;
    while i < lines.len() {
        if lines[i].trim() != "#[test]" {
            i += 1;
            continue;
        }

        let mut start = i;
        while start > 0 && lines[start - 1].trim().starts_with("#[") {
            start -= 1;
        }
        let mut j = i + 1;
        while j < lines.len() && lines[j].trim().starts_with("#[") {
            j += 1;
        }
        assert!(
            j < lines.len(),
            "{rel}:{}: `#[test]` runs to end of file with no function after it",
            i + 1
        );
        let name = function_name(lines[j]).unwrap_or_else(|| {
            panic!(
                "{rel}:{}: expected a `fn` header after `#[test]`, found `{}`. Either the \
                 attribute block uses a form this scanner does not parse, or the file layout \
                 changed; teach `tests/miri_ignore_convention.rs` about it.",
                j + 1,
                raw.get(j).unwrap_or(&"").trim()
            )
        });

        let annotated = lines[start..j]
            .iter()
            .any(|l| l.contains("cfg_attr(miri") && l.contains("ignore"));

        let mut body = String::new();
        let mut body_depth = 0i64;
        let mut opened = false;
        let mut k = j;
        while k < lines.len() {
            for ch in lines[k].chars() {
                match ch {
                    '{' => {
                        body_depth += 1;
                        opened = true;
                    }
                    '}' => body_depth -= 1,
                    _ => {}
                }
            }
            body.push_str(lines[k]);
            body.push('\n');
            if opened && body_depth == 0 {
                break;
            }
            k += 1;
        }
        assert!(
            opened && body_depth == 0,
            "{rel}:{}: the body of `{name}` never closed before end of file",
            j + 1
        );

        let touches_fs = FS_MARKERS.iter().any(|m| body.contains(m)) || fs_reaching.contains(&name);
        let spawns_process = spawning.contains(&name);
        found.push(TestFn {
            file: rel.to_string(),
            name,
            annotated,
            touches_fs,
            spawns_process,
        });
        i = k + 1;
    }

    let naive_tests = lines.iter().filter(|l| l.trim() == "#[test]").count();
    assert_eq!(
        naive_tests,
        found.len(),
        "{rel}: found {naive_tests} `#[test]` lines but parsed {} test functions, so the \
         parse is skipping some",
        found.len()
    );

    let naive_annotations = lines.iter().filter(|l| l.contains("cfg_attr(miri")).count();
    let parsed_annotations = found.iter().filter(|t| t.annotated).count();
    assert_eq!(
        naive_annotations, parsed_annotations,
        "{rel}: {naive_annotations} lines carry `cfg_attr(miri` but only {parsed_annotations} \
         of them landed on a parsed test. An annotation outside a `#[test]` attribute block \
         is invisible to this guard, so either move it or teach the guard about it."
    );

    found
}

fn rs_files_under(dir: &Path, rel_prefix: &str, out: &mut Vec<(String, PathBuf)>) {
    let entries =
        std::fs::read_dir(dir).unwrap_or_else(|e| panic!("cannot read {}: {e}", dir.display()));
    let mut names: Vec<PathBuf> = entries
        .map(|e| e.expect("cannot read a directory entry").path())
        .collect();
    names.sort();
    for path in names {
        let name = path
            .file_name()
            .expect("directory entry with no file name")
            .to_str()
            .unwrap_or_else(|| panic!("non-UTF-8 path under {}", dir.display()))
            .to_string();
        let rel = if rel_prefix.is_empty() {
            name.clone()
        } else {
            format!("{rel_prefix}/{name}")
        };
        if path.is_dir() {
            rs_files_under(&path, &rel, out);
        } else if name.ends_with(".rs") {
            out.push((rel, path));
        }
    }
}

fn scan_repo() -> Vec<TestFn> {
    let root = repo_root();
    let mut files: Vec<(String, PathBuf)> = Vec::new();
    for dir in SCANNED_DIRS {
        let path = root.join(dir);
        assert!(
            path.is_dir(),
            "{} is not a directory, so the scan is rooted wrongly",
            path.display()
        );
        rs_files_under(&path, dir, &mut files);
    }

    assert!(
        files.len() >= MIN_FILES,
        "the walk found only {} `.rs` files under {SCANNED_DIRS:?}, below the floor of \
         {MIN_FILES}. The scan is rooted wrongly or the recursion broke; it is not that the \
         repository shrank by half.",
        files.len()
    );
    let seen: BTreeSet<&str> = files.iter().map(|(rel, _)| rel.as_str()).collect();
    for anchor in ANCHOR_FILES {
        assert!(
            seen.contains(anchor),
            "the walk did not reach `{anchor}`, so it is not seeing the real source tree"
        );
    }

    let mut tests = Vec::new();
    for (rel, path) in &files {
        let src = std::fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
        tests.extend(scan_source(rel, &src));
    }

    assert!(
        tests.len() >= MIN_TESTS,
        "the scan parsed only {} `#[test]` functions, below the floor of {MIN_TESTS}. \
         Something stopped the parse, it is not that the suite shrank.",
        tests.len()
    );

    tests.sort();
    tests
}

fn inventory() -> BTreeSet<String> {
    INVENTORY
        .lines()
        .map(str::trim_end)
        .filter(|l| !l.trim().is_empty() && !l.trim_start().starts_with('#'))
        .map(|l| {
            let mut it = l.split_whitespace();
            let ann = it.next().expect("inventory line with no status column");
            let det = it.next().expect("inventory line with no detection column");
            let path = it.next().expect("inventory line with no test path");
            assert!(
                it.next().is_none(),
                "inventory line has more than three columns: `{l}`"
            );
            assert!(
                ann == "annotated" || ann == "unannotated",
                "inventory line has an unknown status `{ann}`: `{l}`"
            );
            assert!(
                det == "fs-detected" || det == "not-detected",
                "inventory line has an unknown detection column `{det}`: `{l}`"
            );
            format!("{ann:<11} {det:<12} {path}")
        })
        .collect()
}

#[test]
#[cfg_attr(miri, ignore)]
fn filesystem_touching_tests_match_the_recorded_inventory() {
    let live: BTreeSet<String> = scan_repo()
        .iter()
        .filter(|t| t.is_tracked())
        .map(TestFn::ledger_line)
        .collect();
    let recorded = inventory();

    if live == recorded {
        return;
    }

    let mut msg = String::new();
    msg.push_str(
        "\ntests/miri_fs_test_inventory.txt no longer describes the tree.\n\n\
         Every test listed there either touches the filesystem or carries \
         `#[cfg_attr(miri, ignore)]`. Miri aborts the whole run on the first filesystem \
         call it refuses, so an unannotated filesystem test takes down the merge gate and \
         reports as a Miri failure rather than as a missing annotation (issue #652).\n\n",
    );

    let added: Vec<&String> = live.difference(&recorded).collect();
    if !added.is_empty() {
        let _ = writeln!(
            msg,
            "{} test(s) in the tree are not recorded as written:",
            added.len()
        );
        for line in &added {
            let _ = writeln!(msg, "  + {line}");
        }
        msg.push_str(
            "\nIf a `+ unannotated` line is new, add `#[cfg_attr(miri, ignore)]` to that \
             test. Only record it as `unannotated` if it genuinely has to run under Miri, \
             and say why in the review.\n\n",
        );
    }

    let removed: Vec<&String> = recorded.difference(&live).collect();
    if !removed.is_empty() {
        let _ = writeln!(
            msg,
            "{} recorded test(s) no longer look like that:",
            removed.len()
        );
        for line in &removed {
            let _ = writeln!(msg, "  - {line}");
        }
        msg.push_str(
            "\nA `- annotated` line paired with a `+ unannotated` line for the same test \
             means somebody deleted the annotation.\n\n",
        );
    }

    msg.push_str("Regenerated inventory body:\n");
    for line in &live {
        let _ = writeln!(msg, "{line}");
    }

    panic!("{msg}");
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_annotated_set_stays_the_size_it_is_documented_to_be() {
    let tests = scan_repo();
    let annotated: Vec<&TestFn> = tests.iter().filter(|t| t.annotated).collect();
    let src_annotated: Vec<&&TestFn> = annotated
        .iter()
        .filter(|t| t.file.starts_with("src/"))
        .collect();
    let modules: BTreeSet<&str> = src_annotated.iter().map(|t| t.file.as_str()).collect();

    assert_eq!(
        src_annotated.len(),
        EXPECTED_SRC_ANNOTATIONS,
        "`src/` carries {} annotated tests, not {EXPECTED_SRC_ANNOTATIONS}. Adding or \
         removing one is fine, but move `EXPECTED_SRC_ANNOTATIONS` in the same change. \
         `merge-gate.yml` deliberately quotes no count, so it needs no edit for this. \
         Modules involved: {modules:?}",
        src_annotated.len()
    );
    assert_eq!(
        modules.len(),
        EXPECTED_SRC_MODULES,
        "expected {EXPECTED_SRC_MODULES} annotated modules under `src/`, found {modules:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn no_process_spawning_test_can_run_under_miri() {
    let tests = scan_repo();
    let offenders: Vec<String> = tests
        .iter()
        .filter(|t| t.spawns_process && !t.annotated)
        .map(|t| format!("  {}::{}", t.file, t.name))
        .collect();
    assert!(
        offenders.is_empty(),
        "{} test(s) reach `std::process` without `#[cfg_attr(miri, ignore)]`:\n{}\n\n\
         Any one of them ends the whole Miri run on the first `fork`, whatever \
         `MIRIFLAGS` says, so the annotation is not optional here the way it is for \
         the filesystem rows (issue #714). If a test genuinely must not carry it, the \
         fix is to stop it spawning, not to widen this check.",
        offenders.len(),
        offenders.join("\n")
    );

    let spawning: Vec<String> = tests
        .iter()
        .filter(|t| t.spawns_process)
        .map(|t| format!("  {}::{}", t.file, t.name))
        .collect();
    assert_eq!(
        spawning.len(),
        EXPECTED_PROCESS_SPAWNING_TESTS,
        "the detector found {} process-spawning tests, not \
         {EXPECTED_PROCESS_SPAWNING_TESTS}. Adding or removing one is fine, but move \
         the constant in the same change, because the check above is satisfied by a \
         detector that has stopped finding anything at all. Found:\n{}",
        spawning.len(),
        spawning.join("\n")
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn no_filesystem_touching_test_runs_under_miri_outside_the_named_exceptions() {
    let tests = scan_repo();
    let allowed: BTreeSet<&str> = UNANNOTATED_FS_EXCEPTIONS.iter().copied().collect();

    let live: BTreeSet<String> = tests
        .iter()
        .filter(|t| t.touches_fs && !t.annotated)
        .map(|t| format!("{}::{}", t.file, t.name))
        .collect();

    let offenders: Vec<&String> = live
        .iter()
        .filter(|k| !allowed.contains(k.as_str()))
        .collect();
    assert!(
        offenders.is_empty(),
        "{} filesystem-touching test(s) have no `#[cfg_attr(miri, ignore)]` and are not \
         named in `UNANNOTATED_FS_EXCEPTIONS`:\n{}\n\n\
         Miri runs with isolation on since #711, so the first one of these the run reaches \
         ends the whole session with `unsupported operation` and the gate reports nothing \
         at all. Add the annotation. Adding a name to the exception list instead needs a \
         reason that survives review and an issue to carry it, because the cost is the \
         whole gate rather than one test.",
        offenders.len(),
        offenders
            .iter()
            .map(|k| format!("  {k}"))
            .collect::<Vec<_>>()
            .join("\n")
    );

    let stale: Vec<&&str> = UNANNOTATED_FS_EXCEPTIONS
        .iter()
        .filter(|k| !live.contains(**k))
        .collect();
    assert!(
        stale.is_empty(),
        "`UNANNOTATED_FS_EXCEPTIONS` names {} test(s) that are not unannotated \
         filesystem-touching tests any more:\n{}\n\n\
         Either they were annotated, in which case delete the entry and close the issue it \
         carries, or they were renamed or deleted. An exception list nobody prunes stops \
         describing the tree and starts excusing whatever happens to match it.",
        stale.len(),
        stale
            .iter()
            .map(|k| format!("  {k}"))
            .collect::<Vec<_>>()
            .join("\n")
    );

    let touching = tests.iter().filter(|t| t.touches_fs).count();
    assert_eq!(
        touching, EXPECTED_FS_TOUCHING_TESTS,
        "the detector found {touching} filesystem-touching tests, not \
         {EXPECTED_FS_TOUCHING_TESTS}. Adding or removing one is fine, but move the \
         constant in the same change, because the assertion above is satisfied by a \
         detector that has stopped recognising a filesystem call at all."
    );
}

#[test]
fn the_detector_follows_a_spawn_through_helpers() {
    let src = r#"
fn runs_cargo() -> String {
    let out = Command::new("cargo").output().unwrap();
    String::from_utf8(out.stdout).unwrap()
}

fn graph() -> String {
    runs_cargo()
}

fn passes_it_as_a_reference() -> Vec<String> {
    [0usize].iter().map(runs_cargo_of).collect()
}

fn runs_cargo_of(_: &usize) -> String {
    runs_cargo()
}

fn pure_helper() -> usize {
    41 + 1
}

fn rerun_counter() -> usize {
    7
}

mod tests {
    #[test]
    fn spawns_directly() {
        let _ = Command::new("true").status();
    }

    #[test]
    fn spawns_two_hops_down() {
        assert!(!graph().is_empty());
    }

    #[test]
    fn mentions_command_new_in_a_string_only() {
        let msg = "Command::new("cargo") failed";
        assert!(msg.contains("failed"));
    }

    #[test]
    fn takes_the_helper_as_a_function_reference() {
        assert!(!passes_it_as_a_reference().is_empty());
    }

    #[test]
    fn calls_only_a_pure_helper() {
        assert_eq!(pure_helper() + rerun_counter(), 49);
    }
}
"#;
    let found = scan_source("fixture.rs", src);
    let by_name: Vec<(&str, bool)> = found
        .iter()
        .map(|t| (t.name.as_str(), t.spawns_process))
        .collect();
    assert_eq!(
        by_name,
        vec![
            ("spawns_directly", true),
            ("spawns_two_hops_down", true),
            ("mentions_command_new_in_a_string_only", false),
            ("takes_the_helper_as_a_function_reference", true),
            ("calls_only_a_pure_helper", false),
        ],
        "the process detector must follow calls within the file, including one passed \
         as a bare function reference, and must not fire on a marker that only appears \
         inside a string literal"
    );
}

#[test]
fn the_documented_blind_spots_are_still_blind() {
    let cases = [
        (
            "an aliased import",
            r#"
use std::process::Command as Cmd;

fn runs() -> bool {
    Cmd::new("true").status().is_ok()
}

mod tests {
    #[test]
    fn spawns_through_an_alias() {
        assert!(runs());
    }
}
"#,
        ),
        (
            "a spawn inside a macro body",
            r#"
macro_rules! run_it {
    () => {
        Command::new("true").status()
    };
}

mod tests {
    #[test]
    fn spawns_through_a_macro() {
        let _ = run_it!();
    }
}
"#,
        ),
        (
            "a closure in a static",
            r#"
static RUNNER: fn() -> bool = || Command::new("true").status().is_ok();

mod tests {
    #[test]
    fn spawns_through_a_static_closure() {
        assert!(RUNNER());
    }
}
"#,
        ),
    ];
    for (what, src) in cases {
        let found = scan_source("fixture.rs", src);
        assert_eq!(found.len(), 1, "{what}: expected one test, got {found:?}");
        assert!(
            !found[0].spawns_process,
            "{what} is now detected, which is an improvement. Move this cell into \
             the helper-following check and drop the bullet from the module docs, \
             so the two do not disagree."
        );
    }
}

#[test]
fn a_semicolon_inside_a_signature_type_does_not_drop_the_function() {
    let src = r#"
fn fingerprint() -> [u8; 32] {
    let _ = Command::new("true").status();
    [0u8; 32]
}

fn constrained<T>(_x: T) -> usize
where
    T: Into<[u8; 4]>,
{
    let _ = Command::new("true").status();
    4
}

mod tests {
    #[test]
    fn calls_fingerprint() {
        assert_eq!(fingerprint().len(), 32);
    }

    #[test]
    fn calls_constrained() {
        assert_eq!(constrained([0u8; 4]), 4);
    }
}
"#;
    let masked = mask_literals_and_comments(src);
    let parsed: BTreeSet<String> = fn_bodies(&masked).into_iter().map(|(n, _, _)| n).collect();
    for want in ["fingerprint", "constrained"] {
        assert!(
            parsed.contains(want),
            "`{want}` must reach the fn map; its signature carries a `;` inside \
             brackets, not a bodyless declaration. Parsed: {parsed:?}"
        );
    }
    assert_eq!(
        scan_source("fixture.rs", src)
            .iter()
            .map(|t| (t.name.as_str(), t.spawns_process))
            .collect::<Vec<_>>(),
        vec![("calls_fingerprint", true), ("calls_constrained", true)],
        "and both callers must therefore be seen as spawning"
    );
}

#[test]
fn a_bodyless_declaration_does_not_borrow_the_next_function_s_spawn() {
    let src = r#"
trait Runner {
    fn run(&self) -> String;
}

fn spawns() -> String {
    let _ = Command::new("true").status();
    String::new()
}

struct R;

impl Runner for R {
    fn run(&self) -> String {
        String::new()
    }
}

mod tests {
    #[test]
    fn calls_only_the_trait_method() {
        assert!(R.run().is_empty());
    }
}
"#;
    let found = scan_source("fixture.rs", src);
    assert_eq!(
        found
            .iter()
            .map(|t| (t.name.as_str(), t.spawns_process))
            .collect::<Vec<_>>(),
        vec![("calls_only_the_trait_method", false)],
        "the declaration above `spawns` must not take its `Command::new` with it"
    );
}

#[test]
fn the_detector_distinguishes_calls_from_mentions() {
    let src = r#"
mod tests {
    /// Writes a tile with `std::fs::write` and checks it.
    #[test]
    fn mentions_fs_only_in_a_doc_comment() {
        assert_eq!(1 + 1, 2);
    }

    #[test]
    fn reports_a_path_in_an_error_message() {
        let msg = "std::fs::write failed for tempfile::tempdir()";
        assert!(msg.contains("failed"));
    }

    #[test]
    #[cfg_attr(miri, ignore)] // filesystem access blocked by Miri isolation
    fn really_writes() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a"), b"x").unwrap();
    }

    #[test]
    fn really_writes_but_forgot_the_annotation() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a"), b"x").unwrap();
    }
}
"#;
    let found = scan_source("fixture.rs", src);
    let by_name: Vec<(&str, bool, bool)> = found
        .iter()
        .map(|t| (t.name.as_str(), t.touches_fs, t.annotated))
        .collect();
    assert_eq!(
        by_name,
        vec![
            ("mentions_fs_only_in_a_doc_comment", false, false),
            ("reports_a_path_in_an_error_message", false, false),
            ("really_writes", true, true),
            ("really_writes_but_forgot_the_annotation", true, false),
        ],
        "the detector must ignore comments and string literals and must read the \
         annotation off the attribute block"
    );
}

#[test]
fn every_spelling_of_a_stat_call_is_a_filesystem_marker() {
    let cases: [(&str, &str); 9] = [
        ("exists", "let _ = p.exists();"),
        ("try_exists", "let _ = p.try_exists().unwrap();"),
        ("is_file", "let _ = p.is_file();"),
        ("is_dir", "let _ = p.is_dir();"),
        ("is_symlink", "let _ = p.is_symlink();"),
        ("symlink_metadata", "let _ = p.symlink_metadata().unwrap();"),
        ("metadata", "let _ = p.metadata().unwrap();"),
        ("canonicalize", "let _ = p.canonicalize().unwrap();"),
        (
            "File::options",
            "let _ = File::options().read(true).open(p).unwrap();",
        ),
    ];
    let mut missed = Vec::new();
    for (label, call) in cases {
        let src = format!(
            "#[test]\nfn t() {{\n    let p = std::path::Path::new(\"x\");\n    {call}\n}}\n"
        );
        let found = scan_source("fixture.rs", &src);
        assert_eq!(found.len(), 1, "the fixture must parse as one test: {src}");
        if !found[0].touches_fs {
            missed.push(label);
        }
    }
    assert!(
        missed.is_empty(),
        "these spellings of a stat call are not filesystem markers, so a test \
         using one skips the inventory and ends the whole Miri run on its \
         first syscall (issue #949): {missed:?}"
    );

    let pure = "#[test]\nfn t() {\n    assert_eq!(1 + 1, 2);\n}\n";
    let found = scan_source("fixture.rs", pure);
    assert!(
        !found[0].touches_fs,
        "a test that touches nothing must not be detected"
    );
}

#[test]
fn the_filesystem_detector_follows_a_test_helper_but_not_the_library() {
    let integration = r#"
fn sample() -> Vec<u8> {
    std::fs::read("fixture.exr").expect("committed fixture")
}

#[test]
fn reads_through_the_helper() {
    assert!(!sample().is_empty());
}

#[test]
fn touches_nothing_at_all() {
    assert_eq!(1 + 1, 2);
}
"#;
    let scanned = scan_source("tests/fixture.rs", integration);
    let found: Vec<(&str, bool)> = scanned
        .iter()
        .map(|t| (t.name.as_str(), t.touches_fs))
        .collect();
    assert_eq!(
        found,
        vec![
            ("reads_through_the_helper", true),
            ("touches_nothing_at_all", false)
        ],
        "every function in an integration test is scaffolding, so a helper that reads a \
         file has to carry to its callers"
    );

    let module = r#"
pub fn load_profile(path: Option<&str>) -> Vec<u8> {
    match path {
        Some(p) => std::fs::read(p).expect("profile"),
        None => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seeded_dir() -> std::path::PathBuf {
        let d = tempfile::tempdir().expect("tempdir");
        d.keep()
    }

    #[test]
    fn calls_the_scaffolding_helper() {
        assert!(seeded_dir().to_str().is_some());
    }

    #[test]
    fn calls_the_library_with_no_path() {
        assert!(load_profile(None).is_empty());
    }
}
"#;
    let scanned = scan_source("src/fixture.rs", module);
    let found: Vec<(&str, bool)> = scanned
        .iter()
        .map(|t| (t.name.as_str(), t.touches_fs))
        .collect();
    assert_eq!(
        found,
        vec![
            ("calls_the_scaffolding_helper", true),
            ("calls_the_library_with_no_path", false),
        ],
        "in a `src/` module the follower takes helpers inside `#[cfg(test)]` and stops at \
         the library boundary: `load_profile` can open a path, and a caller passing `None` \
         is not evidence that it does"
    );
}

#[test]
fn the_detector_reads_the_annotation_in_either_order() {
    let src = r#"
mod tests {
    #[cfg_attr(miri, ignore)]
    #[test]
    fn annotation_above() {
        let _ = tempfile::tempdir();
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn annotation_below() {
        let _ = tempfile::tempdir();
    }
}
"#;
    let found = scan_source("fixture.rs", src);
    assert_eq!(found.len(), 2, "both tests must be parsed, got {found:?}");
    assert!(
        found.iter().all(|t| t.annotated && t.touches_fs),
        "both orders must read as annotated, got {found:?}"
    );
}

#[test]
fn the_body_scan_survives_braces_in_literals() {
    let src = "
mod tests {
    #[test]
    fn braces_in_literals() {
        let a = \"{{{\";
        let b = '}';
        let c = r#\"} } }\"#;
        let _ = (a, b, c);
    }

    #[test]
    fn after_the_tricky_one() {
        let _ = std::fs::read_dir(\".\");
    }
}
";
    let found = scan_source("fixture.rs", src);
    assert_eq!(
        found.iter().map(|t| t.name.as_str()).collect::<Vec<_>>(),
        vec!["braces_in_literals", "after_the_tricky_one"],
        "a literal full of braces must not swallow the tests after it"
    );
    assert!(!found[0].touches_fs, "literals are not filesystem calls");
    assert!(found[1].touches_fs, "`std::fs::read_dir` is");
}

#[test]
fn the_filesystem_detector_s_blind_spots_are_still_blind() {
    let cases = [
        (
            "an aliased import",
            r#"
use std::fs as f;

fn slurp() -> Vec<u8> {
    f::read("fixture.bin").expect("committed fixture")
}

#[test]
fn reads_through_an_alias() {
    assert!(!slurp().is_empty());
}
"#,
        ),
        (
            "a read inside a macro body",
            r#"
macro_rules! slurp {
    () => {
        std::fs::read("fixture.bin").expect("committed fixture")
    };
}

#[test]
fn reads_through_a_macro() {
    let bytes: Vec<u8> = slurp!();
    assert!(!bytes.is_empty());
}
"#,
        ),
        (
            "a closure in a static",
            r#"
static READER: fn() -> Vec<u8> = || std::fs::read("fixture.bin").expect("committed fixture");

#[test]
fn reads_through_a_static_closure() {
    assert!(!READER().is_empty());
}
"#,
        ),
    ];
    for (what, src) in cases {
        let found = scan_source("tests/fixture.rs", src);
        assert_eq!(found.len(), 1, "{what}: expected one test, got {found:?}");
        assert!(
            !found[0].touches_fs,
            "{what} is now detected, which is an improvement. Move this cell into \
             `the_filesystem_detector_follows_a_test_helper_but_not_the_library` and \
             drop the bullet from the module docs, so the two do not disagree."
        );
    }

    let plain = r#"
fn slurp() -> Vec<u8> {
    std::fs::read("fixture.bin").expect("committed fixture")
}

#[test]
fn reads_through_a_plain_helper() {
    assert!(!slurp().is_empty());
}
"#;
    let found = scan_source("tests/fixture.rs", plain);
    assert_eq!(found.len(), 1, "expected one test, got {found:?}");
    assert!(
        found[0].touches_fs,
        "the same fixture with the helper spelled plainly has to be detected, or the \
         three misses above say nothing about those three shapes"
    );
}

#[test]
fn the_filesystem_follower_takes_a_cfg_test_helper_outside_a_mod_tests() {
    let src = r#"
pub fn load_profile(path: Option<&str>) -> Vec<u8> {
    match path {
        Some(p) => std::fs::read(p).expect("profile"),
        None => Vec::new(),
    }
}

#[cfg(test)]
fn seeded_dir() -> std::path::PathBuf {
    let d = tempfile::tempdir().expect("tempdir");
    d.keep()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calls_the_free_cfg_test_helper() {
        assert!(seeded_dir().to_str().is_some());
    }

    #[test]
    fn calls_the_library_with_no_path() {
        assert!(load_profile(None).is_empty());
    }
}
"#;
    let scanned = scan_source("src/fixture.rs", src);
    let found: Vec<(&str, bool)> = scanned
        .iter()
        .map(|t| (t.name.as_str(), t.touches_fs))
        .collect();
    assert_eq!(
        found,
        vec![
            ("calls_the_free_cfg_test_helper", true),
            ("calls_the_library_with_no_path", false),
        ],
        "a `#[cfg(test)]` free helper is scaffolding and has to carry to its callers, \
         and the library boundary still has to hold"
    );

    let bracketed = r#"
#[cfg(test)]
impl<T> Fixtures for Corpus<T>
where
    T: Into<[u8; 4]>,
{
    fn sample(&self) -> Vec<u8> {
        std::fs::read("fixture.bin").expect("committed fixture")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calls_the_method_past_the_semicolon() {
        assert!(!Corpus::<u8>::default().sample().is_empty());
    }
}
"#;
    let scanned = scan_source("src/fixture.rs", bracketed);
    let found: Vec<(&str, bool)> = scanned
        .iter()
        .map(|t| (t.name.as_str(), t.touches_fs))
        .collect();
    assert_eq!(
        found,
        vec![("calls_the_method_past_the_semicolon", true)],
        "`T: Into<[u8; 4]>` carries a `;` inside the item header, and reading that as \
         the end of the item puts every method of the impl back out of scope"
    );
}
