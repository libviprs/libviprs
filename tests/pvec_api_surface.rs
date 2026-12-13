use std::fs;
use std::path::{Path, PathBuf};

const ALLOWED_ROOTS: &[&str] = &[
    "pvec_capabilities",
    "pvec_components",
    "pvec_entity",
    "pvec_facade",
    "pvec_geometry",
    "pvec_numeric",
];

const CONTAINER_FILES: &[&str] = &["src/pvec/pdf_to_pvec.rs", "src/pvec/writer.rs"];

const PHYSICAL_SEGMENTS: &[&str] = &[
    "container",
    "stream",
    "block",
    "blocks",
    "index",
    "directory",
    "header",
    "layout",
    "layouts",
    "codec",
    "hot",
    "advanced",
    "aligned",
    "arena",
    "spec",
    "manifest",
];

const PHYSICAL_ROOTS: &[&str] = &[
    "pvec_container",
    "pvec_stream",
    "pvec_codec",
    "pvec_corpus",
    "pvec_sources",
];

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for e in fs::read_dir(dir).unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display())) {
        let p = e.unwrap().path();
        if p.is_dir() {
            rust_files(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

fn strip_comments(src: &str) -> String {
    src.lines()
        .map(|l| match l.find("//") {
            Some(i) => &l[..i],
            None => l,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn is_ident(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

fn pvec_paths(src: &str) -> Vec<Vec<String>> {
    let text = strip_comments(src);
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let at_start = i == 0 || !(is_ident(chars[i - 1]) || chars[i - 1] == ':');
        if !at_start || !(chars[i] == 'p') {
            i += 1;
            continue;
        }
        let mut j = i;
        while j < chars.len() && is_ident(chars[j]) {
            j += 1;
        }
        let word: String = chars[i..j].iter().collect();
        let is_root = word.starts_with("pvec_");
        let followed = chars[j..].starts_with(&[':', ':']);
        if !(is_root && followed) {
            i = j.max(i + 1);
            continue;
        }
        let mut k = j;
        let mut depth = 0i32;
        while k < chars.len() {
            match chars[k] {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth < 0 {
                        break;
                    }
                }
                ';' | '(' | ')' | '<' | '>' | '=' | '&' | '"' | '[' | ']' => break,
                ',' if depth == 0 => break,
                _ => {}
            }
            k += 1;
        }
        let rest: String = chars[j + 2..k].iter().collect();
        for leaf in flatten_group(&rest) {
            let mut seg = vec![word.clone()];
            seg.extend(leaf);
            out.push(seg);
        }
        i = k.max(i + 1);
    }
    out
}

type Leaves = Vec<Vec<String>>;

fn flatten_group(s: &str) -> Vec<Vec<String>> {
    let s: String = s.split_whitespace().collect();
    let mut leaves: Leaves = vec![vec![]];
    let mut stack: Vec<(Leaves, Leaves)> = Vec::new();
    let mut cur = String::new();
    let push_seg = |leaves: &mut Vec<Vec<String>>, cur: &mut String| {
        if !cur.is_empty() {
            for l in leaves.iter_mut() {
                l.push(cur.clone());
            }
            cur.clear();
        }
    };
    let mut done: Vec<Vec<String>> = Vec::new();
    for c in s.chars() {
        match c {
            ':' => push_seg(&mut leaves, &mut cur),
            '{' => {
                push_seg(&mut leaves, &mut cur);
                stack.push((
                    std::mem::replace(&mut leaves, vec![vec![]]),
                    std::mem::take(&mut done),
                ));
            }
            ',' => {
                push_seg(&mut leaves, &mut cur);
                done.extend(std::mem::replace(&mut leaves, vec![vec![]]));
            }
            '}' => {
                push_seg(&mut leaves, &mut cur);
                done.extend(std::mem::take(&mut leaves));
                let (prefix, outer_done) = stack.pop().unwrap_or_default();
                let prefix = if prefix.is_empty() {
                    vec![vec![]]
                } else {
                    prefix
                };
                let mut merged = Vec::new();
                for p in &prefix {
                    for d in &done {
                        let mut m = p.clone();
                        m.extend(d.clone());
                        merged.push(m);
                    }
                }
                leaves = merged;
                done = outer_done;
            }
            c => cur.push(c),
        }
    }
    push_seg(&mut leaves, &mut cur);
    leaves.extend(done);
    leaves.retain(|l| !l.is_empty());
    leaves
}

const FACADE_SEMANTIC_TYPES: &[&[&str]] = &[
    &["pvec_facade", "Manifest"],
    &["pvec_facade", "components", "Stream"],
];

fn violation(path: &[String]) -> Option<String> {
    let root = path[0].as_str();
    if FACADE_SEMANTIC_TYPES
        .iter()
        .any(|t| t.iter().copied().eq(path.iter().map(String::as_str)))
    {
        return None;
    }
    if PHYSICAL_ROOTS.contains(&root) {
        return Some(format!("`{root}` is a physical-layout crate"));
    }
    if !ALLOWED_ROOTS.contains(&root) {
        return Some(format!("`{root}` is not on the allowed root list"));
    }
    for seg in &path[1..] {
        if PHYSICAL_SEGMENTS.contains(&seg.to_ascii_lowercase().as_str()) {
            return Some(format!("segment `{seg}` names PVec's physical layout"));
        }
    }
    None
}

fn scan(src: &str) -> Vec<String> {
    pvec_paths(src)
        .iter()
        .filter_map(|p| violation(p).map(|why| format!("{}: {why}", p.join("::"))))
        .collect()
}

fn src_files() -> Vec<PathBuf> {
    let mut files = Vec::new();
    rust_files(&root().join("src"), &mut files);
    assert!(!files.is_empty(), "found no source files under src/");
    files
}

#[test]
fn the_scanner_flags_a_physical_import() {
    for bad in [
        "use pvec_container::blocks::hot::HotBlock;",
        "use pvec_container::Header;",
        "use pvec_stream::Directory;",
        "use pvec_geometry::index::Node;",
        "use pvec_geometry::{Curve, layout::BlockHeader};",
        "let h = pvec_geometry::header::read(b);",
        "use pvec_facade::unstable::Stream;",
        "use pvec_geometry::Manifest;",
        "use pvec_facade::components::Stream::Inner;",
    ] {
        assert!(!scan(bad).is_empty(), "scanner let `{bad}` through");
    }
}

#[test]
fn the_scanner_accepts_the_semantic_surface() {
    for good in [
        "use pvec_facade::{Manifest, components::Stream};",
        "use pvec_geometry::{Curve, Point2};",
        "use pvec_geometry::{Bezier, Curve, Point2, Polyline};",
        "use pvec_numeric::{MAX_CONTROL_POINTS, MAX_DEGREE, NumericError, Policy};",
        "let c = pvec_geometry::Curve::line(a, b);",
        "use crate::pvec::provider::DwgProvider;",
        "use super::pvec::limits::Limit;",
        "// use pvec_container::Header; is only a comment",
    ] {
        assert_eq!(scan(good), Vec::<String>::new(), "scanner flagged `{good}`");
    }
}

#[test]
fn the_scanner_sees_through_brace_groups() {
    let paths = pvec_paths("use pvec_geometry::{Curve, nested::{A, B}, Point2};");
    let joined: Vec<String> = paths.iter().map(|p| p.join("::")).collect();
    for want in [
        "pvec_geometry::Curve",
        "pvec_geometry::nested::A",
        "pvec_geometry::nested::B",
        "pvec_geometry::Point2",
    ] {
        assert!(
            joined.iter().any(|j| j == want),
            "missing {want} in {joined:?}"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn no_pvec_path_under_src_is_outside_the_allowed_surface() {
    let mut bad = Vec::new();
    let mut seen = 0usize;
    for f in src_files() {
        let src = fs::read_to_string(&f).unwrap();
        seen += pvec_paths(&src).len();
        let rel = f.strip_prefix(root()).unwrap();
        for v in scan(&src) {
            if CONTAINER_FILES.iter().any(|c| rel == Path::new(c))
                && v.starts_with("pvec_container")
            {
                continue;
            }
            bad.push(format!("{}: {v}", rel.display()));
        }
    }
    assert!(
        seen > 0,
        "the scan found no PVec path at all, so it is not looking"
    );
    assert!(
        bad.is_empty(),
        "PVec paths outside the allowed semantic surface:\n{}",
        bad.join("\n")
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn only_the_semantic_crates_are_named_today() {
    let mut roots = std::collections::BTreeSet::new();
    for f in src_files() {
        for p in pvec_paths(&fs::read_to_string(&f).unwrap()) {
            if p[0] == "pvec_container" {
                let rel = f.strip_prefix(root()).unwrap();
                assert!(
                    CONTAINER_FILES.iter().any(|c| rel == Path::new(c)),
                    "`pvec_container` is named outside {CONTAINER_FILES:?}: {}",
                    rel.display()
                );
                continue;
            }
            roots.insert(p[0].clone());
        }
    }
    let roots: Vec<_> = roots.into_iter().collect();
    assert_eq!(
        roots,
        [
            "pvec_capabilities",
            "pvec_components",
            "pvec_entity",
            "pvec_facade",
            "pvec_geometry",
            "pvec_numeric"
        ]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_facade_is_named_by_the_funnel_and_the_raster_files_only() {
    let mut named_in = std::collections::BTreeSet::new();
    for f in src_files() {
        let src = fs::read_to_string(&f).unwrap();
        if pvec_paths(&src).iter().any(|p| p[0] == "pvec_facade") {
            named_in.insert(f.strip_prefix(root()).unwrap().to_path_buf());
        }
    }
    let want: std::collections::BTreeSet<PathBuf> = [
        PathBuf::from("src/pvec/components.rs"),
        PathBuf::from("src/pvec/drift.rs"),
        PathBuf::from("src/pvec/publish.rs"),
        PathBuf::from("src/pvec/regions.rs"),
        PathBuf::from("src/pvec/thumbnail.rs"),
        PathBuf::from("src/pvec/writer.rs"),
        PathBuf::from("src/pvec_convert.rs"),
        PathBuf::from("src/pvec_convert/pdf.rs"),
        PathBuf::from("src/pvec_convert/pdf_plot.rs"),
        PathBuf::from("src/raster_pvec/container.rs"),
        PathBuf::from("src/sink_pvec.rs"),
    ]
    .into();
    assert_eq!(named_in, want);
}

const WRITER_CALLS: &[&str] = &[
    "PvecWriter",
    "ContainerWriter",
    "new_indexed",
    "with_spill",
    "finish_to",
    "push_composite",
    "raster_tiles",
];

const GEOMETRY_FUNNEL: &str = "src/pvec/writer.rs";

const RASTER_WRITERS: &[&str] = &["src/raster_pvec/container.rs", "src/sink_pvec.rs"];

fn writer_calls(src: &str) -> Vec<&'static str> {
    let text = strip_comments(src);
    let chars: Vec<char> = text.chars().collect();
    WRITER_CALLS
        .iter()
        .copied()
        .filter(|name| {
            let n: Vec<char> = name.chars().collect();
            (0..chars.len().saturating_sub(n.len() - 1)).any(|i| {
                chars[i..i + n.len()] == n[..]
                    && (i == 0 || !is_ident(chars[i - 1]))
                    && chars.get(i + n.len()).is_none_or(|c| !is_ident(*c))
            })
        })
        .collect()
}

#[test]
fn the_writer_call_check_can_fail() {
    for bad in [
        "let mut w = pvec_facade::PvecWriter::new(m)?;",
        "fn f(w: &mut PvecWriter) {}",
        "let w = PvecWriter::new_indexed(m, 8, None)?;",
        "w.push_composite(id, &[], b, false)?;",
        "w.raster_tiles(id, tiles)?;",
    ] {
        assert!(!writer_calls(bad).is_empty(), "`{bad}` was not flagged");
    }
    for ok in [
        "// PvecWriter is only named in a comment",
        "let reader = pvec_facade::PvecReader::open(bytes)?;",
        "struct MyPvecWriterStats;",
    ] {
        assert!(writer_calls(ok).is_empty(), "`{ok}` was flagged");
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn no_writer_call_is_made_outside_the_funnel() {
    let mut bad = Vec::new();
    let mut in_funnel = 0;
    for f in src_files() {
        let rel = f
            .strip_prefix(root())
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        let calls = writer_calls(&fs::read_to_string(&f).unwrap());
        if rel == GEOMETRY_FUNNEL {
            in_funnel = calls.len();
        } else if !calls.is_empty()
            && !RASTER_WRITERS.contains(&rel.as_str())
            && !CONTAINER_FILES.contains(&rel.as_str())
        {
            bad.push(format!("{rel}: {}", calls.join(", ")));
        }
    }
    assert!(
        in_funnel > 0,
        "the funnel makes no writer call, so it is not the funnel"
    );
    assert!(
        bad.is_empty(),
        "PVec writer calls outside {GEOMETRY_FUNNEL}:\n{}",
        bad.join("\n")
    );
}

const FORBIDDEN_FN_NAMES: &[&str] = &[
    "evaluate",
    "eval_curve",
    "point_at",
    "tangent_at",
    "derivative",
    "curve_length",
    "arc_length",
    "de_boor",
    "basis_functions",
    "tessellate",
    "tessellation",
    "curve_to_polyline",
    "to_polyline",
    "flatten_curve",
    "flatten_spline",
    "subdivide",
    "insert_knot",
    "remove_knot",
    "refine_knots",
    "elevate_degree",
    "reparametrize",
    "reparametrise",
    "arc_to_nurbs",
    "arc_to_spline",
    "circle_to_nurbs",
];

fn fn_names(src: &str) -> Vec<String> {
    let text = strip_comments(src);
    let mut out = Vec::new();
    let mut rest = text.as_str();
    while let Some(i) = rest.find("fn ") {
        let before_ok = i == 0 || !is_ident(rest[..i].chars().last().unwrap());
        let after = &rest[i + 3..];
        if before_ok {
            let name: String = after.chars().take_while(|c| is_ident(*c)).collect();
            if !name.is_empty() {
                out.push(name);
            }
        }
        rest = after;
    }
    out
}

#[test]
fn the_forbidden_responsibility_check_can_fail() {
    for bad in [
        "pub fn tessellate(c: &Curve) -> Vec<Point2> { todo!() }",
        "fn insert_knot(k: &mut Vec<f64>, u: f64) {}",
        "pub(crate) fn point_at(c: &Curve, t: f64) {}",
    ] {
        let hit = fn_names(bad)
            .iter()
            .any(|n| FORBIDDEN_FN_NAMES.contains(&n.as_str()));
        assert!(hit, "`{bad}` was not flagged");
    }
    let ok = fn_names("fn map_line(a: P, b: P) -> Curve { Curve::line(a, b) }");
    assert!(!ok.iter().any(|n| FORBIDDEN_FN_NAMES.contains(&n.as_str())));
}

#[test]
#[cfg_attr(miri, ignore)]
fn src_pvec_implements_no_curve_evaluation_knot_insertion_or_tessellation() {
    let mut bad = Vec::new();
    let mut files = Vec::new();
    rust_files(&root().join("src/pvec"), &mut files);
    assert!(!files.is_empty());
    for f in files {
        for name in fn_names(&fs::read_to_string(&f).unwrap()) {
            if FORBIDDEN_FN_NAMES.contains(&name.as_str()) {
                bad.push(format!(
                    "{}: fn {name}",
                    f.strip_prefix(root()).unwrap().display()
                ));
            }
        }
    }
    assert!(
        bad.is_empty(),
        "NG-10 forbids these responsibilities in src/pvec/ (call PVec instead):\n{}",
        bad.join("\n")
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_pvec_dependencies_stay_semantic_and_optional() {
    let manifest = fs::read_to_string(root().join("Cargo.toml")).unwrap();
    for physical in ["pvec-stream", "pvec-codec"] {
        assert!(
            !manifest
                .lines()
                .any(|l| l.trim_start().starts_with(&format!("{physical} "))
                    || l.trim_start().starts_with(&format!("{physical}="))),
            "Cargo.toml depends on `{physical}`, a physical-layout crate"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn pvec_container_is_optional_and_named_by_its_one_file() {
    let manifest = fs::read_to_string(root().join("Cargo.toml")).unwrap();
    assert!(
        manifest
            .lines()
            .any(|l| l.starts_with("pvec-container = { workspace = true, optional = true }")),
        "pvec-container must be an optional dependency"
    );
    for file in CONTAINER_FILES {
        assert!(
            fs::read_to_string(root().join(file))
                .unwrap()
                .contains("pvec_container"),
            "{file} names nothing from pvec_container, so it is not needed"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn no_index_directory_or_straddler_type_is_defined_under_src_pvec() {
    let mut bad = Vec::new();
    for f in src_files() {
        if !f.starts_with(root().join("src/pvec")) {
            continue;
        }
        let src = strip_comments(&fs::read_to_string(&f).unwrap());
        for line in src.lines() {
            let t = line.trim_start();
            let t = t
                .strip_prefix("pub(crate) ")
                .or_else(|| t.strip_prefix("pub "))
                .unwrap_or(t);
            for kw in ["struct ", "enum ", "type ", "trait "] {
                if let Some(rest) = t.strip_prefix(kw) {
                    let name: String = rest.chars().take_while(|c| is_ident(*c)).collect();
                    let l = name.to_lowercase();
                    if ["index", "directory", "straddl", "quadtree", "rtree"]
                        .iter()
                        .any(|w| l.contains(w))
                    {
                        bad.push(format!("{}: {kw}{name}", f.display()));
                    }
                }
            }
        }
    }
    assert!(
        bad.is_empty(),
        "spatial-structure types under src/pvec:\n{}",
        bad.join("\n")
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1093_components_name_no_provider_specific_type() {
    let src = fs::read_to_string(root().join("src/pvec/components.rs")).unwrap();
    let code = strip_comments(&src);
    for banned in ["lopdf", "acadrust", "acadsharp", "dwg_acadrust"] {
        assert!(!code.contains(banned), "components.rs names `{banned}`");
    }
}
