use std::path::PathBuf;
use std::process::Command;

use acadrust::shx::ShxFont;

const JHF: &str = "    1  1JZ\n    8  9MWOMOV RUMUV ROQUQ\n";

fn convert(tag: &str, extra: &[&str]) -> (bool, PathBuf) {
    let dir = std::env::temp_dir().join(format!("jhf2shx-space-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("in.jhf");
    std::fs::write(&input, JHF).unwrap();
    let output = dir.join("out.shx");
    let ok = Command::new(env!("CARGO_BIN_EXE_jhf2shx"))
        .arg(&input)
        .arg(&output)
        .arg("test")
        .args(extra)
        .status()
        .unwrap()
        .success();
    (ok, output)
}

fn advance(path: &PathBuf, code: u32) -> [f64; 2] {
    ShxFont::parse(&std::fs::read(path).unwrap()).unwrap().strokes(code, false).unwrap().end
}

#[test]
fn the_space_keeps_the_hershey_advance_by_default() {
    let (ok, out) = convert("default", &[]);
    assert!(ok);
    assert_eq!(advance(&out, 32), [16.0, 0.0]);
}

#[test]
fn a_widened_space_advances_by_the_units_given_and_nothing_else_moves() {
    let (ok, out) = convert("wide", &["--space=21"]);
    assert!(ok);
    assert_eq!(advance(&out, 32), [21.0, 0.0]);
    assert_eq!(advance(&out, 33), [10.0, 0.0]);
}

#[test]
fn a_space_that_is_not_a_number_is_refused() {
    assert!(!convert("bad", &["--space=wide"]).0);
}
