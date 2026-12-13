const ENGINE: &str = include_str!("../src/engine.rs");
const SINK: &str = include_str!("../src/sink.rs");

fn defs(needle: &str) -> usize {
    ENGINE.matches(needle).count() + SINK.matches(needle).count()
}

#[test]
fn one_civil_calendar_conversion() {
    assert_eq!(defs("fn secs_to_ymd_hms"), 1);
}

#[test]
fn one_now_rfc3339() {
    assert_eq!(defs("fn now_rfc3339"), 1);
}
