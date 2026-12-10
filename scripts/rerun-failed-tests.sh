#!/usr/bin/env bash
#
# rerun-failed-tests.sh: the last step of the Merge Gate's Miri and Loom jobs on a pull request
# into `release` (issue #1817).
#
# A red test on a busy runner can mean the test is broken or that it lost a race on a loaded
# machine, and one run can't tell the two apart. So on release PRs the test steps carry on past a
# failure, and this reruns each test that failed, alone and single-threaded. A test that fails
# again is real and fails the job. One that passes on its own is listed as flaky or load-suspect in
# the job summary and does not. It never reruns the whole suite.
#
# Two forms:
#
#   rerun-failed-tests.sh --capture LOG SCRIPT
#       The `shell:` of a test step. Runs the step's script the way GitHub runs `shell: bash`
#       (`-eo pipefail`), tees its output onto LOG and exits with the step's own status, so the
#       `run:` line stays exactly the command `tests/miri_invocation_parity.rs` holds against
#       the Makefile.
#
#   rerun-failed-tests.sh LOG CARGO-COMMAND...
#       Reads the `test <name> ... FAILED` lines out of LOG and reruns each one as
#       `CARGO-COMMAND -- --exact <name> --test-threads=1`. STEP_OUTCOMES holds the outcomes of
#       the steps that wrote LOG; a failed step with no test name to rerun (a compile error, a
#       crash) fails the run, because there is nothing to retry. Both lists go to stdout and to
#       $GITHUB_STEP_SUMMARY when it is set.
#
# Exit status: 1 for a test that failed twice or a failed step with no test name, 0 otherwise.
# A missing LOG with no failed step is a clean run (`tools/local-ci.py` doesn't use `shell:`,
# so it never writes one).

set -uo pipefail

if [ "${1:-}" = --capture ]; then
  [ $# -eq 3 ] || { echo "usage: $0 --capture LOG SCRIPT" >&2; exit 2; }
  mkdir -p "$(dirname "$2")"
  bash --noprofile --norc -eo pipefail "$3" 2>&1 | tee -a "$2"
  exit "${PIPESTATUS[0]}"
fi

[ $# -ge 2 ] || { echo "usage: $0 LOG CARGO-COMMAND..." >&2; exit 2; }
log=$1
shift

step_failed=0
for o in ${STEP_OUTCOMES:-}; do
  [ "$o" = failure ] && step_failed=1
done

names=()
if [ -f "$log" ]; then
  # Colour codes off, then the name between `test ` and ` ... FAILED`, without a
  # ` - should panic` tail. Each name once, in the order it failed.
  while IFS= read -r name; do
    names+=("$name")
  done < <(sed 's/\x1b\[[0-9;]*m//g' "$log" \
    | sed -n 's/^test \(.*\) \.\.\. FAILED$/\1/p' \
    | sed 's/ - should panic.*$//' \
    | awk '!seen[$0]++')
fi

summary() {
  printf '%s\n' "$@"
  if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then printf '%s\n' "$@" >> "$GITHUB_STEP_SUMMARY"; fi
}

if [ ${#names[@]} -eq 0 ]; then
  if [ "$step_failed" = 1 ]; then
    summary "### Rerun of failed tests" "" \
      "A test step failed but its log names no failed test (a compile error or a crash), so there is nothing to rerun."
    exit 1
  fi
  echo "No failed tests to rerun."
  exit 0
fi

twice=()
flaky=()
for name in "${names[@]}"; do
  echo "::group::rerun $name"
  if "$@" -- --exact "$name" --test-threads=1; then
    flaky+=("$name")
  else
    twice+=("$name")
  fi
  echo "::endgroup::"
done

list() {
  if [ $# -eq 0 ]; then echo "- none"; else printf -- '- `%s`\n' "$@"; fi
}
summary "### Rerun of failed tests" "" \
  "Failed twice (real, fails the job):" "$(list "${twice[@]}")" "" \
  "Passed alone (flaky or load-suspect, does not fail the job):" "$(list "${flaky[@]}")"

[ ${#twice[@]} -eq 0 ]
