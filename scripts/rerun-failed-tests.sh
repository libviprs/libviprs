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
#       the steps that wrote LOG; a failed step that didn't finish with a `test result: FAILED`
#       line (a compile error, a crash part way) fails the run, because a rerun of what it
#       printed can't speak for it. A rerun only counts as passed when it ran exactly one test.
#       Both lists go to stdout and to $GITHUB_STEP_SUMMARY when it is set.
#
# Exit status: 1 for a test that failed twice or a failed step that didn't finish, 0 otherwise.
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

failed_steps=0
for o in ${STEP_OUTCOMES:-}; do
  [ "$o" = failure ] && failed_steps=$((failed_steps + 1))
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

# Every failed step has to have finished its run with a `test result: FAILED` line. One that
# didn't (a compile error, a Miri abort, a crash part way) failed for something a rerun of the
# names it printed can't speak for, so it fails the run whatever those reruns say.
finished=0
if [ -f "$log" ]; then
  finished=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | grep -c '^test result: FAILED' || true)
fi
if [ "$failed_steps" -gt "$finished" ]; then
  summary "### Rerun of failed tests" "" \
    "$failed_steps test step(s) failed but only $finished finished with a test result, so a compile error or a crash ended one. Nothing is rerun."
  exit 1
fi

if [ ${#names[@]} -eq 0 ]; then
  echo "No failed tests to rerun."
  exit 0
fi

twice=()
flaky=()
for name in "${names[@]}"; do
  echo "::group::rerun $name"
  # Passed alone means exit 0 and exactly one test run: a filter that matched nothing also exits 0.
  out=$("$@" -- --exact "$name" --test-threads=1 2>&1)
  status=$?
  printf '%s\n' "$out"
  if [ "$status" -eq 0 ] && printf '%s\n' "$out" | sed 's/\x1b\[[0-9;]*m//g' | grep -q '^test result: ok\. 1 passed'; then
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
