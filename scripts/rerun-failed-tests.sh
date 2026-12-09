#!/usr/bin/env bash
# scripts/rerun-failed-tests.sh: the sequential rerun at the end of a release pull request's Merge Gate (#1817).
#
#   rerun-failed-tests.sh tee <script>
#       A step shell (shell: scripts/rerun-failed-tests.sh tee {0}). Runs the step's script exactly as bash -e would and
#       copies its output to $RERUN_LOG, so the step's own run: line stays as it is.
#   rerun-failed-tests.sh run <outcome> <log> -- <cargo command...>
#       Does nothing unless <outcome> is "failure". Otherwise reads the failed test names out of <log> (libtest's
#       "test <name> ... FAILED" lines) and reruns each one alone: <command> -- --exact <name> --test-threads=1.
#
#       failed twice            FAILED TWICE (real)        the run fails
#       passed on its own       FLAKY (load-suspect)       listed by name, the run does not fail
#       the rerun ran no test   NOT CLEARED                the run fails (a doc test, a renamed test)
#
# A failed step with no test name in its log (a compile error, a crash, a timeout) fails too: there is nothing to rerun.
# More than RERUN_MAX (default 100) failures is a broken run rather than load, and is not rerun. The whole suite is never rerun.
# Same vocabulary as xldatagrid-tests' scripts/e2e-two-pass.mjs.
set -uo pipefail

if [ "${1:-}" = tee ]; then
  : "${RERUN_LOG:?RERUN_LOG names the file the step output is copied to}"
  bash -eo pipefail "$2" 2>&1 | tee -a "$RERUN_LOG"
  exit "${PIPESTATUS[0]}"
fi

[ "${1:-}" = run ] && [ $# -ge 5 ] && [ "$4" = -- ] || { echo "usage: rerun-failed-tests.sh run <outcome> <log> -- <command...>" >&2; exit 2; }
outcome=$2 log=$3
shift 4
if [ "$outcome" != failure ]; then echo "rerun: the step did not fail ($outcome), nothing to rerun"; exit 0; fi

max=${RERUN_MAX:-100}
names=$(sed $'s/\x1b\\[[0-9;]*m//g' "$log" 2>/dev/null | sed -n 's/^test \(.*\) \.\.\. FAILED$/\1/p' | sed 's/ - should panic$//' | sort -u)
if [ -z "$names" ]; then
  echo "rerun: the step failed but its log has no failed test name (a compile error, a crash or a timeout), so there is nothing to rerun"
  exit 1
fi
count=$(printf '%s\n' "$names" | wc -l | tr -d ' ')
if [ "$count" -gt "$max" ]; then
  echo "rerun: $count tests failed, more than $max: that is a broken run, not load, and it is not rerun"
  exit 1
fi

flaky=() real=() open=()
while IFS= read -r name; do
  echo "rerun: $name"
  out=$("$@" -- --exact "$name" --test-threads=1 2>&1); rc=$?
  printf '%s\n' "$out" | tail -n 5
  if [ $rc -eq 0 ] && printf '%s' "$out" | grep -q 'test result: ok\. [1-9][0-9]* passed'; then flaky+=("$name")
  elif [ $rc -eq 0 ]; then open+=("$name")
  else real+=("$name"); fi
done <<< "$names"

{
  echo "## Sequential rerun of $count failed test(s)"
  for n in ${flaky[@]+"${flaky[@]}"}; do echo "FLAKY (load-suspect): $n"; done
  for n in ${open[@]+"${open[@]}"}; do echo "NOT CLEARED (the rerun ran no test): $n"; done
  for n in ${real[@]+"${real[@]}"}; do echo "FAILED TWICE (real): $n"; done
} | tee -a "${GITHUB_STEP_SUMMARY:-/dev/null}"
[ ${#real[@]} -eq 0 ] && [ ${#open[@]} -eq 0 ]
