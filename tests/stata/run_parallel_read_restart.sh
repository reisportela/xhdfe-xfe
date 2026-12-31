#!/usr/bin/env bash
# Four sessions of parallel_read_restart_contract.do, without a difference between the two reads and with one in each
# place, must write the same results. Usage: run_parallel_read_restart.sh <package folder> <empty output folder> [stata-mp]
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
runtime="$(cd "$1" && pwd)"; mkdir -p "$2"; out="$(cd "$2" && pwd)"; stata="${3:-stata-mp}"
status=0
for hook in none select fused wide; do
  mkdir -p "$out/$hook"; cp "$here/parallel_read_restart_contract.do" "$out/$hook/contract.do"
  value="$hook"; [[ "$hook" == none ]] && value=""
  # The folder of the package can have spaces, which the command line of Stata does not keep.
  printf 'do contract.do "%s" "%s" %s\n' "$runtime" "$out/$hook.txt" "$hook" > "$out/$hook/run.do"
  (cd "$out/$hook" && XHDFE_TEST_PARALLEL_READ_DIFFERENCE="$value" "$stata" -q -e do run.do) || true
  if [[ "$(wc -l < "$out/$hook.txt" 2>/dev/null | tr -d ' ')" != 12 ]] || grep -q FAIL "$out/$hook.txt" ||
     ! cmp -s "$out/none.txt" "$out/$hook.txt"; then
    echo "FAIL $hook: see $out/$hook.txt and $out/$hook/run.log"; status=1
  fi
done
[[ $status == 0 ]] && echo "PARALLEL_READ_RESTART_PASS: 3 places, 3 commands each"
exit $status
