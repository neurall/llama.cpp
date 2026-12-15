#!/bin/bash
# Fork: the planner gate (user 2026-12-15: "on every change to planner or estimators rerun unittest prior commit"). Builds and runs every CPU-only planner
# test straight from its source (a few seconds each, one core, lowest priority, no cmake tree needed) and fails on any failure:
#   test-planner-ppdi-fork      the live pp_decide and estimators on the PPDI records of every known model (tests/planner-ppdi, tools/planner_fixtures.py)
#   test-pp-decide-fork         pp_decide on synthetic machines
#   test-crossover-fork         the crossover picks in closed loop, the split trial (X1-X5)
#   test-estimate-replay-fork   the estimators' parser and built-in cases
#   test-planner-replay-fork    the replay gate of 2026-11-07 (built-in GLM 12k medians)
# Usage: scripts/planner-gate-fork.sh [--staged]   (--staged: only when the staged change touches the planner or the estimators; the pre-commit hook)
set -u
cd "$(git rev-parse --show-toplevel)" || exit 1
PLANNER_FILES='^src/(llama-estimate-fork\.h|llama-ppreplay-fork\.h|llama-splitplan-fork\.h|llama-rls-fork\.h|llama-moecache-fork\.cpp|llama-dsplit-fork\.(cpp|h)|llama-moestate-fork\.cpp)$|^tests/(test-planner-ppdi-fork|test-pp-decide-fork|test-crossover-fork|test-estimate-replay-fork|test-planner-replay-fork)\.cpp$|^tests/planner-ppdi/'
if [ "${1:-}" = "--staged" ]; then
    git diff --cached --name-only | grep -qE "$PLANNER_FILES" || exit 0
fi
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
fail=0
for t in test-planner-ppdi-fork test-pp-decide-fork test-crossover-fork test-estimate-replay-fork test-planner-replay-fork; do
    [ -f tests/$t.cpp ] || continue
    if ! nice -n 19 g++ -std=c++17 -O1 -Iinclude -Iggml/include -Isrc tests/$t.cpp -o "$out/$t" 2> "$out/$t.err"; then
        echo "planner gate: $t does not compile:"; head -20 "$out/$t.err"; fail=1; continue
    fi
    if "$out/$t" > "$out/$t.log" 2>&1; then
        echo "planner gate: $t passed"
    else
        echo "planner gate: $t FAILED:"; grep -E "FAIL|failed|planner replay|^[A-Za-z].* [0-9]+ +[0-9]+ +[0-9]+ +[0-9]+ " "$out/$t.log" | tail -40; fail=1
    fi
done
[ $fail -eq 0 ] || echo "planner gate: the commit is refused (a planner or estimator change made a test fail; fix it, or refresh a fixture from a new rotation run)"
exit $fail
