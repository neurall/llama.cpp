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
PLANNER_TESTS="test-planner-ppdi-fork test-pp-decide-fork test-crossover-fork test-estimate-replay-fork test-planner-replay-fork"
# Every other fork test that builds from its source alone (each quoted include is a header in src/ or tests/, followed through the headers it includes) runs when
# the commit touches its own file or one of those headers (todo hardening item 8, 2026-12-15: test-pass-fork never ran before a commit of llama-passplan-fork.h).
# Without --staged, all of them run.
standalone_deps() {   # $1: a test source; prints its header closure, or nothing when it needs more than headers (the library, a backend)
    local todo=("$1") seen=() f i
    while [ ${#todo[@]} -gt 0 ]; do
        f=${todo[0]}; todo=("${todo[@]:1}")
        case " ${seen[*]} " in *" $f "*) continue;; esac
        seen+=("$f")
        for i in $(sed -n 's/^#include "\(.*\)".*/\1/p' "$f"); do
            local h=""
            for c in "$(dirname "$f")/$i" "src/$i" "tests/$i"; do [ -f "$c" ] && { h=$(realpath --relative-to=. "$c"); break; }; done
            case "$h" in *-fork.h|tests/*.h) todo+=("$h");; *) return 0;; esac
        done
    done
    printf '%s\n' "${seen[@]}"
}
staged=$(git diff --cached --name-only 2>/dev/null)
tests=""
if [ "${1:-}" != "--staged" ] || grep -qE "$PLANNER_FILES" <<< "$staged"; then tests="$PLANNER_TESTS"; fi
for f in tests/test-*-fork.cpp; do
    t=$(basename "$f" .cpp)
    case " $PLANNER_TESTS " in *" $t "*) continue;; esac
    deps=$(standalone_deps "$f")
    [ -n "$deps" ] || continue
    if [ "${1:-}" != "--staged" ] || grep -qxFf <(printf '%s\n' "$deps") <<< "$staged"; then tests="$tests $t"; fi
done
[ -n "$tests" ] || exit 0
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
fail=0
for t in $tests; do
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
