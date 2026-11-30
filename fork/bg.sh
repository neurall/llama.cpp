#!/bin/bash
# bg.sh LOG CMD...: runs CMD with its output in LOG and exits with CMD's own code; on failure prints FAILED rc=N and the log's last lines
# (a "cmd; echo; tail" wrapper exited 0 and hid "build: NAME is needed", user 2026-11-30: "fix wrapper so errors are not silenced")
log=$1; shift
"$@" > "$log" 2>&1
rc=$?
tr '\r' '\n' < "$log" | sed 's/\x1b\[[0-9;]*[a-zA-Z]//g' | grep -av '^\s*$' | tail -4 | cut -c1-200
[ $rc -ne 0 ] && echo "FAILED rc=$rc: $*"
exit $rc
