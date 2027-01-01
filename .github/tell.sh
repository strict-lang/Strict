#!/bin/sh
# sh .github/tell.sh <title> <log>: prints a red log without its passed tests and puts the end of it into the message of the run,
# which everybody can read without signing in
grep -vE "^(Test passed|All tests passed|Line |Value )" "$2" >"$2.told"
cat "$2.told"
[ -z "$GITHUB_ACTIONS" ] || printf '::error title=%s::%s\n' "$1" "$(tail -n 40 "$2.told" | cut -c1-400 | sed 's/%/%25/g' | tr -d '\r' | awk '{printf "%s%%0A", $0}')"
rm -f "$2.told"
