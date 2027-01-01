#!/bin/sh
# sh .github/tell.sh <title> <log>: prints a red log without its passed tests and puts its failed tests and its end into the
# message of the run, which everybody can read without signing in
grep -vE "^(Test passed|All tests passed|Line |Value )" "$2" >"$2.told"
cat "$2.told"
told() {
	grep -E "^(Test failed|Test too slow|Error: )" "$2.told" | head -n 30 | cut -c1-250
	echo "the end of the log:"
	tail -n 25 "$2.told" | cut -c1-250
}
[ -z "$GITHUB_ACTIONS" ] || printf '::error title=%s::%s\n' "$1" "$(told "$@" | sed 's/%/%25/g' | tr -d '\r' | awk '{printf "%s%%0A", $0}')"
rm -f "$2.told"
