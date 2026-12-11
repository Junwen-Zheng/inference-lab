#!/bin/bash
set -uo pipefail
cd "$(dirname "$0")" || exit 1
export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:$PATH"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python_bin=""
for candidate in python3.12 python3.11 python3.14 python3.13 python3.10 python3; do
    if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then
        python_bin="$candidate"
        break
    fi
done
status=1
if [ -z "$python_bin" ]; then
    echo "Python 3.10+ is required."
else
    output="results/day21-report-$(date -u +%Y%m%dT%H%M%SZ)-$$"
    "$python_bin" -m inference_lab.study_report docs/evidence/day20-metal-study --output-dir "$output" "$@"
    status=$?
fi
echo
if [ "$status" -eq 0 ]; then
    echo "Day 21 passed. Open the report.html path printed above. No benchmark was rerun."
else
    echo "Day 21 stopped. Send the error printed above."
fi
if [ -t 0 ]; then
    read -r -p "Press Enter to close. "
fi
exit "$status"
