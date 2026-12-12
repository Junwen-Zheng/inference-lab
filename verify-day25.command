#!/bin/bash
set -uo pipefail
cd "$(dirname "$0")" || exit 1
export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:$PATH"
export PYTHONDONTWRITEBYTECODE=1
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
    "$python_bin" scripts/local-offered-study.py run "$@"
    status=$?
fi
echo
if [ "$status" -eq 0 ]; then
    echo "Day 25 passed. Send the evidence ZIP printed above for review."
else
    echo "Day 25 stopped. Send the diagnostic ZIP printed above."
fi
if [ -t 0 ]; then
    read -r -p "Press Enter to close. "
fi
exit "$status"
