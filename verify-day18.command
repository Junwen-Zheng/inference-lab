#!/bin/bash
set -uo pipefail
cd "$(dirname "$0")" || exit 1
export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:$PATH"

python_bin=""
for candidate in python3.12 python3.11 python3.14 python3.13 python3.10 python3; do
    if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then
        python_bin="$candidate"
        break
    fi
done

status=1
if [ -z "$python_bin" ]; then
    echo "Python 3.10+ is required. No packages have been installed."
elif [ "${1:-}" = "--verify-only" ]; then
    "$python_bin" scripts/local-inference.py verify
    status=$?
elif "$python_bin" scripts/local-inference.py prepare && "$python_bin" scripts/local-inference.py verify; then
    status=0
fi
echo
if [ "$status" -eq 0 ]; then
    echo "Verification passed. Keep the evidence ZIP printed above."
else
    echo "Verification failed. Keep the diagnostic path printed above."
fi
if [ -t 0 ]; then
    read -r -p "Press Enter to close. "
fi
exit "$status"
