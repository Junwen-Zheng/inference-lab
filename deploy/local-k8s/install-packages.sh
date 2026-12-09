#!/bin/sh
set -eu

for attempt in 1 2 3; do
    echo "APT attempt $attempt/3: $*"
    rm -rf /var/lib/apt/lists/*
    if apt-get -o Acquire::By-Hash=force -o Acquire::Retries=2 \
        -o Acquire::http::No-Cache=true -o Acquire::http::Timeout=20 \
        -o Acquire::https::Timeout=20 --error-on=any update && \
        DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::Retries=2 \
        -o Acquire::http::Timeout=20 -o Acquire::https::Timeout=20 \
        install -y --no-install-recommends "$@"; then
        rm -rf /var/lib/apt/lists/*
        exit 0
    fi
    if [ "$attempt" -eq 3 ]; then
        echo "APT failed after three attempts; package verification remains enforced" >&2
        exit 1
    fi
    echo "APT failed; refreshing indexes before retry" >&2
    sleep "$((attempt * 5))"
done
