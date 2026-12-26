#!/bin/bash
# Start `muse --serve` with traces and metrics going to the local throwaway OpenObserve
# (container muse-openobserve, data and credentials in ~/.cache/muse-rs/openobserve).
# Usage: tools/serve-otel.sh [muse arguments], e.g. tools/serve-otel.sh --serve 8091 --ctx 262144 --page 196608
set -e
D=$HOME/.cache/muse-rs/openobserve
. "$D/env"
export OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:5080/api/default
export OTEL_EXPORTER_OTLP_HEADERS="Authorization=Basic%20$(printf '%s:%s' "$ZO_ROOT_USER_EMAIL" "$ZO_ROOT_USER_PASSWORD" | base64 -w0)"
unset ZO_ROOT_USER_EMAIL ZO_ROOT_USER_PASSWORD
exec "$(dirname "$0")/../target/release/muse" "$@"
