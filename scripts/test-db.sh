#!/usr/bin/env bash
# Starts a throwaway Postgres for the tests (port 54329) and prints nothing on success.
# Uses TEST_DATABASE_URL instead when it is set. "stop" shuts it down.
set -euo pipefail
[ -n "${TEST_DATABASE_URL:-}" ] && exit 0
DIR=${TEST_DB_DIR:-/tmp/automation-test-db}; PORT=54329
BIN=$(ls -d /usr/lib/postgresql/*/bin 2>/dev/null | sort -V | tail -1 || true); [ -n "$BIN" ] && export PATH="$BIN:$PATH"
command -v initdb >/dev/null || { echo "Postgres is not installed. Set TEST_DATABASE_URL to an empty test database." >&2; exit 1; }
as() { if [ "$(id -u)" = 0 ]; then su postgres -c "PATH=$PATH $*"; else bash -c "$*"; fi; }
if [ "${1:-start}" = stop ]; then as "pg_ctl -D $DIR -m immediate stop" >/dev/null 2>&1 || true; rm -rf "$DIR"; exit 0; fi
if ! pg_isready -q -h 127.0.0.1 -p $PORT; then
  rm -rf "$DIR"; mkdir -p "$DIR"; [ "$(id -u)" = 0 ] && chown postgres "$DIR"
  as "initdb -D $DIR -U postgres -A trust -E UTF8" >/dev/null
  as "pg_ctl -D $DIR -w -o '-p $PORT -c listen_addresses=127.0.0.1 -c unix_socket_directories=/tmp' -l $DIR/log start" >/dev/null
fi
