#!/usr/bin/env bash
# Rust half of the mutation gate (RFC 0004, appendix C).
#
# Usage:
#   scripts/gate_mutants.sh --rust --out DIR --stamp-id ID
#   scripts/gate_mutants.sh --rust --out DIR --from-results DIR
#
# Runs cargo-mutants on lob-core and then lob-feed with the pinned settings, retries
# each unlisted timeout once, alone, and checks the results against the lists and the
# baseline manifest in ci/mutants. DIR must be outside the worktree, and new or empty.
# The report is DIR/gate-rust-report.json.
#
# --from-results checks existing results again, for diagnosis only: the report says
# "replay" and proves nothing about the current source.
#
# The Python half does not exist yet, so --rust is required.
#
# Exit codes: 0 pass, 1 gate failed, 2 setup or report error.
set -euo pipefail

finished=0
report=""
child=""
launching=""

die() {
  echo "gate_mutants: $*" >&2
  exit 2
}

# Everything that runs for long gets its own session. The tool puts its own children
# into further process groups, but they stay in the session, so none is missed. Zombies
# do not count, since nobody may ever collect them. An error of pgrep counts as alive.
session_alive() {
  local status=0
  pgrep -r D,R,S,T,t,I -s "$1" > /dev/null || status=$?
  [ "$status" != 1 ]
}

# wait_session LEADER TENTHS: whether the session ends within that many tenths of a second.
wait_session() {
  local i
  for ((i = 0; i < $2; i++)); do
    session_alive "$1" || return 0
    sleep 0.1
  done
  ! session_alive "$1"
}

# Kills what is left of a session; fails if something is still there after 5 seconds.
kill_session() {
  local i
  for ((i = 0; i < 50; i++)); do
    session_alive "$1" || return 0
    pkill -KILL -s "$1" || true
    sleep 0.1
  done
  ! session_alive "$1"
}

stop_child() {
  local leader="${child:-${launching:+${!:-}}}"
  [ -n "$leader" ] || return 0
  # The session may not exist yet if the child was only just started.
  pkill -TERM -s "$leader" || kill -TERM "$leader" 2> /dev/null || true
  wait_session "$leader" 50 || true
  kill -KILL "$leader" 2> /dev/null || true
  if kill_session "$leader"; then
    wait "$leader" 2> /dev/null || true
  else
    echo "gate_mutants: some processes of session $leader could not be stopped" >&2
  fi
  child=""
}

drop_report() {
  if [ -n "$report" ]; then rm -f -- "$report" "$report".*.tmp; fi
}

# Any way out other than a verdict is a setup error and leaves no report.
on_exit() {
  local code=$?
  trap - EXIT
  trap '' INT TERM HUP
  if [ "$finished" = 0 ]; then
    stop_child
    drop_report || true
    [ "$code" = 2 ] || echo "gate_mutants: stopped unexpectedly with status $code" >&2
    exit 2
  fi
  exit "$code"
}

on_signal() {
  trap '' INT TERM HUP
  finished=0
  echo "gate_mutants: interrupted by SIG$1" >&2
  exit 2
}
trap on_exit EXIT
trap 'on_signal INT' INT
trap 'on_signal TERM' TERM
trap 'on_signal HUP' HUP

# run LOG ERRORS COMMAND...: runs the command in its own session, sends its output and its
# errors to these files, and sets rc. Empty names keep both. Returns once no process of
# the session is left.
run() {
  local log="$1" errors="$2"
  shift 2
  launching=1
  if [ -z "$log" ]; then
    setsid "$@" &
  elif [ "$log" = "$errors" ]; then
    setsid "$@" > "$log" 2>&1 &
  else
    setsid "$@" > "$log" 2> "$errors" &
  fi
  child=$!
  launching=""
  rc=0
  wait "$child" || rc=$?
  if ! wait_session "$child" 10; then
    echo "gate_mutants: note: killing processes that were left running, see $out/leftovers.log" >&2
    { echo "left by: $*"; pgrep -a -s "$child" || true; } >> "$out/leftovers.log"
    kill_session "$child" || die "processes left by $1 could not be stopped"
  fi
  child=""
}

rust=0
python=0
out=""
stamp_id=""
from_results=""

usage() {
  sed -n '2,/^set /{/^set /d;s/^# \{0,1\}//;p}' "${BASH_SOURCE[0]}"
}

# The first problem with the arguments. It is reported once an old report in --out is gone.
problem=""
complain() { problem="${problem:-$*}"; }

# take VARIABLE OPTION [VALUE]: stores the value, which must not be missing, empty or
# another option.
take() {
  if [ $# -lt 3 ] || [[ "$3" == --* ]]; then
    complain "$2 needs a value"
    return
  fi
  shifts=2
  if [ -z "${3//[[:space:]]/}" ]; then
    complain "$2 needs a value"
  else
    printf -v "$1" '%s' "$3"
  fi
}

while [ $# -gt 0 ]; do
  shifts=1
  case "$1" in
    --rust) rust=1 ;;
    --python) python=1 ;;
    --out) take out "${@:1:2}" ;;
    --stamp-id) take stamp_id "${@:1:2}" ;;
    --from-results) take from_results "${@:1:2}" ;;
    --expected-core-sha256 | --staging-manifest)
      complain "$1 belongs to the Python half, which is not implemented"
      take ignored "${@:1:2}"
      ;;
    -h | --help) usage; finished=1; exit 0 ;;
    *) complain "unknown argument: $1" ;;
  esac
  shift "$shifts"
done

if [ "$python" = 1 ] || [ "$rust" = 0 ]; then
  complain "the Python half is not implemented; only a run with --rust alone is possible"
fi
[ -n "$out" ] || complain "--out DIR is required; DIR must be outside the worktree"
if [ -z "$from_results" ] && [ -z "$stamp_id" ]; then
  complain "a live run needs --stamp-id with the id of the build stamp"
fi
if [ -n "$stamp_id" ] && ! [[ "$stamp_id" =~ ^[0-9a-f]{64}$ ]]; then
  complain "--stamp-id must be the 64-hex id of the build stamp: $stamp_id"
fi
if [ -n "$from_results" ] && [ -n "$stamp_id" ]; then
  complain "--from-results is a replay for diagnosis and cannot carry a --stamp-id"
fi

# Pinned settings. Whatever else could configure cargo, rustc or the tool is cleared.
export PATH=/usr/bin:/bin
while IFS= read -r name; do
  case "$name" in
    CARGO_HOME | RUSTUP_HOME) ;;
    CARGO | CARGO_* | RUSTC | RUSTC_* | RUSTFLAGS | RUSTDOC* | RUST_* | RUSTUP_* | PROPTEST_*) unset "$name" ;;
  esac
done < <(compgen -e)
export CARGO_RESOLVER_INCOMPATIBLE_RUST_VERSIONS=fallback

# First of all, no old report may survive in a directory that can be used for output,
# whatever goes wrong afterwards. Paths are compared before anything is touched.
here="$(realpath -- "$(dirname -- "${BASH_SOURCE[0]}")/..")"
mode=live
fresh=1
if [ -n "$out" ]; then
  out="$(realpath -m -- "$out")"
  case "$out/" in
    "$here"/*) die "--out must be outside the worktree: $out" ;;
  esac
  case "$out/" in
    /tmp/* | /var/tmp/* | /dev/shm/*)
      die "--out must not be under /tmp, /var/tmp or /dev/shm: $out" ;;
  esac
  results="$out"
  if [ -n "$from_results" ]; then
    mode=replay
    results="$(realpath -m -- "$from_results")"
    [ "$results" != "$out" ] || die "--out must not be the results that are replayed"
  fi
  if [ -e "$out" ]; then
    entries="$(ls -A -- "$out")" && [ -d "$out" ] && [ -z "$entries" ] || fresh=0
  fi
  report="$out/gate-rust-report.json"
  drop_report
fi

[ -z "$problem" ] || die "$problem"
[ "$fresh" = 1 ] || die "$out is not an empty directory; nothing is reused, choose a fresh --out"
[ -d "$results" ] || [ "$mode" = live ] || die "no such directory: $results"
for tool in setsid pgrep pkill awk od sha256sum python3 cargo rustc; do
  command -v "$tool" > /dev/null || die "$tool is missing from $PATH"
done
rustc_version="$(rustc --version | awk '{print $2}')"
[ "$rustc_version" = 1.85.1 ] || die "rustc 1.85.1 required, found $rustc_version"
mutants_version="$(cargo mutants --version | awk '{print $2}')"
[ "$mutants_version" = 27.1.0 ] || die "cargo-mutants 27.1.0 required, found $mutants_version"

ulimit -v 4194304
mkdir -p -- "$out"
mkdir -- "$out/scratch" "$out/tree"
export TMPDIR="$out/scratch"
cd -- "$here"
if [ -n "$stamp_id" ]; then echo "gate_mutants: stamp id: $stamp_id"; fi

# The checker accepts live mode only from the process that wrote this marker, with the
# token. Results must be newer than the marker.
token=""
if [ "$mode" = live ]; then
  token="$(od -An -N16 -tx1 /dev/urandom | tr -d ' \n')"
  printf '{"runner_pid": %d, "started_at": %d, "token_sha256": "%s"}\n' \
    "$$" "$(date +%s)" "$(printf '%s' "$token" | sha256sum | awk '{print $1}')" > "$out/live-run.json"
fi

# describe NAME COMMAND...: keeps what the command prints about the current source as
# tree/NAME.json, and its messages beside it.
describe() {
  local file="$out/tree/$1"
  shift
  run "$file.json" "$file.log" "$@"
  if [ "$rc" != 0 ]; then
    cat -- "$file.log" >&2
    die "$* failed with status $rc"
  fi
}

# The targets, and what the tool finds in them, independently of any run.
describe metadata cargo metadata --no-deps --offline --format-version 1
for crate in lob-core lob-feed; do
  describe "$crate.tree" cargo mutants --no-config -p "$crate" --list --json
done

# check STAGE [FILE]: runs one stage of the checker. If it does not pass, that is the
# verdict. A verdict has a status of its own, since Python also exits with 1 if it breaks.
check() {
  local log="${2:-}"
  local args=("$1" --mode "$mode" --repo "$here" --results "$results" --tree-lists "$out/tree" --out "$out")
  if [ -n "$stamp_id" ]; then args+=(--stamp-id "$stamp_id"); fi
  GATE_RUN_TOKEN="$token" run "$log" "${log:+$log.log}" \
    python3 "$here/scripts/gate_mutants_rust.py" "${args[@]}"
  [ "$rc" != 0 ] || return 0
  if [ -n "$log" ]; then cat -- "$log" "$log.log" >&2; fi
  case "$rc" in
    2 | 10)
      [ -s "$report" ] || die "the checker stopped without a report"
      finished=1
      if [ "$rc" = 10 ]; then exit 1; fi
      exit 2
      ;;
    *) die "the checker stopped with status $rc" ;;
  esac
}

# mutate DIR JOBS OPTIONS...: runs the tool, keeping its log and exit beside DIR.
mutate() {
  local dir="$1" jobs="$2"
  shift 2
  run "$dir.log" "$dir.log" cargo mutants --no-config --jobs "$jobs" --timeout 120 -o "$dir" "$@"
  echo "$rc" > "$dir.exit"
  case "$rc" in
    0 | 2 | 3) ;;
    4) die "the unmutated baseline failed, see $dir.log" ;;
    *) die "cargo-mutants failed with status $rc, see $dir.log" ;;
  esac
}

if [ "$mode" = live ]; then
  # Finds stale lists now instead of after the long part.
  check preflight
  for crate in lob-core lob-feed; do
    echo "gate_mutants: running cargo-mutants -p $crate"
    mutate "$out/$crate" 3 -p "$crate"
  done

  # A timeout may come from load, so each one that is not listed gets a second try, alone.
  check plan "$out/retries.plan"
  mkdir -- "$out/retries"
  while IFS=$'\t' read -r -u 3 crate index shard name; do
    echo "gate_mutants: retrying a timeout of $crate: $name"
    mutate "$out/retries/$crate-$index" 1 -p "$crate" --re "$name" --shard "$shard" --sharding round-robin
  done 3< "$out/retries.plan"
fi

check check
[ -s "$report" ] || die "the checker left no report"
finished=1
exit 0
