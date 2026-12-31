#!/bin/sh
set -eu
cd "$(dirname "$0")"
python=${PYTHON:-python3}
do_run() {
    printf '%s\n' "$python $*"
    if [ "$dry" = no ]; then "$python" "$@"; fi
}
dry=no
mode=${1:-scores}
if [ "$mode" = --dry-run ]; then dry=yes; mode=--refit; fi
dest=results
if [ "$mode" = --refit ]; then
    dest=.cache/replay
    for s in dev test repeat; do do_run experiment.py "$s" "$dest"; done
    for s in mixture shift; do do_run followup.py "$s" "$dest"; done
    for s in velocity velocity_shift; do do_run velocity.py "$s" "$dest"; done
else
    do_run verify.py results
fi
do_run score.py "$dest"
do_run followup.py score "$dest"
do_run velocity.py score "$dest"
do_run verify.py "$dest"
do_run audit_independent.py
