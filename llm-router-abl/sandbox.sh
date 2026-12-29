#!/usr/bin/env bash
# Run a command with no access to the host network, home directory, or services.
# usage: sandbox.sh <rw-dir> <workdir> <cmd...>
set -euo pipefail
RW="$1"; WD="$2"; shift 2
CACHE="${ABL_STATE:-$HOME/.cache/abl-llm-router}/gocache"
mkdir -p "$CACHE"
args=(--ro-bind /usr /usr --ro-bind /etc /etc --proc /proc --dev /dev --tmpfs /tmp --tmpfs /home --tmpfs /run
  --unshare-all --die-with-parent --new-session --clearenv
  --bind "$CACHE" /gocache --bind "$RW" "$RW"
  --setenv PATH /usr/bin:/bin --setenv HOME /tmp --setenv GOCACHE /gocache --setenv GOPATH /tmp/gopath
  --setenv GOPROXY off --setenv GOTOOLCHAIN local --setenv GOFLAGS -buildvcs=false)
for d in /bin /sbin /lib /lib64; do
  if [ -L "$d" ]; then args+=(--symlink "$(readlink "$d")" "$d"); elif [ -d "$d" ]; then args+=(--ro-bind "$d" "$d"); fi
done
exec bwrap "${args[@]}" --chdir "$WD" "$@"
