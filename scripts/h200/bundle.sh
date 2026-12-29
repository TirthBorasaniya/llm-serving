#!/bin/bash
# Makes the archive for a job on the cluster: the check program for Linux, the job, and the list of its packages.
#
#   scripts/h200/bundle.sh <folder for the archive>
#
# The program knows the commit it was built from and writes it into the report, so everything has to be committed.
set -euo pipefail

to=$(cd "${1:?name a folder for the archive}" && pwd)
cd "$(dirname "$0")/../.."
[ -z "$(git status --porcelain)" ] || { echo "commit everything first" >&2; exit 1; }
name=llm-serving-$(git rev-parse --short=7 HEAD)
work=$(mktemp -d "${TMPDIR:-/tmp}/bundle.XXXXXX")
mkdir -p "$work/$name/bin" "$work/$name/scripts/h200"
CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -trimpath -ldflags="-s -w" -o "$work/$name/bin/cutcheck" ./cmd/cutcheck
cp -R scripts/h200/run.sh scripts/h200/server "$work/$name/scripts/h200"
cp LICENSE "$work/$name"
# Other systems warn about what macOS adds to files.
options=()
[ "$(uname)" != Darwin ] || options=(--no-xattrs --no-mac-metadata)
tar czf "$to/$name.tar.gz" ${options[@]+"${options[@]}"} -C "$work" "$name"
echo "$to/$name.tar.gz"
