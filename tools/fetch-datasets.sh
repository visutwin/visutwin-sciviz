#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 Arnis Lektauers
#
# Fetches the sample volumes the examples read, none of which are in this repository:
#
#   boron.dat/.raw                 visutwin-boron
#   Isabel-{Cloud,Precip,Upwind}.pvm   visutwin-isabel, visutwin-multimodal-visual-demo
#
# They come from Inviwo's data folder (https://github.com/inviwo/inviwo, data/volumes), under the
# terms stated there; the Isabel volumes derive from the IEEE Visualization 2004 Contest data
# (courtesy of NCAR and the U.S. National Science Foundation). Only that folder is downloaded,
# into data/volumes, where the examples look when run from the repository root
# (viz/loaders/dataPaths.h); data/volumes is ignored by git.
#
# The FlyWire example's data is made by tools/flywire/ instead: see data/flywire/README.md.
#
#   tools/fetch-datasets.sh [destination]      (default: <repository>/data/volumes)
#
# VISUTWIN_INVIWO_REPOSITORY names another clone of Inviwo to take them from (a local mirror).
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
destination="${1:-$root/data/volumes}"
files=(boron.dat boron.raw Isabel-Cloud.pvm Isabel-Precip.pvm Isabel-Upwind.pvm)

checkout="$(mktemp -d)"
trap 'rm -rf "$checkout"' EXIT

git clone --quiet --depth 1 --filter=blob:none --sparse "${VISUTWIN_INVIWO_REPOSITORY:-https://github.com/inviwo/inviwo.git}" "$checkout"
git -C "$checkout" sparse-checkout set --no-cone /data/volumes/README.md "${files[@]/#//data/volumes/}"

mkdir -p "$destination"
for file in "${files[@]}" README.md; do
    if [[ -f "$checkout/data/volumes/$file" ]]; then
        cp "$checkout/data/volumes/$file" "$destination/$file"
        echo "fetched $file"
    else
        echo "missing upstream: data/volumes/$file" >&2
    fi
done
echo "Sample volumes are in $destination"
