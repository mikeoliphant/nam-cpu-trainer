#!/usr/bin/env bash

# SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
# SPDX-License-Identifier: GPL-3.0-only

# Puts the licenses of MoltenVK (shipped in the macOS release as libMoltenVK.dylib) and of the libraries built into it
# in <out>/licenses, a file per component, from each project's repository. Fails if any can't be fetched, so a release
# never ships without them.
#
# Usage: moltenvk-licenses.sh <out>

set -euo pipefail

out="$1/licenses"

mkdir -p "$out"

fetch()
{
	curl --fail --silent --show-error --location -o "$out/$1.txt" "$2"
}

fetch MoltenVK https://raw.githubusercontent.com/KhronosGroup/MoltenVK/main/LICENSE
fetch SPIRV-Cross https://raw.githubusercontent.com/KhronosGroup/SPIRV-Cross/main/LICENSE
fetch SPIRV-Tools https://raw.githubusercontent.com/KhronosGroup/SPIRV-Tools/main/LICENSE
fetch SPIRV-Headers https://raw.githubusercontent.com/KhronosGroup/SPIRV-Headers/main/LICENSE
fetch cereal https://raw.githubusercontent.com/USCiLab/cereal/master/LICENSE

ls -l "$out"
