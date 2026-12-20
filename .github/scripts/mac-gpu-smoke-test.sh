#!/usr/bin/env bash

# SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
# SPDX-License-Identifier: GPL-3.0-only

# Checks a macOS GPU build of nam-cpu-trainer in <dir> (with libMoltenVK.dylib next to it):
#   - it doesn't link Vulkan or MoltenVK, so it starts without them
#   - without a Vulkan library, --gpu-check says so and exits 1, rather than crashing
#   - with the bundled MoltenVK, --gpu-check doesn't crash. Whether it finds a GPU (CI runners may have none) and matches
#     the CPU is only reported, as a notice.
#
# Usage: mac-gpu-smoke-test.sh <dir>

set -uo pipefail

trainer="$1/nam-cpu-trainer"

if otool -L "$trainer" | grep -i -E 'vulkan|moltenvk'; then
	echo "::error::nam-cpu-trainer links a Vulkan library, so it won't start without one"
	exit 1
fi

output=$(GPUGRAD_VULKAN_LIBRARY=/nonexistent/libvulkan.1.dylib "$trainer" --gpu-check 2>&1)
status=$?

echo "$output"

if [ $status -ne 1 ] || ! grep -q "No GPU to use: no Vulkan driver found" <<< "$output"; then
	echo "::error::Without a Vulkan library, --gpu-check should say there's no GPU and exit 1 (it exited $status)"
	exit 1
fi

output=$("$trainer" --gpu-check 2>&1)
status=$?

echo "$output"

if [ $status -gt 1 ]; then
	echo "::error::--gpu-check with the bundled MoltenVK crashed or failed unexpectedly (exit $status)"
	exit 1
fi

summary=$(grep -E "No GPU to use|The GPU failed|matches the CPU|doesn't match the CPU" <<< "$output" | head -n 1)

echo "::notice::GPU check on the runner: ${summary:-no result} (exit $status)"
