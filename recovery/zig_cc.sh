#!/bin/sh
# Optional CC for Triton's launcher on machines without a system C compiler.
# From the repo root:
# .train/bin/python -m pip install --target outputs/recovery/latency-audit/kernels/zig --no-deps ziglang==0.13.0
# export CC="$PWD/recovery/zig_cc.sh"
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
zig=${ZIP2ZIP_ZIG:-"$root/outputs/recovery/latency-audit/kernels/zig/ziglang/zig"}
if [ ! -x "$zig" ]; then
    echo "Missing Zig compiler at $zig. Set ZIP2ZIP_ZIG to the zig executable." >&2
    exit 1
fi
exec "$zig" cc "$@"
