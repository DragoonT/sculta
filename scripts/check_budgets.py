#!/usr/bin/env python3
"""Check Sculta binary-size and MCP tool-list schema budgets (#191).

Runs cleanly with Python stdlib only (optional `tiktoken` if installed).
Exits non-zero if any checked artifact exceeds its configured ceiling.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

# Current re-baselined regression ceilings (see CONTRIBUTING.md & #191).
DEFAULT_MAX_NATIVE_BYTES = 6_800_000   # ~6.5 MiB Linux x86_64 release binary (baseline 6.10 MB on 0.4.8-dev)
DEFAULT_MAX_WASM_BYTES = 3_200_000     # ~3.05 MiB optimized wasm bundle
DEFAULT_MAX_MCP_TOOLS = 4
DEFAULT_MAX_MCP_SCHEMA_BYTES = 4_200   # compact JSON of `tools` array (baseline 3,767 B / ~1,241 o200k tokens)


def check_file_size(label: str, path: Path, max_bytes: int) -> bool:
    if not path.is_file():
        print(f"ERR: {label} not found at {path}", file=sys.stderr)
        return False
    size = path.stat().st_size
    status = "OK" if size <= max_bytes else "FAIL"
    print(f"{status}: {label}: {size:,} B (limit {max_bytes:,} B)")
    return size <= max_bytes


def check_mcp_tools(mcp_bin: Path, max_bytes: int) -> bool:
    if not mcp_bin.is_file():
        print(f"ERR: sculta-mcp binary not found at {mcp_bin}", file=sys.stderr)
        return False
    req = (
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        + "\n"
    )
    proc = subprocess.run(
        [str(mcp_bin)],
        input=req.encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=15,
        check=False,
    )
    tools = None
    for line in proc.stdout.decode("utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if msg.get("id") == 2 and "result" in msg:
            tools = msg["result"].get("tools")
            break
    if not isinstance(tools, list):
        print(f"ERR: failed to read tools/list from {mcp_bin}", file=sys.stderr)
        return False

    compact = json.dumps(tools, separators=(",", ":"))
    schema_bytes = len(compact.encode("utf-8"))
    tok_note = ""
    try:
        import tiktoken  # type: ignore

        enc = tiktoken.get_encoding("o200k_base")
        tok_note = f", {len(enc.encode(compact))} o200k tokens"
    except Exception:
        pass

    ok = len(tools) == DEFAULT_MAX_MCP_TOOLS and schema_bytes <= max_bytes
    status = "OK" if ok else "FAIL"
    print(
        f"{status}: MCP tools/list: {len(tools)} tools (expected {DEFAULT_MAX_MCP_TOOLS}), "
        f"{schema_bytes:,} B (limit {max_bytes:,} B{tok_note})"
    )
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description="Check Sculta size & MCP token budgets.")
    ap.add_argument("--native", type=Path, help="Path to release sculta CLI binary")
    ap.add_argument("--wasm", type=Path, help="Path to wasm/sculta.wasm")
    ap.add_argument("--mcp", type=Path, help="Path to sculta-mcp binary")
    ap.add_argument("--max-native-bytes", type=int, default=DEFAULT_MAX_NATIVE_BYTES)
    ap.add_argument("--max-wasm-bytes", type=int, default=DEFAULT_MAX_WASM_BYTES)
    ap.add_argument("--max-mcp-bytes", type=int, default=DEFAULT_MAX_MCP_SCHEMA_BYTES)
    args = ap.parse_args()

    ok = True
    checked = 0
    if args.native:
        checked += 1
        ok &= check_file_size("native sculta", args.native, args.max_native_bytes)
    if args.wasm:
        checked += 1
        ok &= check_file_size("wasm/sculta.wasm", args.wasm, args.max_wasm_bytes)
    if args.mcp:
        checked += 1
        ok &= check_mcp_tools(args.mcp, args.max_mcp_bytes)

    if checked == 0:
        default_wasm = Path("wasm/sculta.wasm")
        if default_wasm.is_file():
            ok &= check_file_size("wasm/sculta.wasm", default_wasm, args.max_wasm_bytes)
        else:
            print("No targets specified and wasm/sculta.wasm not found.", file=sys.stderr)
            return 2

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
