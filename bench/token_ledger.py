#!/usr/bin/env python3
"""Sculta Token Ledger & Outside-Judge Comparison Harness.

Explains and measures the tokens an agent spends per verified (--strict-passing)
3D result, split into five canonical buckets:

  1. skill_docs           - MCP tool schema, skill/doc files read, `inspect(topic=...)`, system spec
  2. script_source        - Working Sculta-Pipe or bpy script source
  3. retries_after_errors - Failed turns/tool calls (args + script + error diagnostics)
  4. diagnostics_renders  - Text diagnostics (`observe`, `inspect`, `lint`, `tx`, Blender stderr/stdout)
                            and inline PNG preview vision tokens
  5. exports              - Export tool calls, fused `out` paths, and non-PNG export receipts

Subcommands:
  ledger              Analyze one or more `sculta-mcp --log` JSONL session transcripts.
  compare-historical  Re-bucket archived same-model Sculta vs bpy trials in `bench/results/`
                      and quantify test-setup doc/skill overhead across multi-turn sessions.
  outside-judge       Rerun public comparison tasks (`bench/tasks.py`) with the SAME model
                      and harness for Sculta (`--strict`) and `bpy`, publishing tokens per
                      verified result split by bucket (requires OPENROUTER_API_KEY + Blender).
  verify-invariance   Confirm before/after `--strict` results and `.glb` SHA-256 output hashes
                      remain byte-for-byte identical, and measure MCP diagnostic JSON savings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "bench" / "results"
BUCKETS = (
    "skill_docs",
    "script_source",
    "retries_after_errors",
    "diagnostics_renders",
    "exports",
)

DEFAULT_MCP_SCHEMA_TOKENS = 950
DEFAULT_VISION_TOKENS_PER_IMAGE = 350


def _make_token_counter() -> Tuple[Callable[[str], int], str]:
    """Use exact tiktoken o200k_base when cached/available; fall back cleanly to UTF-8 bytes/4."""
    try:
        import tiktoken  # type: ignore[import-not-found]

        enc = tiktoken.get_encoding("o200k_base")
        return (lambda text: len(enc.encode(text or ""))), "o200k_base"
    except Exception:
        return (lambda text: math.ceil(len((text or "").encode("utf-8")) / 4) if text else 0), "utf8_bytes_div_4"


COUNT_TOKENS, TOKENIZER_NAME = _make_token_counter()


def estimate_image_tokens(width: int, height: int) -> int:
    pixels = max(0, int(width)) * max(0, int(height))
    if pixels == 0:
        return DEFAULT_VISION_TOKENS_PER_IMAGE
    return max(85, math.ceil(pixels / 750))


@dataclass
class BucketLedger:
    skill_docs: int = 0
    script_source: int = 0
    retries_after_errors: int = 0
    diagnostics_renders: int = 0
    exports: int = 0

    def total(self) -> int:
        return (
            self.skill_docs
            + self.script_source
            + self.retries_after_errors
            + self.diagnostics_renders
            + self.exports
        )

    def as_dict(self) -> Dict[str, int]:
        return {k: getattr(self, k) for k in BUCKETS}

    def largest(self) -> Tuple[str, int]:
        d = self.as_dict()
        best = max(BUCKETS, key=lambda k: d[k])
        return (best, d[best]) if d[best] > 0 else ("none", 0)

    def add(self, other: "BucketLedger") -> None:
        for k in BUCKETS:
            setattr(self, k, getattr(self, k) + getattr(other, k))


@dataclass
class SessionLedger:
    source: str
    records: int
    strict_verified: bool
    errors: int
    retries: int
    lint_fix_turns: int
    inline_images: int
    buckets: BucketLedger
    total_direct_tokens: int
    estimated_cumulative_tokens: int
    cached_prefix_replay_tokens: int
    estimated_cached_effective_tokens: int
    largest_bucket: str
    largest_bucket_pct: float
    tokenizer: str = TOKENIZER_NAME
    tool_counts: Dict[str, int] = field(default_factory=dict)
    error_taxonomy: Dict[str, int] = field(default_factory=dict)
    host_transcript: Optional[Dict[str, int]] = None


def classify_error(tool: str, text: str) -> str:
    lower = (text or "").lower()
    if any(
        k in lower
        for k in (
            "exceeds limit",
            "exceeded face limit",
            "exceeding safety budget",
            "exceeding max_faces_per_part",
            "exceeds max subdiv",
            "statement limit",
        )
    ):
        return "limit_hit"
    if any(k in lower for k in ("invariant violation", "sculta_boolean_approximate", "non-manifold", "watertight")):
        return "strict_manifold"
    if tool in ("export", "print_export") or "export '" in lower or "failed writing" in lower or "outside the allowed --root" in lower:
        return "export_error"
    if any(
        k in lower
        for k in (
            "line ",
            "unknown argument",
            "unknown keyword",
            "unknown identifier",
            "expected ",
            "unexpected ",
            "missing ",
            "must be ",
            "parse error",
        )
    ):
        return "syntax_error"
    return "other_error"


def ingest_host_transcripts(paths: List[Path]) -> Dict[str, int]:
    """Parse coding-agent JSONL transcripts for API usage, cache hits, and out-of-band doc reads."""
    doc_tools = {"read", "read_file", "view_file", "glob", "grep", "grep_search", "find_by_name", "list_dir", "ls"}
    summary = {
        "turns": 0,
        "doc_read_calls": 0,
        "doc_read_tokens": 0,
        "api_prompt_tokens": 0,
        "api_completion_tokens": 0,
        "api_cached_tokens": 0,
    }
    doc_ids = set()
    for p in paths:
        for ln in p.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            rec = json.loads(ln)
            usage = rec.get("usage") or (rec.get("message") or {}).get("usage")
            if isinstance(usage, dict):
                pt = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
                ct = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
                cached = int(
                    usage.get("cache_read_input_tokens")
                    or (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                    or 0
                )
                if pt or ct:
                    summary["turns"] += 1
                    summary["api_prompt_tokens"] += pt
                    summary["api_completion_tokens"] += ct
                    summary["api_cached_tokens"] += cached
            msg = rec.get("message") if isinstance(rec.get("message"), dict) else rec
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                name = str(fn.get("name") or tc.get("name") or "").lower()
                if name in doc_tools:
                    summary["doc_read_calls"] += 1
                    summary["doc_read_tokens"] += COUNT_TOKENS(str(fn.get("arguments") or ""))
                    if tc.get("id"):
                        doc_ids.add(str(tc["id"]))
            if isinstance(msg.get("content"), list):
                for b in msg["content"]:
                    if not isinstance(b, dict):
                        continue
                    bt = b.get("type")
                    if bt == "tool_use" and str(b.get("name") or "").lower() in doc_tools:
                        summary["doc_read_calls"] += 1
                        summary["doc_read_tokens"] += COUNT_TOKENS(json.dumps(b.get("input") or {}, separators=(",", ":")))
                        if b.get("id"):
                            doc_ids.add(str(b["id"]))
                    elif bt == "tool_result" and str(b.get("tool_use_id") or "") in doc_ids:
                        c = b.get("content")
                        txt = c if isinstance(c, str) else json.dumps(c or "", separators=(",", ":"))
                        summary["doc_read_tokens"] += COUNT_TOKENS(txt)
            if msg.get("role") == "tool" and str(msg.get("tool_call_id") or "") in doc_ids:
                c = msg.get("content")
                txt = c if isinstance(c, str) else json.dumps(c or "", separators=(",", ":"))
                summary["doc_read_tokens"] += COUNT_TOKENS(txt)
    return summary


def analyze_mcp_journal(
    journal_path: Path,
    *,
    schema_tokens: int = DEFAULT_MCP_SCHEMA_TOKENS,
    skill_files: Optional[List[Path]] = None,
    transcript_files: Optional[List[Path]] = None,
    vision_tokens_override: Optional[int] = None,
) -> SessionLedger:
    """Split a `sculta-mcp` / `sculta-print` / `sculta-cad` JSONL session into 5 token buckets."""
    buckets = BucketLedger(skill_docs=schema_tokens)
    for sf in skill_files or []:
        buckets.skill_docs += COUNT_TOKENS(sf.read_text(encoding="utf-8", errors="replace"))
    host_summary = ingest_host_transcripts(transcript_files) if transcript_files else None
    if host_summary:
        buckets.skill_docs += host_summary["doc_read_tokens"]

    records = 0
    errors = 0
    retries = 0
    lint_fix_turns = 0
    inline_images = 0
    stale_render_end = False
    stale_export_end = False
    saw_strict_eval_ok = False
    saw_non_strict_eval = False
    saw_non_core_ok = False
    final_wt_bad = False
    tool_counts: Dict[str, int] = {}
    error_taxonomy: Dict[str, int] = {}

    context_so_far = buckets.skill_docs
    cumulative = buckets.skill_docs
    cached_replay = 0
    prev_failed = False
    prev_eval_lint_warn = False

    for line in journal_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        records += 1
        tool = str(rec.get("tool", "unknown"))
        tool_counts[tool] = tool_counts.get(tool, 0) + 1

        ok = bool(rec.get("ok", True))
        args = rec.get("args") if isinstance(rec.get("args"), dict) else {}
        text = str(rec.get("text") or "")
        images = int(rec.get("images") or 0)
        stale_render_end = bool(rec.get("stale_render", False))
        stale_export_end = bool(rec.get("stale_export", False))

        args_toks = COUNT_TOKENS(json.dumps(args, separators=(",", ":")))
        text_toks = COUNT_TOKENS(text)
        if images == 0:
            img_toks = 0
        elif vision_tokens_override is not None:
            img_toks = images * vision_tokens_override
        else:
            dims = (rec.get("telemetry") or {}).get("image_dims") or []
            if dims:
                img_toks = sum(estimate_image_tokens(d[0], d[1]) for d in dims if len(d) >= 2)
            else:
                img_toks = images * DEFAULT_VISION_TOKENS_PER_IMAGE
        inline_images += images

        delta = args_toks + text_toks + img_toks
        cached_replay += context_so_far
        cumulative += context_so_far + delta
        context_so_far += delta

        is_retry_flag = bool((rec.get("telemetry") or {}).get("is_retry", False))
        if not ok:
            errors += 1
            cat = classify_error(tool, text)
            error_taxonomy[cat] = error_taxonomy.get(cat, 0) + 1
            buckets.retries_after_errors += args_toks + text_toks
            prev_failed = True
            continue

        if prev_failed or is_retry_flag:
            retries += 1
        prev_failed = False

        if tool == "eval":
            if bool(args.get("strict", True)):
                saw_strict_eval_ok = True
            else:
                saw_non_strict_eval = True
            final_wt_bad = ("WT=BAD" in text) or ("ERR [" in text)
            is_lint_fix = prev_eval_lint_warn
            if is_lint_fix:
                lint_fix_turns += 1
                error_taxonomy["lint_fix"] = error_taxonomy.get("lint_fix", 0) + 1
            prev_eval_lint_warn = "lint[WARN|" in text
            code_toks = COUNT_TOKENS(str(args.get("code") or ""))
            out_toks = COUNT_TOKENS(json.dumps(args["out"], separators=(",", ":"))) if "out" in args else 0
            other_arg_toks = max(0, args_toks - code_toks - out_toks)
            if is_lint_fix:
                buckets.retries_after_errors += code_toks + other_arg_toks
            else:
                buckets.script_source += code_toks + other_arg_toks
            buckets.exports += out_toks

            diag_lines, exp_lines = [], []
            for ln in text.splitlines():
                if ln.startswith(("OK exported ", "OK drew ", "NOTE: exported last part", "note: scene includes ")):
                    exp_lines.append(ln)
                else:
                    diag_lines.append(ln)
            buckets.diagnostics_renders += COUNT_TOKENS("\n".join(diag_lines)) + img_toks
            buckets.exports += COUNT_TOKENS("\n".join(exp_lines))
        elif tool == "inspect":
            if isinstance(args.get("topic"), str) and args["topic"].strip():
                buckets.skill_docs += args_toks + text_toks
            else:
                if "WT=BAD" in text or "ERR [" in text:
                    final_wt_bad = True
                buckets.diagnostics_renders += args_toks + text_toks + img_toks
        elif tool in ("export", "print_export"):
            if tool == "print_export":
                saw_non_core_ok = True
            render_lines, exp_lines = [], []
            for ln in text.splitlines():
                if ln.startswith("OK rendered "):
                    render_lines.append(ln)
                else:
                    exp_lines.append(ln)
            buckets.exports += args_toks + COUNT_TOKENS("\n".join(exp_lines))
            buckets.diagnostics_renders += COUNT_TOKENS("\n".join(render_lines)) + img_toks
        elif tool in ("print_profiles", "cad_iso_fit"):
            saw_non_core_ok = True
            buckets.skill_docs += args_toks + text_toks
        else:
            if tool.startswith(("print_", "cad_")):
                saw_non_core_ok = True
            buckets.diagnostics_renders += args_toks + text_toks + img_toks

    verified = (
        (saw_strict_eval_ok or (not saw_non_strict_eval and saw_non_core_ok))
        and not saw_non_strict_eval
        and not final_wt_bad
        and not stale_render_end
        and not stale_export_end
    )
    total = buckets.total()
    cached_effective = total + math.ceil(cached_replay / 10)
    largest, largest_val = buckets.largest()
    pct = round((largest_val / total) * 100.0, 1) if total > 0 else 0.0
    return SessionLedger(
        source=str(journal_path),
        records=records,
        strict_verified=verified,
        errors=errors,
        retries=retries,
        lint_fix_turns=lint_fix_turns,
        inline_images=inline_images,
        buckets=buckets,
        total_direct_tokens=total,
        estimated_cumulative_tokens=cumulative,
        cached_prefix_replay_tokens=cached_replay,
        estimated_cached_effective_tokens=cached_effective,
        largest_bucket=largest,
        largest_bucket_pct=pct,
        tool_counts=tool_counts,
        error_taxonomy=error_taxonomy,
        host_transcript=host_summary,
    )


def bucketize_historical_trials(jsonl_path: Path, *, system_spec_tokens: int, arm_label: str) -> Dict[str, Any]:
    """Bucketize archived `ablation_*.jsonl` or `baseline_bpy.jsonl` trial logs into the 5 buckets."""
    rows = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    passed = [r for r in rows if r.get("passed")]
    totals = BucketLedger()
    total_api_tokens_passed = 0
    total_turns_passed = 0

    for row in passed:
        turns = row.get("turns") or []
        total_api_tokens_passed += int(row.get("total_api_tokens") or 0)
        total_turns_passed += len(turns)
        # System prompt / spec tokens paid once per trial (direct)
        totals.skill_docs += system_spec_tokens
        for idx, t in enumerate(turns):
            code = str(t.get("code") or "")
            diag = str(t.get("sculta_obs") if "sculta_obs" in t else (t.get("diag_tail") or ""))
            code_toks = int(t.get("code_tiktokens") or COUNT_TOKENS(code))
            diag_toks = COUNT_TOKENS(diag)
            is_final_pass = idx == len(turns) - 1
            if is_final_pass:
                totals.script_source += code_toks
                totals.diagnostics_renders += diag_toks
            else:
                totals.retries_after_errors += code_toks + diag_toks
            # CLI --out / bpy export line overhead (~15 tokens)
            totals.exports += 15 if is_final_pass else 0

    n_pass = max(1, len(passed))
    mean_buckets = {k: round(getattr(totals, k) / n_pass, 1) for k in BUCKETS}
    mean_direct = round(totals.total() / n_pass, 1)
    largest_k, largest_v = totals.largest()
    return {
        "arm": arm_label,
        "file": str(jsonl_path.relative_to(REPO_ROOT)),
        "passed": len(passed),
        "total_trials": len(rows),
        "pass_rate_pct": round(100.0 * len(passed) / max(1, len(rows)), 1),
        "mean_turns_per_pass": round(total_turns_passed / n_pass, 2),
        "mean_api_tokens_per_pass": round(total_api_tokens_passed / n_pass, 1),
        "mean_direct_tokens_per_pass": mean_direct,
        "mean_buckets_per_pass": mean_buckets,
        "largest_bucket": largest_k,
        "largest_bucket_pct": round(100.0 * largest_v / max(1, totals.total()), 1),
    }


def cmd_compare_historical(args: argparse.Namespace) -> int:
    sculta_bin = REPO_ROOT / "target" / "debug" / "sculta"
    if not sculta_bin.is_file():
        sculta_bin = REPO_ROOT / "target" / "release" / "sculta"
    pipe_spec_toks = 485
    compact_spec_toks = 360
    if sculta_bin.is_file():
        spec_pipe = subprocess.run([str(sculta_bin), "spec"], capture_output=True, text=True, check=True).stdout
        spec_compact = subprocess.run(
            [str(sculta_bin), "spec", "--dialect", "compact"], capture_output=True, text=True, check=True
        ).stdout
        pipe_spec_toks = COUNT_TOKENS(spec_pipe)
        compact_spec_toks = COUNT_TOKENS(spec_compact)
    bpy_sys_toks = 115  # SYSTEM_PROMPT_BPY in bench/eval_baseline.py

    arms = [
        bucketize_historical_trials(
            RESULTS_DIR / "ablation_pipe.jsonl", system_spec_tokens=pipe_spec_toks, arm_label="Sculta-Pipe"
        ),
        bucketize_historical_trials(
            RESULTS_DIR / "ablation_compact.jsonl", system_spec_tokens=compact_spec_toks, arm_label="Sculta-DSL"
        ),
        bucketize_historical_trials(
            RESULTS_DIR / "baseline_bpy.jsonl", system_spec_tokens=bpy_sys_toks, arm_label="Blender bpy"
        ),
    ]

    # Quantify test-setup skill/doc inflation when an external coding agent reads repo docs across N turns
    doc_sizes = {}
    for rel in ["skills/sculta/SKILL.md", "AGENTS.md", "llms.txt", "docs/reference/language-and-formats.md"]:
        p = REPO_ROOT / rel
        if p.is_file():
            doc_sizes[rel] = COUNT_TOKENS(p.read_text(encoding="utf-8", errors="replace"))

    skill_toks = doc_sizes.get("skills/sculta/SKILL.md", 0)
    setup_effect = {
        "skill_md_tokens": skill_toks,
        "agents_md_tokens": doc_sizes.get("AGENTS.md", 0),
        "spec_pipe_tokens": pipe_spec_toks,
        "multi_turn_skill_replay_5_turns": skill_toks * 5,
        "multi_turn_spec_replay_5_turns": pipe_spec_toks * 5,
        "mcp_ax_live_summary": _summarize_mcp_ax_live(),
    }

    report = {
        "tokenizer": TOKENIZER_NAME,
        "arms": arms,
        "test_setup_attribution": setup_effect,
    }
    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    print(f"## Sculta vs Blender (`bpy`) Token Ledger — Archived Same-Model Suite ({TOKENIZER_NAME})\n")
    print("| Arm | Pass | Mean Turns | API Tok/Pass | skill_docs | script_source | retries_after_errors | diagnostics_renders | exports | Largest Bucket |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for a in arms:
        b = a["mean_buckets_per_pass"]
        print(
            f"| {a['arm']} | {a['passed']}/{a['total_trials']} ({a['pass_rate_pct']}%) | "
            f"{a['mean_turns_per_pass']:.2f} | {a['mean_api_tokens_per_pass']:.0f} | "
            f"{b['skill_docs']:.0f} | {b['script_source']:.0f} | {b['retries_after_errors']:.0f} | "
            f"{b['diagnostics_renders']:.0f} | {b['exports']:.0f} | {a['largest_bucket']} ({a['largest_bucket_pct']}%) |"
        )
    print("\n### Test-Setup vs Engine Attribution\n")
    print(f"- Compact `sculta spec`: ~{pipe_spec_toks} tokens (5-turn replay: ~{pipe_spec_toks * 5:,} prompt tokens)")
    print(f"- Full `SKILL.md`: ~{skill_toks:,} tokens (5-turn replay: ~{skill_toks * 5:,} prompt tokens)")
    print(f"- Full `AGENTS.md`: ~{doc_sizes.get('AGENTS.md', 0):,} tokens | `docs/reference/language-and-formats.md`: ~{doc_sizes.get('docs/reference/language-and-formats.md', 0):,} tokens")
    if setup_effect["mcp_ax_live_summary"]:
        print("\n### Live MCP AX A/B (`bench/results/mcp_ax_ab_live.jsonl`)\n")
        for arm_name, st in setup_effect["mcp_ax_live_summary"].items():
            print(
                f"- `{arm_name}`: mean {st['mean_total_tokens']:,.0f} tok/pass, "
                f"{st['mean_turns']:.1f} turns, {st['total_errors']} errors, {st['total_bailouts']} bailouts"
            )
    return 0


def _summarize_mcp_ax_live() -> Dict[str, Any]:
    p = RESULTS_DIR / "mcp_ax_ab_live.jsonl"
    if not p.is_file():
        return {}
    rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_arm: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_arm.setdefault(str(r.get("arm", "unknown")), []).append(r)
    out = {}
    for arm, sub in by_arm.items():
        out[arm] = {
            "tasks": len(sub),
            "mean_total_tokens": round(statistics.mean(r.get("total_tokens", 0) for r in sub), 1),
            "mean_turns": round(statistics.mean(r.get("turns", 0) for r in sub), 2),
            "total_errors": sum(int(r.get("mcp_errors", 0)) for r in sub),
            "total_bailouts": sum(int(r.get("bailout_calls", 0)) for r in sub),
        }
    return out


def cmd_ledger(args: argparse.Namespace) -> int:
    skill_files = [Path(p) for p in (args.skill_file or [])]
    transcript_files = [Path(p) for p in (args.transcript or [])]
    reports = [
        analyze_mcp_journal(
            Path(p),
            schema_tokens=args.schema_tokens,
            skill_files=skill_files,
            transcript_files=transcript_files,
            vision_tokens_override=args.vision_tokens_per_image,
        )
        for p in args.journals
    ]
    if args.json:
        payload = [asdict(r) for r in reports]
        print(json.dumps(payload[0] if len(payload) == 1 else payload, indent=2))
        return 0
    for r in reports:
        print(f"=== {r.source} ({r.tokenizer}) ===")
        print(
            f"calls={r.records} errors={r.errors} retries={r.retries} lint_fixes={r.lint_fix_turns} "
            f"images={r.inline_images} strict_verified={'PASS' if r.strict_verified else 'FAIL'}"
        )
        print(
            f"direct={r.total_direct_tokens} tok | est_cumulative={r.estimated_cumulative_tokens} tok "
            f"(cached_90pct={r.estimated_cached_effective_tokens} tok) | largest={r.largest_bucket} ({r.largest_bucket_pct}%)"
        )
        for k in BUCKETS:
            v = getattr(r.buckets, k)
            pct = (100.0 * v / r.total_direct_tokens) if r.total_direct_tokens else 0.0
            print(f"  {k:<22} {v:>7} tok ({pct:5.1f}%)")
        if r.error_taxonomy:
            print("  error_taxonomy:", " ".join(f"{k}={v}" for k, v in sorted(r.error_taxonomy.items())))
    return 0


def _load_canonical_pipe_scripts() -> Dict[str, str]:
    """Read CANONICAL_PIPE_SCRIPTS from bench/gate_verify.py via AST (works offline without tiktoken)."""
    import ast

    tree = ast.parse((REPO_ROOT / "bench" / "gate_verify.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "CANONICAL_PIPE_SCRIPTS":
            val = ast.literal_eval(node.value)
            if isinstance(val, dict):
                return {str(k): str(v) for k, v in val.items()}
    raise RuntimeError("CANONICAL_PIPE_SCRIPTS not found in bench/gate_verify.py")


def cmd_verify_invariance(args: argparse.Namespace) -> int:
    """Verify `--strict` output SHA-256 hashes against baseline + measure MCP compact JSON savings."""
    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    sculta_bin = Path(args.sculta_bin)
    print_bin = Path(args.print_bin)
    cad_bin = Path(args.cad_bin)
    mcp_bin = Path(args.mcp_bin)

    canonical_scripts = _load_canonical_pipe_scripts()

    hash_diffs: List[str] = []
    with tempfile.TemporaryDirectory() as td:
        for k, code in canonical_scripts.items():
            glb = Path(td) / f"{k}.glb"
            r = subprocess.run(
                [str(sculta_bin), "eval", "--strict", "--out", str(glb)],
                input=code,
                capture_output=True,
                text=True,
                check=True,
            )
            sha = hashlib.sha256(glb.read_bytes()).hexdigest()
            wt_ok = "WT=ok NM=0 B=0" in r.stdout
            exp = baseline["canonical"][k]
            if sha != exp["sha256"] or r.returncode != exp["rc"] or wt_ok != exp["wt_ok"]:
                hash_diffs.append(f"{k}: sha {sha} != {exp['sha256']} or wt_ok={wt_ok}")

        # Measure AFTER MCP bytes
        after_bytes: Dict[str, int] = {}
        p = subprocess.run(
            [str(mcp_bin)],
            input=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}) + "\n",
            capture_output=True,
            text=True,
            check=True,
        )
        tools = json.loads(p.stdout.strip())["result"]["tools"]
        after_bytes["sculta_mcp_tools_list"] = len(json.dumps(tools, separators=(",", ":")))

        preqs = [
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "print_check", "arguments": {"input": 'units("mm")\np = box(40,30,20,z0=0) | cut(cyl(5,30))', "printer": "bambu_x1c", "material": "PLA"}}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "print_prep", "arguments": {"input": 'units("mm")\np = box(40,30,20,z0=0)', "printer": "bambu_x1c"}}},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "print_export", "arguments": {"input": 'units("mm")\np = box(40,30,20,z0=0)', "out": str(Path(td) / "p.3mf")}}},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "print_profiles", "arguments": {}}},
        ]
        p = subprocess.run([str(print_bin), "--mcp"], input="\n".join(json.dumps(x) for x in preqs) + "\n", capture_output=True, text=True, check=True)
        for req, line in zip(preqs, p.stdout.splitlines()):
            txt = json.loads(line)["result"]["content"][0]["text"]
            assert "\n" not in txt, f"expected compact single-line JSON for {req['params']['name']}"
            after_bytes["print_" + req["params"]["name"]] = len(txt)

        creqs = [
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "cad_cnc_check", "arguments": {"input": 'units("mm")\np = box(60,40,10) | cut(cyl(5,20,segs=32))'}}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "cad_iso_fit", "arguments": {"nominal_mm": 20, "hole": "H7", "shaft": "g6"}}},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "cad_iso_fit", "arguments": {"fastener": "all"}}},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "cad_params", "arguments": {"input": "w = 40\nh = 20\np = box(w,h,10)"}}},
            {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "cad_probe", "arguments": {"input": "p = box(40,20,10)", "point": [0, 0, 5]}}},
        ]
        p = subprocess.run([str(cad_bin), "--mcp"], input="\n".join(json.dumps(x) for x in creqs) + "\n", capture_output=True, text=True, check=True)
        for req, line in zip(creqs, p.stdout.splitlines()):
            txt = json.loads(line)["result"]["content"][0]["text"]
            assert "\n" not in txt, f"expected compact single-line JSON for {req['params']['name']}"
            after_bytes["cad_" + req["params"]["name"] + "_" + str(req["id"])] = len(txt)

    print(f"Canonical 12/12 SHA-256 & --strict invariance: {'PASS' if not hash_diffs else 'FAIL'}")
    for d in hash_diffs:
        print(f"  DIFF: {d}")
    print("\n| Endpoint | Before (B) | After (B) | Delta (B) | Savings |")
    print("| --- | ---: | ---: | ---: | ---: |")
    before_bytes = baseline["mcp_bytes"]
    for k, after in after_bytes.items():
        before = before_bytes.get(k, 0)
        delta = after - before
        pct = (-100.0 * delta / before) if before > 0 else 0.0
        print(f"| `{k}` | {before:,} | {after:,} | {delta:+,} | {pct:+.1f}% |")
    return 1 if hash_diffs else 0


def cmd_outside_judge(args: argparse.Namespace) -> int:
    """Rerun public comparison tasks with the SAME model & harness for Sculta (--strict) and bpy."""
    sys.path.insert(0, str(REPO_ROOT / "bench"))
    from eval_ablation import extract_code
    from eval_baseline import SYSTEM_PROMPT_BPY, call_openrouter, extract_python, load_api_key, run_bpy_script
    from tasks import REF_DIR, TASKS
    from verify import verify_mesh

    api_key = load_api_key()
    sculta_bin = Path(args.sculta_bin)
    spec = subprocess.run([str(sculta_bin), "spec"], capture_output=True, text=True, check=True).stdout.strip()
    skill_extra = ""
    if args.include_skill:
        skill_extra = "\n\n" + (REPO_ROOT / "skills/sculta/SKILL.md").read_text(encoding="utf-8")
    sys_sculta = (
        "You are a precision 3D CAD agent using Sculta-Pipe. Output ONLY one fenced ```pipe``` code block "
        f"producing a watertight manifold solid matching every dimension.\n\n{spec}{skill_extra}"
    )

    wanted = {t.strip() for t in args.tasks.split(",") if t.strip()} if args.tasks else None
    tasks = [t for t in TASKS if not wanted or t.id in wanted]
    out_rows: List[Dict[str, Any]] = []

    for arm in ("sculta", "bpy"):
        sys_prompt = sys_sculta if arm == "sculta" else SYSTEM_PROMPT_BPY
        sys_toks = COUNT_TOKENS(sys_prompt)
        for task in tasks:
            messages = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": task.prompt},
            ]
            buckets = BucketLedger(skill_docs=sys_toks)
            api_prompt = 0
            api_comp = 0
            passed = False
            with tempfile.TemporaryDirectory() as td:
                for turn in range(1, args.max_turns + 1):
                    reply, usage = call_openrouter(api_key, args.model, messages, max_tokens=2048, temperature=0.0)
                    api_prompt += int(usage.get("prompt_tokens") or 0)
                    api_comp += int(usage.get("completion_tokens") or 0)
                    out_glb = Path(td) / f"{task.id}_{arm}_t{turn}.glb"
                    if arm == "sculta":
                        code = extract_code(reply)
                        p = subprocess.run(
                            [str(sculta_bin), "eval", "--strict", "--out", str(out_glb)],
                            input=code,
                            capture_output=True,
                            text=True,
                            timeout=30,
                        )
                        exec_ok = p.returncode == 0 and out_glb.is_file() and out_glb.stat().st_size > 100
                        diag = (p.stdout if exec_ok else (p.stderr or p.stdout)).strip()
                    else:
                        code = extract_python(reply)
                        exec_ok, diag, _ = run_bpy_script(code, out_glb)
                    vr = verify_mesh(out_glb, REF_DIR / f"{task.id}.glb", expected_bbox=task.expected_bbox) if exec_ok else None
                    ok = bool(vr and vr.passed and vr.watertight and vr.non_manifold_edges == 0)
                    code_toks = COUNT_TOKENS(code)
                    diag_toks = COUNT_TOKENS(diag)
                    if ok:
                        buckets.script_source += code_toks
                        buckets.diagnostics_renders += diag_toks
                        buckets.exports += 15
                        passed = True
                        break
                    buckets.retries_after_errors += code_toks + diag_toks
                    messages.append({"role": "assistant", "content": reply})
                    fb = f"Execution/verification error:\n{diag}\nFix and output ONLY the corrected code block."
                    messages.append({"role": "user", "content": fb})
            out_rows.append(
                {
                    "arm": arm,
                    "model": args.model,
                    "include_skill": bool(args.include_skill),
                    "task_id": task.id,
                    "strict_passed": passed,
                    "api_prompt_tokens": api_prompt,
                    "api_completion_tokens": api_comp,
                    "api_total_tokens": api_prompt + api_comp,
                    "buckets": buckets.as_dict(),
                }
            )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n".join(json.dumps(r) for r in out_rows) + "\n", encoding="utf-8")

    print(json.dumps(out_rows, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Sculta Token Ledger & Outside-Judge Harness")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_led = sub.add_parser("ledger", help="Analyze sculta-mcp --log JSONL session(s)")
    p_led.add_argument("journals", nargs="+", help="Path(s) to sculta-mcp JSONL session logs")
    p_led.add_argument("--schema-tokens", type=int, default=DEFAULT_MCP_SCHEMA_TOKENS)
    p_led.add_argument("--skill-file", action="append", help="Extra skill/doc file read by agent")
    p_led.add_argument("--transcript", action="append", help="Host coding-agent JSONL transcript(s)")
    p_led.add_argument("--vision-tokens-per-image", type=int, default=None)
    p_led.add_argument("--json", action="store_true")
    p_led.set_defaults(fn=cmd_ledger)

    p_hist = sub.add_parser("compare-historical", help="5-bucket ledger on archived Sculta vs bpy trials")
    p_hist.add_argument("--json", action="store_true")
    p_hist.set_defaults(fn=cmd_compare_historical)

    p_inv = sub.add_parser("verify-invariance", help="Verify before/after SHA-256 hashes & MCP compact JSON savings")
    p_inv.add_argument("--baseline", required=True, help="Baseline JSON captured before changes")
    p_inv.add_argument("--sculta-bin", default=str(REPO_ROOT / "target" / "debug" / "sculta"))
    p_inv.add_argument("--mcp-bin", default=str(REPO_ROOT / "target" / "debug" / "sculta-mcp"))
    p_inv.add_argument("--print-bin", default=str(REPO_ROOT / "target" / "debug" / "sculta-print"))
    p_inv.add_argument("--cad-bin", default=str(REPO_ROOT / "target" / "debug" / "sculta-cad"))
    p_inv.set_defaults(fn=cmd_verify_invariance)

    p_oj = sub.add_parser("outside-judge", help="Rerun public comparison tasks for Sculta vs bpy on same model")
    p_oj.add_argument("--model", required=True, help="OpenRouter model slug")
    p_oj.add_argument("--tasks", default=None, help="Comma-separated task IDs (default: all 12)")
    p_oj.add_argument("--max-turns", type=int, default=3)
    p_oj.add_argument("--include-skill", action="store_true", help="Include full SKILL.md to isolate setup overhead")
    p_oj.add_argument("--sculta-bin", default=str(REPO_ROOT / "target" / "release" / "sculta"))
    p_oj.add_argument("--out", default=str(RESULTS_DIR / "outside_judge_ledger.jsonl"))
    p_oj.set_defaults(fn=cmd_outside_judge)

    args = ap.parse_args()
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
