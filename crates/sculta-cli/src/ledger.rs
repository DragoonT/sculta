//! Per-session token ledger for Sculta MCP JSONL journals (`--log` / `SCULTA_MCP_LOG`)
//! and optional host coding-agent JSONL transcripts (`--transcript`).
//!
//! Splits session token spend into five buckets:
//! 1. `skill_docs` — MCP tool schema, skill/doc files read, `inspect(topic=...)` specs,
//!    host file-read/search tool output (`Read`/`Grep`/`Glob`), and `print_profiles` lookups.
//! 2. `script_source` — Sculta-Pipe source submitted in successful `eval(code=...)` calls.
//! 3. `retries_after_errors` — Failed tool calls (args + script + error diagnostics) and
//!    follow-up repair turns triggered by errors or `lint[WARN|...]` findings.
//! 4. `diagnostics_renders` — MCP text diagnostics (`observe`, `inspect`, `lint`, `tx`,
//!    `print_check`, `print_prep`, `cad_*`) and inline PNG preview vision tokens.
//! 5. `exports` — Export tool calls (`export`, `print_export`), fused `out` path arguments,
//!    and non-PNG export receipts.

use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::PathBuf;

/// Default estimated `o200k` tokens for `sculta-mcp`'s 4-tool `tools/list` schema.
pub const DEFAULT_MCP_SCHEMA_TOKENS: usize = 900;

/// Default vision token estimate for a 512x512 inline PNG when dimensions are unavailable.
pub const DEFAULT_VISION_TOKENS_PER_IMAGE: usize = 350;

/// Options controlling how a session journal is accounted into token buckets.
#[derive(Debug, Clone)]
pub struct LedgerOptions {
    pub schema_tokens: usize,
    pub skill_files: Vec<PathBuf>,
    pub transcript_files: Vec<PathBuf>,
    pub vision_tokens_override: Option<usize>,
}

impl Default for LedgerOptions {
    fn default() -> Self {
        Self {
            schema_tokens: DEFAULT_MCP_SCHEMA_TOKENS,
            skill_files: Vec::new(),
            transcript_files: Vec::new(),
            vision_tokens_override: None,
        }
    }
}

/// Token counts split across the five canonical session buckets.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TokenBuckets {
    pub skill_docs: usize,
    pub script_source: usize,
    pub retries_after_errors: usize,
    pub diagnostics_renders: usize,
    pub exports: usize,
}

impl TokenBuckets {
    /// Total tokens across all five buckets.
    pub fn total(&self) -> usize {
        self.skill_docs
            + self.script_source
            + self.retries_after_errors
            + self.diagnostics_renders
            + self.exports
    }

    /// Ordered `(bucket_name, tokens)` entries for deterministic reporting.
    pub fn entries(&self) -> [(&'static str, usize); 5] {
        [
            ("skill_docs", self.skill_docs),
            ("script_source", self.script_source),
            ("retries_after_errors", self.retries_after_errors),
            ("diagnostics_renders", self.diagnostics_renders),
            ("exports", self.exports),
        ]
    }

    /// Name and token count of the largest bucket (`"none"` if empty).
    pub fn largest(&self) -> (&'static str, usize) {
        self.entries()
            .into_iter()
            .max_by_key(|(_, toks)| *toks)
            .filter(|(_, toks)| *toks > 0)
            .unwrap_or(("none", 0))
    }
}

/// Breakdown of one external skill or doc file charged to `skill_docs`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillFileEntry {
    pub path: String,
    pub bytes: usize,
    pub tokens: usize,
}

/// Aggregated host-agent transcript metrics (API usage, cached reads, doc-read tools).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HostTranscriptSummary {
    pub turns: usize,
    pub doc_read_calls: usize,
    pub doc_read_tokens: usize,
    pub api_prompt_tokens: usize,
    pub api_completion_tokens: usize,
    pub api_cached_tokens: usize,
}

/// Full per-session token ledger report.
#[derive(Debug, Clone)]
pub struct LedgerReport {
    pub records: usize,
    pub strict_verified: bool,
    pub errors: usize,
    pub retries: usize,
    pub lint_fix_turns: usize,
    pub inline_images: usize,
    pub stale_render_end: bool,
    pub stale_export_end: bool,
    pub buckets: TokenBuckets,
    pub total_direct_tokens: usize,
    /// Estimated cumulative multi-turn tokens accounting for context replay across tool calls.
    pub estimated_cumulative_tokens: usize,
    /// Prefix replay portion of `estimated_cumulative_tokens` eligible for prompt caching.
    pub cached_prefix_replay_tokens: usize,
    /// Effective token cost assuming a 90% prompt-cache discount on replayed prefix tokens.
    pub estimated_cached_effective_tokens: usize,
    pub largest_bucket: String,
    pub largest_bucket_pct: f64,
    pub tokens_per_verified_result: Option<usize>,
    pub cumulative_tokens_per_verified_result: Option<usize>,
    pub tool_counts: BTreeMap<String, usize>,
    pub error_taxonomy: BTreeMap<String, usize>,
    pub servers: Vec<String>,
    pub skill_files: Vec<SkillFileEntry>,
    pub host_transcript: Option<HostTranscriptSummary>,
    pub token_estimator: &'static str,
}

/// Estimate tokens for UTF-8 text without external BPE tables (~4 bytes/token, exact-0 for empty).
///
/// Matches standard BPE density within ~10% on code, JSON, and Markdown prose while staying
/// pure-Rust and zero-dependency inside the ~1.7 MB binary.
pub fn estimate_text_tokens(text: &str) -> usize {
    let bytes = text.len();
    if bytes == 0 {
        0
    } else {
        bytes.div_ceil(4)
    }
}

/// Estimate vision tokens for an inline PNG image of `(width, height)` pixels.
/// Uses the `ceil((w * h) / 750)` area formula (512x512 -> 350 tokens).
pub fn estimate_image_tokens(width: u32, height: u32) -> usize {
    let pixels = u64::from(width).saturating_mul(u64::from(height));
    if pixels == 0 {
        return DEFAULT_VISION_TOKENS_PER_IMAGE;
    }
    pixels.div_ceil(750).max(85) as usize
}

/// Classify an MCP error message into a concise root-cause bucket for the ledger.
pub fn classify_error(tool: &str, text: &str) -> &'static str {
    let lower = text.to_ascii_lowercase();
    if lower.contains("exceeds limit")
        || lower.contains("exceeded face limit")
        || lower.contains("exceeding safety budget")
        || lower.contains("exceeding max_faces_per_part")
        || lower.contains("exceeds max subdiv")
        || lower.contains("statement limit")
        || lower.contains("exceeds ")
            && lower.contains("limit")
    {
        return "limit_hit";
    }
    if lower.contains("invariant violation")
        || lower.contains("sculta_boolean_approximate")
        || lower.contains("non-manifold")
        || lower.contains("watertight")
    {
        return "strict_manifold";
    }
    if tool == "export"
        || tool == "print_export"
        || lower.contains("export '")
        || lower.contains("failed writing")
        || lower.contains("outside the allowed --root")
    {
        return "export_error";
    }
    if lower.contains("line ")
        || lower.contains("unknown argument")
        || lower.contains("unknown keyword")
        || lower.contains("unknown identifier")
        || lower.contains("expected ")
        || lower.contains("unexpected ")
        || lower.contains("missing ")
        || lower.contains("must be ")
        || lower.contains("parse error")
    {
        return "syntax_error";
    }
    "other_error"
}

fn is_host_doc_read_tool(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "read"
            | "read_file"
            | "view_file"
            | "glob"
            | "grep"
            | "grep_search"
            | "find_by_name"
            | "list_dir"
            | "ls"
    )
}

fn extract_content_text(val: &Value) -> String {
    match val {
        Value::String(s) => s.clone(),
        Value::Array(items) => {
            let mut out = String::new();
            for item in items {
                if let Some(t) = item.get("text").and_then(Value::as_str) {
                    out.push_str(t);
                    out.push('\n');
                } else if let Some(c) = item.get("content") {
                    out.push_str(&extract_content_text(c));
                }
            }
            out
        }
        Value::Object(map) => {
            if let Some(t) = map.get("text").and_then(Value::as_str) {
                t.to_string()
            } else {
                serde_json::to_string(val).unwrap_or_default()
            }
        }
        _ => String::new(),
    }
}

/// Ingest a host coding-agent JSONL transcript (Claude Code / OpenAI / OpenRouter format)
/// to extract actual API token counts, cached prefix reads, and out-of-band doc reads.
fn ingest_host_transcript(
    raw: &str,
    summary: &mut HostTranscriptSummary,
) -> Result<(), String> {
    let mut doc_tool_call_ids: BTreeMap<String, bool> = BTreeMap::new();

    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: Value = serde_json::from_str(trimmed)
            .map_err(|e| format!("invalid JSON on transcript line {}: {e}", idx + 1))?;

        // Extract API usage blocks (top-level `usage` or `message.usage`).
        let usage = rec
            .get("usage")
            .or_else(|| rec.get("message").and_then(|m| m.get("usage")));
        if let Some(u) = usage.and_then(Value::as_object) {
            let prompt = u
                .get("prompt_tokens")
                .or_else(|| u.get("input_tokens"))
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize;
            let comp = u
                .get("completion_tokens")
                .or_else(|| u.get("output_tokens"))
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize;
            let cached = u
                .get("cache_read_input_tokens")
                .and_then(Value::as_u64)
                .or_else(|| {
                    u.get("prompt_tokens_details")
                        .and_then(|d| d.get("cached_tokens"))
                        .and_then(Value::as_u64)
                })
                .unwrap_or(0) as usize;
            if prompt > 0 || comp > 0 {
                summary.turns += 1;
                summary.api_prompt_tokens += prompt;
                summary.api_completion_tokens += comp;
                summary.api_cached_tokens += cached;
            }
        }

        // Inspect assistant tool calls (OpenAI `tool_calls` or Anthropic `content[type=tool_use]`).
        let msg = rec.get("message").unwrap_or(&rec);
        if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
            for tc in tcs {
                let name = tc
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
                    .or_else(|| tc.get("name").and_then(Value::as_str))
                    .unwrap_or("");
                if is_host_doc_read_tool(name) {
                    summary.doc_read_calls += 1;
                    let args_str = tc
                        .get("function")
                        .and_then(|f| f.get("arguments"))
                        .map(|v| v.to_string())
                        .unwrap_or_default();
                    summary.doc_read_tokens += estimate_text_tokens(&args_str);
                    if let Some(id) = tc.get("id").and_then(Value::as_str) {
                        doc_tool_call_ids.insert(id.to_string(), true);
                    }
                }
            }
        }
        if let Some(blocks) = msg.get("content").and_then(Value::as_array) {
            for b in blocks {
                let btype = b.get("type").and_then(Value::as_str).unwrap_or("");
                if btype == "tool_use" {
                    let name = b.get("name").and_then(Value::as_str).unwrap_or("");
                    if is_host_doc_read_tool(name) {
                        summary.doc_read_calls += 1;
                        let inp = b
                            .get("input")
                            .map(|v| serde_json::to_string(v).unwrap_or_default())
                            .unwrap_or_default();
                        summary.doc_read_tokens += estimate_text_tokens(&inp);
                        if let Some(id) = b.get("id").and_then(Value::as_str) {
                            doc_tool_call_ids.insert(id.to_string(), true);
                        }
                    }
                } else if btype == "tool_result" {
                    let id = b.get("tool_use_id").and_then(Value::as_str).unwrap_or("");
                    if doc_tool_call_ids.contains_key(id) {
                        let txt = b.get("content").map(extract_content_text).unwrap_or_default();
                        summary.doc_read_tokens += estimate_text_tokens(&txt);
                    }
                }
            }
        }

        // OpenAI-style `role == "tool"` response matching a recorded doc-read tool_call_id.
        if msg.get("role").and_then(Value::as_str) == Some("tool") {
            let id = msg.get("tool_call_id").and_then(Value::as_str).unwrap_or("");
            if doc_tool_call_ids.contains_key(id) {
                let txt = msg.get("content").map(extract_content_text).unwrap_or_default();
                summary.doc_read_tokens += estimate_text_tokens(&txt);
            }
        }
    }
    Ok(())
}

/// Parse one or more `sculta-mcp` / `sculta-print --mcp` / `sculta-cad --mcp` JSONL transcripts
/// and compute the 5-bucket token ledger.
///
/// # Errors
/// Returns an error if any skill/transcript file cannot be read or any non-empty JSONL line is invalid JSON.
pub fn analyze_jsonl(jsonl: &str, opts: &LedgerOptions) -> Result<LedgerReport, String> {
    let mut buckets = TokenBuckets {
        skill_docs: opts.schema_tokens,
        ..Default::default()
    };
    let mut skill_files = Vec::new();
    for path in &opts.skill_files {
        let content = std::fs::read_to_string(path)
            .map_err(|e| format!("cannot read skill file '{}': {e}", path.display()))?;
        let toks = estimate_text_tokens(&content);
        buckets.skill_docs += toks;
        skill_files.push(SkillFileEntry {
            path: path.display().to_string(),
            bytes: content.len(),
            tokens: toks,
        });
    }

    let mut host_summary = if opts.transcript_files.is_empty() {
        None
    } else {
        Some(HostTranscriptSummary::default())
    };
    if let Some(ref mut hs) = host_summary {
        for path in &opts.transcript_files {
            let raw = std::fs::read_to_string(path)
                .map_err(|e| format!("cannot read transcript '{}': {e}", path.display()))?;
            ingest_host_transcript(&raw, hs)?;
        }
        buckets.skill_docs += hs.doc_read_tokens;
    }

    let mut records = 0usize;
    let mut errors = 0usize;
    let mut retries = 0usize;
    let mut lint_fix_turns = 0usize;
    let mut inline_images = 0usize;
    let mut stale_render_end = false;
    let mut stale_export_end = false;
    let mut saw_strict_eval_ok = false;
    let mut saw_non_strict_eval = false;
    let mut saw_non_core_ok = false;
    let mut final_watertight_bad = false;
    let mut tool_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut error_taxonomy: BTreeMap<String, usize> = BTreeMap::new();
    let mut servers_set: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();

    // Track running context length to estimate cumulative multi-turn prompt+completion replay.
    let mut context_so_far = buckets.skill_docs;
    let mut estimated_cumulative_tokens = buckets.skill_docs;
    let mut cached_prefix_replay_tokens = 0usize;
    let mut prev_call_failed = false;
    let mut prev_eval_had_lint_warn = false;

    for (line_idx, raw_line) in jsonl.lines().enumerate() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: Value = serde_json::from_str(trimmed)
            .map_err(|e| format!("invalid JSON on journal line {}: {e}", line_idx + 1))?;
        records += 1;

        let server = rec
            .get("server")
            .and_then(Value::as_str)
            .unwrap_or("sculta-mcp");
        servers_set.insert(server.to_string());

        let tool = rec.get("tool").and_then(Value::as_str).unwrap_or("unknown");
        *tool_counts.entry(tool.to_string()).or_insert(0) += 1;

        let ok = rec.get("ok").and_then(Value::as_bool).unwrap_or(true);
        let args = rec.get("args").unwrap_or(&Value::Null);
        let text = rec.get("text").and_then(Value::as_str).unwrap_or("");
        let images = rec.get("images").and_then(Value::as_u64).unwrap_or(0) as usize;
        stale_render_end = rec
            .get("stale_render")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        stale_export_end = rec
            .get("stale_export")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let args_json = serde_json::to_string(args).unwrap_or_default();
        let args_toks = estimate_text_tokens(&args_json);
        let text_toks = estimate_text_tokens(text);
        let image_toks = compute_record_image_tokens(&rec, images, opts.vision_tokens_override);
        inline_images += images;

        let call_delta = args_toks + text_toks + image_toks;
        cached_prefix_replay_tokens += context_so_far;
        estimated_cumulative_tokens += context_so_far + call_delta;
        context_so_far += call_delta;

        let is_retry_flag = rec
            .get("telemetry")
            .and_then(|t| t.get("is_retry"))
            .and_then(Value::as_bool)
            .unwrap_or(false);

        if !ok {
            errors += 1;
            let cat = classify_error(tool, text);
            *error_taxonomy.entry(cat.to_string()).or_insert(0) += 1;
            buckets.retries_after_errors += args_toks + text_toks;
            prev_call_failed = true;
            continue;
        }

        if prev_call_failed || is_retry_flag {
            retries += 1;
        }
        prev_call_failed = false;

        match tool {
            "eval" => {
                let strict = args.get("strict").and_then(Value::as_bool).unwrap_or(true);
                if strict {
                    saw_strict_eval_ok = true;
                } else {
                    saw_non_strict_eval = true;
                }
                final_watertight_bad = text.contains("WT=BAD") || text.contains("ERR [");

                let is_lint_fix = prev_eval_had_lint_warn;
                if is_lint_fix {
                    lint_fix_turns += 1;
                    *error_taxonomy.entry("lint_fix".to_string()).or_insert(0) += 1;
                }
                prev_eval_had_lint_warn = text.contains("lint[WARN|");

                let code = args.get("code").and_then(Value::as_str).unwrap_or("");
                let code_toks = estimate_text_tokens(code);
                let out_arg_toks = args
                    .get("out")
                    .map(|v| estimate_text_tokens(&serde_json::to_string(v).unwrap_or_default()))
                    .unwrap_or(0);
                let other_arg_toks = args_toks.saturating_sub(code_toks + out_arg_toks);

                if is_lint_fix {
                    buckets.retries_after_errors += code_toks + other_arg_toks;
                } else {
                    buckets.script_source += code_toks + other_arg_toks;
                }
                buckets.exports += out_arg_toks;

                let (diag_lines_toks, export_lines_toks) = split_eval_response_lines(text);
                buckets.diagnostics_renders += diag_lines_toks + image_toks;
                buckets.exports += export_lines_toks;
            }
            "inspect" => {
                let is_topic = args
                    .get("topic")
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.trim().is_empty());
                if is_topic {
                    buckets.skill_docs += args_toks + text_toks;
                } else {
                    if text.contains("WT=BAD") || text.contains("ERR [") {
                        final_watertight_bad = true;
                    }
                    buckets.diagnostics_renders += args_toks + text_toks + image_toks;
                }
            }
            "export" | "print_export" => {
                if tool == "print_export" {
                    saw_non_core_ok = true;
                }
                let (render_lines_toks, export_lines_toks) = split_export_response_lines(text);
                buckets.exports += args_toks + export_lines_toks;
                buckets.diagnostics_renders += render_lines_toks + image_toks;
            }
            "print_profiles" | "cad_iso_fit" => {
                saw_non_core_ok = true;
                buckets.skill_docs += args_toks + text_toks;
            }
            "print_check" | "print_prep" | "cad_cnc_check" | "cad_inspect_step"
            | "cad_import_step" | "cad_params" | "cad_probe" => {
                saw_non_core_ok = true;
                let has_out = args.get("out").and_then(Value::as_str).is_some();
                if has_out {
                    let out_toks = args
                        .get("out")
                        .and_then(Value::as_str)
                        .map_or(0, estimate_text_tokens);
                    buckets.exports += out_toks;
                    buckets.diagnostics_renders +=
                        args_toks.saturating_sub(out_toks) + text_toks + image_toks;
                } else {
                    buckets.diagnostics_renders += args_toks + text_toks + image_toks;
                }
            }
            "tx" => {
                buckets.diagnostics_renders += args_toks + text_toks;
            }
            _ => {
                buckets.diagnostics_renders += args_toks + text_toks + image_toks;
            }
        }
    }

    let strict_verified = (saw_strict_eval_ok || (!saw_non_strict_eval && saw_non_core_ok))
        && !saw_non_strict_eval
        && !final_watertight_bad
        && !stale_render_end
        && !stale_export_end;
    let total_direct_tokens = buckets.total();
    let estimated_cached_effective_tokens =
        total_direct_tokens + cached_prefix_replay_tokens.div_ceil(10);
    let (largest_name, largest_val) = buckets.largest();
    let largest_bucket_pct = if total_direct_tokens > 0 {
        ((largest_val as f64 / total_direct_tokens as f64) * 1000.0).round() / 10.0
    } else {
        0.0
    };

    Ok(LedgerReport {
        records,
        strict_verified,
        errors,
        retries,
        lint_fix_turns,
        inline_images,
        stale_render_end,
        stale_export_end,
        buckets,
        total_direct_tokens,
        estimated_cumulative_tokens,
        cached_prefix_replay_tokens,
        estimated_cached_effective_tokens,
        largest_bucket: largest_name.to_string(),
        largest_bucket_pct,
        tokens_per_verified_result: strict_verified.then_some(total_direct_tokens),
        cumulative_tokens_per_verified_result: strict_verified
            .then_some(estimated_cumulative_tokens),
        tool_counts,
        error_taxonomy,
        servers: servers_set.into_iter().collect(),
        skill_files,
        host_transcript: host_summary,
        token_estimator: "utf8_bytes_div_4_plus_png_area_750",
    })
}

fn compute_record_image_tokens(
    rec: &Value,
    images: usize,
    override_per_image: Option<usize>,
) -> usize {
    if images == 0 {
        return 0;
    }
    if let Some(fixed) = override_per_image {
        return images.saturating_mul(fixed);
    }
    if let Some(dims) = rec
        .get("telemetry")
        .and_then(|t| t.get("image_dims"))
        .and_then(Value::as_array)
    {
        if !dims.is_empty() {
            return dims
                .iter()
                .map(|pair| {
                    let w = pair.get(0).and_then(Value::as_u64).unwrap_or(512) as u32;
                    let h = pair.get(1).and_then(Value::as_u64).unwrap_or(512) as u32;
                    estimate_image_tokens(w, h)
                })
                .sum();
        }
    }
    images.saturating_mul(DEFAULT_VISION_TOKENS_PER_IMAGE)
}

fn split_eval_response_lines(text: &str) -> (usize, usize) {
    let mut diag = String::new();
    let mut exp = String::new();
    for line in text.lines() {
        if line.starts_with("OK exported ")
            || line.starts_with("OK drew ")
            || line.starts_with("NOTE: exported last part")
            || line.starts_with("note: scene includes ")
        {
            exp.push_str(line);
            exp.push('\n');
        } else {
            diag.push_str(line);
            diag.push('\n');
        }
    }
    (estimate_text_tokens(&diag), estimate_text_tokens(&exp))
}

fn split_export_response_lines(text: &str) -> (usize, usize) {
    let mut render = String::new();
    let mut exp = String::new();
    for line in text.lines() {
        if line.starts_with("OK rendered ") {
            render.push_str(line);
            render.push('\n');
        } else {
            exp.push_str(line);
            exp.push('\n');
        }
    }
    (estimate_text_tokens(&render), estimate_text_tokens(&exp))
}

impl LedgerReport {
    /// Convert the ledger report into compact machine-readable JSON.
    pub fn to_json_value(&self) -> Value {
        let skill_files: Vec<Value> = self
            .skill_files
            .iter()
            .map(|f| json!({ "path": f.path, "bytes": f.bytes, "tokens": f.tokens }))
            .collect();
        let host = self.host_transcript.as_ref().map(|h| {
            json!({
                "turns": h.turns,
                "doc_read_calls": h.doc_read_calls,
                "doc_read_tokens": h.doc_read_tokens,
                "api_prompt_tokens": h.api_prompt_tokens,
                "api_completion_tokens": h.api_completion_tokens,
                "api_cached_tokens": h.api_cached_tokens,
            })
        });
        let mut obj = json!({
            "records": self.records,
            "servers": self.servers,
            "strict_verified": self.strict_verified,
            "errors": self.errors,
            "retries": self.retries,
            "lint_fix_turns": self.lint_fix_turns,
            "inline_images": self.inline_images,
            "stale_render_end": self.stale_render_end,
            "stale_export_end": self.stale_export_end,
            "buckets": {
                "skill_docs": self.buckets.skill_docs,
                "script_source": self.buckets.script_source,
                "retries_after_errors": self.buckets.retries_after_errors,
                "diagnostics_renders": self.buckets.diagnostics_renders,
                "exports": self.buckets.exports,
            },
            "total_direct_tokens": self.total_direct_tokens,
            "estimated_cumulative_tokens": self.estimated_cumulative_tokens,
            "cached_prefix_replay_tokens": self.cached_prefix_replay_tokens,
            "estimated_cached_effective_tokens": self.estimated_cached_effective_tokens,
            "largest_bucket": self.largest_bucket,
            "largest_bucket_pct": self.largest_bucket_pct,
            "tokens_per_verified_result": self.tokens_per_verified_result,
            "cumulative_tokens_per_verified_result": self.cumulative_tokens_per_verified_result,
            "tool_counts": self.tool_counts,
            "error_taxonomy": self.error_taxonomy,
            "skill_files": skill_files,
            "token_estimator": self.token_estimator,
        });
        if let (Some(map), Some(h)) = (obj.as_object_mut(), host) {
            map.insert("host_transcript".into(), h);
        }
        obj
    }

    /// Format a compact human- and agent-readable ledger summary.
    pub fn format_text(&self) -> String {
        let verified = if self.strict_verified { "PASS" } else { "FAIL" };
        let mut lines = vec![
            format!(
                "TOKEN LEDGER | calls={} errors={} retries={} lint_fixes={} images={} strict_verified={verified}",
                self.records, self.errors, self.retries, self.lint_fix_turns, self.inline_images
            ),
            format!(
                "TOTAL: direct={} tok | est_cumulative={} tok (cached_90pct={} tok) | largest={} ({:.1}%)",
                self.total_direct_tokens,
                self.estimated_cumulative_tokens,
                self.estimated_cached_effective_tokens,
                self.largest_bucket,
                self.largest_bucket_pct
            ),
        ];
        for (name, toks) in self.buckets.entries() {
            let pct = if self.total_direct_tokens > 0 {
                (toks as f64 / self.total_direct_tokens as f64) * 100.0
            } else {
                0.0
            };
            lines.push(format!("  {name:<22} {toks:>7} tok ({pct:5.1}%)"));
        }
        if !self.error_taxonomy.is_empty() {
            let cats: Vec<String> = self
                .error_taxonomy
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect();
            lines.push(format!("error_taxonomy: {}", cats.join(" ")));
        }
        if let Some(ref h) = self.host_transcript {
            lines.push(format!(
                "host_transcript: turns={} api_prompt={} api_comp={} api_cached={} doc_reads={} ({} tok)",
                h.turns,
                h.api_prompt_tokens,
                h.api_completion_tokens,
                h.api_cached_tokens,
                h.doc_read_calls,
                h.doc_read_tokens
            ));
        }
        if !self.skill_files.is_empty() {
            let files: Vec<String> = self
                .skill_files
                .iter()
                .map(|f| format!("{} ({} tok)", f.path, f.tokens))
                .collect();
            lines.push(format!("skill_files: {}", files.join(", ")));
        }
        if !self.tool_counts.is_empty() {
            let tools: Vec<String> = self
                .tool_counts
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect();
            lines.push(format!("tools: {}", tools.join(" ")));
        }
        lines.join("\n")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn splits_session_into_five_buckets_and_flags_largest() {
        let log = [
            json!({
                "rec": "r1", "tool": "inspect", "rev": 0, "ms": 0.1, "ok": true,
                "stale_render": false, "stale_export": false, "images": 0,
                "args": {"topic": "curves"},
                "summary": "Sculta-Pipe // Curves",
                "text": "Sculta-Pipe // Curves: bezier(), sweep()"
            }),
            json!({
                "rec": "r2", "tool": "eval", "rev": 0, "ms": 0.4, "ok": false,
                "stale_render": false, "stale_export": false, "images": 0,
                "args": {"code": "p = box(1,1,1) | array(300, step=(2,0,0))"},
                "summary": "ERR: array count 300 exceeds limit (256)",
                "text": "ERR: array count 300 exceeds limit (256). Split into batches of 256 or use inst(proto, at=[...])"
            }),
            json!({
                "rec": "r3", "tool": "eval", "rev": 1, "ms": 2.1, "ok": true,
                "stale_render": false, "stale_export": false, "images": 1,
                "args": {"code": "p = box(4, 2, 0.4)", "out": ["part.glb", "preview.png"]},
                "summary": "OK [1.20ms] parts=1",
                "text": "OK [1.20ms] parts=1\n- p: V=8 F=6 WT=ok NM=0 B=0 g=0 vol=3.200\nOK exported 'part.glb' V=8 F=6 WT=ok NM=0 vol=3.200\nOK rendered 512x512 quad preview 'preview.png' [2.00ms]",
                "telemetry": {
                    "args_bytes": 58, "code_bytes": 18, "resp_text_bytes": 170,
                    "image_bytes": 12000, "image_dims": [[512, 512]], "is_retry": true
                }
            }),
        ]
        .iter()
        .map(Value::to_string)
        .collect::<Vec<_>>()
        .join("\n");

        let rep = analyze_jsonl(&log, &LedgerOptions::default()).expect("analyze");
        assert_eq!(rep.records, 3);
        assert_eq!(rep.errors, 1);
        assert_eq!(rep.retries, 1);
        assert_eq!(rep.inline_images, 1);
        assert!(rep.strict_verified);
        assert_eq!(rep.error_taxonomy.get("limit_hit"), Some(&1));
        assert!(rep.buckets.skill_docs > DEFAULT_MCP_SCHEMA_TOKENS);
        assert!(rep.buckets.script_source > 0);
        assert!(rep.buckets.retries_after_errors > 0);
        assert!(rep.buckets.diagnostics_renders >= 350);
        assert!(rep.buckets.exports > 0);
        assert_eq!(rep.total_direct_tokens, rep.buckets.total());
        assert!(rep.estimated_cached_effective_tokens < rep.estimated_cumulative_tokens);
        assert_eq!(rep.largest_bucket, "skill_docs");
        assert_eq!(rep.tokens_per_verified_result, Some(rep.total_direct_tokens));
    }

    #[test]
    fn tracks_lint_fix_turns_and_error_taxonomy() {
        let log = [
            json!({
                "rec": "r1", "tool": "eval", "rev": 1, "ms": 1.0, "ok": true,
                "stale_render": false, "stale_export": false, "images": 0,
                "args": {"code": "a=box(2,2,2)\nb=box(2,2,2,at=(0.5,0,0))"},
                "summary": "OK",
                "text": "OK [1.00ms] parts=2\nlint[WARN|PART_INTERSECTION]: a<->b: clash"
            }),
            json!({
                "rec": "r2", "tool": "eval", "rev": 2, "ms": 1.0, "ok": true,
                "stale_render": false, "stale_export": false, "images": 0,
                "args": {"code": "b=box(2,2,2,at=(3,0,0))"},
                "summary": "OK",
                "text": "OK [1.00ms] parts=2"
            }),
        ]
        .iter()
        .map(Value::to_string)
        .collect::<Vec<_>>()
        .join("\n");

        let rep = analyze_jsonl(&log, &LedgerOptions::default()).expect("analyze");
        assert_eq!(rep.lint_fix_turns, 1);
        assert_eq!(rep.error_taxonomy.get("lint_fix"), Some(&1));
        assert!(rep.buckets.retries_after_errors > 0);
    }

    #[test]
    fn non_strict_or_stale_session_is_not_verified() {
        let log = json!({
            "rec": "r1", "tool": "eval", "rev": 1, "ms": 1.0, "ok": true,
            "stale_render": true, "stale_export": false, "images": 0,
            "args": {"code": "p = box(1,1,1)", "strict": true},
            "summary": "OK", "text": "OK [1.00ms] parts=1\n- p: V=8 F=6 WT=ok NM=0 B=0"
        })
        .to_string();
        let rep = analyze_jsonl(&log, &LedgerOptions::default()).expect("analyze");
        assert!(!rep.strict_verified);
        assert_eq!(rep.tokens_per_verified_result, None);
    }
}
