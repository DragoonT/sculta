use serde_json::{json, Value};
use std::io::Write;
use std::process::{Command, Stdio};

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("sculta-ledger-cli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn sibling_bin(name: &str) -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_BIN_EXE_sculta"))
        .with_file_name(format!("{name}{}", std::env::consts::EXE_SUFFIX))
}

#[test]
fn ledger_cli_splits_real_mcp_journal_into_five_buckets() {
    let dir = temp_dir("mcp_flow");
    let log_path = dir.join("session.jsonl");
    let glb_path = dir.join("part.glb");
    let png_path = dir.join("preview.png");
    let disk_only_png = dir.join("disk_only.png");

    // 1. Run a real sculta-mcp session with a topic read, a limit error + retry, fused export+render, and inline=false.
    let requests = [
        json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
        json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "inspect", "arguments": {"topic": "limits"}}}),
        json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "eval", "arguments": {"code": "p = box(1,1,1) | array(300, step=(2,0,0))"}}}),
        json!({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
            "name": "eval",
            "arguments": {
                "code": "p = box(4, 2, 0.4) | cut(cyl(0.5, 1))",
                "strict": true,
                "out": [glb_path.to_str().unwrap(), png_path.to_str().unwrap()],
                "size": 128,
                "view": "iso"
            }
        }}),
        json!({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {
            "name": "export",
            "arguments": {
                "path": disk_only_png.to_str().unwrap(),
                "size": 128,
                "view": "top",
                "inline": false
            }
        }}),
    ];

    let mcp_bin = sibling_bin("sculta-mcp");
    assert!(mcp_bin.exists(), "sculta-mcp binary missing at {}", mcp_bin.display());

    let mut child = Command::new(&mcp_bin)
        .args(["--log", log_path.to_str().unwrap()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn sculta-mcp");
    {
        let stdin = child.stdin.as_mut().expect("stdin");
        for req in &requests {
            writeln!(stdin, "{req}").expect("write jsonrpc");
        }
    }
    let out = child.wait_with_output().expect("wait sculta-mcp");
    assert!(out.status.success(), "stderr={}", String::from_utf8_lossy(&out.stderr));
    let resps: Vec<Value> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("valid jsonrpc"))
        .collect();
    assert_eq!(resps.len(), 5);
    assert_eq!(resps[1]["result"]["isError"], json!(false));
    assert!(resps[1]["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("200,000"));
    assert_eq!(resps[2]["result"]["isError"], json!(true));
    assert!(
        resps[2]["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("inst(proto, at=[...])"),
        "array limit error must state the fix: {}",
        resps[2]
    );
    assert_eq!(resps[3]["result"]["isError"], json!(false));
    assert_eq!(resps[3]["result"]["content"].as_array().unwrap().len(), 2);
    // inline=false wrote the PNG to disk but omitted the inline image block (0 vision tokens).
    assert_eq!(resps[4]["result"]["isError"], json!(false));
    assert_eq!(resps[4]["result"]["content"].as_array().unwrap().len(), 1);
    assert!(disk_only_png.is_file());

    // 2. Write a synthetic host coding-agent transcript with a Read tool call & API usage.
    let transcript = dir.join("host_transcript.jsonl");
    let transcript_lines = [
        json!({
            "role": "assistant",
            "usage": {"prompt_tokens": 2400, "completion_tokens": 120, "cache_read_input_tokens": 1800},
            "content": [
                {"type": "tool_use", "id": "tu_1", "name": "Read", "input": {"file_path": "SKILL.md"}}
            ]
        }),
        json!({
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "tu_1", "content": "# Sculta Skill\nUse inst() for large counts and batch eval calls.\n"}
            ]
        }),
    ]
    .iter()
    .map(Value::to_string)
    .collect::<Vec<_>>()
    .join("\n");
    std::fs::write(&transcript, transcript_lines).expect("write transcript");

    // 3. Run `sculta ledger --json --transcript ...` against the recorded session journal.
    let skill_stub = dir.join("SKILL_stub.md");
    std::fs::write(&skill_stub, "# Skill\nUse inst() for large counts.\n").expect("write stub");

    let ledger_out = Command::new(env!("CARGO_BIN_EXE_sculta"))
        .args([
            "ledger",
            "--json",
            "--skill-file",
            skill_stub.to_str().unwrap(),
            "--transcript",
            transcript.to_str().unwrap(),
            log_path.to_str().unwrap(),
        ])
        .output()
        .expect("run sculta ledger");
    assert!(
        ledger_out.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&ledger_out.stderr)
    );
    let rep: Value = serde_json::from_slice(&ledger_out.stdout).expect("parse ledger json");
    assert_eq!(rep["records"], json!(4));
    assert_eq!(rep["errors"], json!(1));
    assert_eq!(rep["retries"], json!(1));
    // Only the first render attached inline (second used inline=false).
    assert_eq!(rep["inline_images"], json!(1));
    assert_eq!(rep["strict_verified"], json!(true));
    assert_eq!(rep["error_taxonomy"]["limit_hit"], json!(1));
    assert_eq!(rep["host_transcript"]["doc_read_calls"], json!(1));
    assert_eq!(rep["host_transcript"]["api_cached_tokens"], json!(1800));
    assert!(rep["host_transcript"]["doc_read_tokens"].as_u64().unwrap() > 0);
    for bucket in [
        "skill_docs",
        "script_source",
        "retries_after_errors",
        "diagnostics_renders",
        "exports",
    ] {
        assert!(
            rep["buckets"][bucket].as_u64().unwrap() > 0,
            "expected positive tokens in bucket '{bucket}': {rep}"
        );
    }

    // 4. Human-readable output includes taxonomy, cache estimate, and host transcript line.
    let text_out = Command::new(env!("CARGO_BIN_EXE_sculta"))
        .args(["ledger", "--transcript", transcript.to_str().unwrap(), log_path.to_str().unwrap()])
        .output()
        .expect("run sculta ledger text");
    assert!(text_out.status.success());
    let text = String::from_utf8_lossy(&text_out.stdout);
    assert!(text.contains("TOKEN LEDGER"), "{text}");
    assert!(text.contains("strict_verified=PASS"), "{text}");
    assert!(text.contains("error_taxonomy: limit_hit=1"), "{text}");
    assert!(text.contains("host_transcript:"), "{text}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn print_and_cad_mcp_servers_write_ledger_compatible_logs() {
    let dir = temp_dir("print_cad_logs");
    let print_log = dir.join("print.jsonl");
    let cad_log = dir.join("cad.jsonl");

    let print_bin = sibling_bin("sculta-print");
    let cad_bin = sibling_bin("sculta-cad");
    if print_bin.exists() {
        let mut child = Command::new(&print_bin)
            .args(["--mcp", "--log", print_log.to_str().unwrap()])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn sculta-print --mcp");
        {
            let stdin = child.stdin.as_mut().expect("stdin");
            writeln!(
                stdin,
                "{}",
                json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"print_profiles","arguments":{}}})
            )
            .unwrap();
            writeln!(
                stdin,
                "{}",
                json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"print_check","arguments":{"input":"units(\"mm\")\np = box(30,20,10,z0=0)"}}})
            )
            .unwrap();
        }
        let out = child.wait_with_output().expect("wait sculta-print");
        assert!(out.status.success(), "stderr={}", String::from_utf8_lossy(&out.stderr));
        let led = Command::new(env!("CARGO_BIN_EXE_sculta"))
            .args(["ledger", "--json", "--schema-tokens", "391", print_log.to_str().unwrap()])
            .output()
            .expect("ledger on print log");
        assert!(led.status.success());
        let rep: Value = serde_json::from_slice(&led.stdout).expect("parse print ledger");
        assert_eq!(rep["records"], json!(2));
        assert_eq!(rep["servers"], json!(["sculta-print"]));
        assert!(rep["buckets"]["skill_docs"].as_u64().unwrap() > 391);
        assert!(rep["buckets"]["diagnostics_renders"].as_u64().unwrap() > 0);
    }

    if cad_bin.exists() {
        let mut child = Command::new(&cad_bin)
            .args(["--mcp", "--log", cad_log.to_str().unwrap()])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn sculta-cad --mcp");
        {
            let stdin = child.stdin.as_mut().expect("stdin");
            writeln!(
                stdin,
                "{}",
                json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"cad_iso_fit","arguments":{"nominal_mm":20,"hole":"H7","shaft":"g6"}}})
            )
            .unwrap();
            writeln!(
                stdin,
                "{}",
                json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"cad_probe","arguments":{"input":"p = box(40,20,10)","point":[0,0,5]}}})
            )
            .unwrap();
        }
        let out = child.wait_with_output().expect("wait sculta-cad");
        assert!(out.status.success(), "stderr={}", String::from_utf8_lossy(&out.stderr));
        let led = Command::new(env!("CARGO_BIN_EXE_sculta"))
            .args(["ledger", "--json", "--schema-tokens", "500", cad_log.to_str().unwrap()])
            .output()
            .expect("ledger on cad log");
        assert!(led.status.success());
        let rep: Value = serde_json::from_slice(&led.stdout).expect("parse cad ledger");
        assert_eq!(rep["records"], json!(2));
        assert_eq!(rep["servers"], json!(["sculta-cad"]));
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn spec_limits_topic_and_spec_pipe_document_limits() {
    let core = Command::new(env!("CARGO_BIN_EXE_sculta"))
        .args(["spec"])
        .output()
        .expect("run sculta spec");
    assert!(core.status.success());
    let core_txt = String::from_utf8_lossy(&core.stdout);
    assert!(core_txt.contains("Limits:"), "{core_txt}");
    assert!(core_txt.contains("200k faces/part"), "{core_txt}");
    assert!(core_txt.contains("limits"), "{core_txt}");

    let lim = Command::new(env!("CARGO_BIN_EXE_sculta"))
        .args(["spec", "--topic", "limits"])
        .output()
        .expect("run sculta spec --topic limits");
    assert!(lim.status.success());
    let lim_txt = String::from_utf8_lossy(&lim.stdout);
    assert!(lim_txt.contains("4,096"), "{lim_txt}");
    assert!(lim_txt.contains("512"), "{lim_txt}");
    assert!(lim_txt.contains("256"), "{lim_txt}");
}
