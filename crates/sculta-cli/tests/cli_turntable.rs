//! Regression for #140: `sculta render --turntable N --out <dir>` writes N numbered PNG frames.
use std::io::Write;
use std::process::{Command, Stdio};

#[test]
fn cli_render_turntable_writes_numbered_png_frames() {
    let dir = std::env::temp_dir().join(format!("sculta140-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut child = Command::new(env!("CARGO_BIN_EXE_sculta"))
        .args([
            "render",
            "--turntable",
            "4",
            "--size",
            "128",
            "--out",
            dir.to_str().expect("utf8"),
            "-",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn sculta");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(b"p = box(2, 1, 1) | mat(\"steel\", color=(0.5, 0.7, 0.9))\n")
        .expect("write stdin");
    let out = child.wait_with_output().expect("wait");
    assert!(
        out.status.success(),
        "turntable failed: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    for i in 0..4 {
        let p = dir.join(format!("frame_{i:04}.png"));
        let bytes = std::fs::read(&p).unwrap_or_else(|e| panic!("missing {}: {e}", p.display()));
        assert!(bytes.len() > 64 && bytes.starts_with(&[137, 80, 78, 71, 13, 10, 26, 10]));
    }
    let _ = std::fs::remove_dir_all(&dir);
}
