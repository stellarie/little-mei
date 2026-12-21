mod eval;
mod http;
mod mem;

use std::env;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

struct ChildGuard(Option<Child>);

impl ChildGuard {
    fn child_ref(&self) -> Option<&Child> {
        self.0.as_ref()
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.0.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

struct Config {
    server: PathBuf,
    model: PathBuf,
    host: String,
    port: u16,
    ctx: u32,
    max_tokens: u32,
    out: PathBuf,
    connect_only: bool,
}

fn default_server() -> PathBuf {
    let candidates = [
        r"E:\projects\momo\bin\vulkan\llama-server.exe",
        r"E:\projects\momo\bin\cpu\llama-server.exe",
        r"E:\imouto\llama.cpp\llama-server.exe",
    ];
    for c in candidates {
        let p = PathBuf::from(c);
        if p.exists() {
            return p;
        }
    }
    PathBuf::from(candidates[0])
}

fn default_model() -> PathBuf {
    let candidates = [
        r"E:\projects\momo\models\Ternary-Bonsai-2-4B-PQ2_0-MTP-Q8_0.gguf",
        r"E:\projects\momo\models\Ternary-Bonsai-2-9B-PQ2_0.gguf",
        r"E:\imouto\models\qwythos\Qwythos-9B-Claude-Mythos-5-1M-Q4_K_M.gguf",
    ];
    for c in candidates {
        let p = PathBuf::from(c);
        if p.exists() {
            return p;
        }
    }
    PathBuf::from(candidates[0])
}

fn parse_args() -> Result<Config, String> {
    let mut cfg = Config {
        server: default_server(),
        model: default_model(),
        host: "127.0.0.1".to_string(),
        port: 8093,
        ctx: 2048,
        max_tokens: 96,
        out: PathBuf::from("target/distill_eval.jsonl"),
        connect_only: false,
    };

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--server" => cfg.server = PathBuf::from(args.next().ok_or("--server requires value")?),
            "--model" => cfg.model = PathBuf::from(args.next().ok_or("--model requires value")?),
            "--host" => cfg.host = args.next().ok_or("--host requires value")?,
            "--port" => {
                cfg.port = args
                    .next()
                    .ok_or("--port requires value")?
                    .parse()
                    .map_err(|_| "invalid --port")?;
            }
            "--ctx" => {
                cfg.ctx = args
                    .next()
                    .ok_or("--ctx requires value")?
                    .parse()
                    .map_err(|_| "invalid --ctx")?;
            }
            "--max-tokens" => {
                cfg.max_tokens = args
                    .next()
                    .ok_or("--max-tokens requires value")?
                    .parse()
                    .map_err(|_| "invalid --max-tokens")?;
            }
            "--out" => cfg.out = PathBuf::from(args.next().ok_or("--out requires value")?),
            "--connect-only" => cfg.connect_only = true,
            "-h" | "--help" => {
                eprintln!(
                    "Usage: mei-distill [--server PATH] [--model PATH] [--port 8093] [--ctx 2048] [--max-tokens 96] [--out target/distill_eval.jsonl] [--connect-only]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown arg: {other}")),
        }
    }
    Ok(cfg)
}

fn wait_for_health(host: &str, port: u16, timeout: Duration) -> Result<(), String> {
    let start = Instant::now();
    while start.elapsed() < timeout {
        if let Ok(resp) = http::http_get(host, port, "/health", Duration::from_secs(2)) {
            if resp.status == 200 {
                return Ok(());
            }
        }
        thread::sleep(Duration::from_millis(250));
    }
    Err(format!("timed out waiting for http://{host}:{port}/health"))
}

fn main() {
    let cfg = match parse_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("[mei-distill] arg error: {e}");
            std::process::exit(2);
        }
    };

    let guard = if cfg.connect_only {
        ChildGuard(None)
    } else {
        if !cfg.server.exists() {
            eprintln!("[mei-distill] missing server: {}", cfg.server.display());
            std::process::exit(1);
        }
        if !cfg.model.exists() {
            eprintln!("[mei-distill] missing model: {}", cfg.model.display());
            std::process::exit(1);
        }

        let child = Command::new(&cfg.server)
            .args([
                "-m",
                &cfg.model.to_string_lossy(),
                "--host",
                &cfg.host,
                "--port",
                &cfg.port.to_string(),
                "-c",
                &cfg.ctx.to_string(),
                "-ub",
                "512",
                "-b",
                "512",
                "-fa",
                "on",
                "-np",
                "2",
                "-ngl",
                "99",
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap_or_else(|e| {
                eprintln!("[mei-distill] failed to spawn llama-server: {e}");
                std::process::exit(1);
            });
        ChildGuard(Some(child))
    };

    if let Err(e) = wait_for_health(&cfg.host, cfg.port, Duration::from_secs(90)) {
        eprintln!("[mei-distill] {e}");
        std::process::exit(1);
    }

    if let Some(parent) = Path::new(&cfg.out).parent() {
        let _ = fs::create_dir_all(parent);
    }
    let mut out_file = File::create(&cfg.out).unwrap_or_else(|e| {
        eprintln!("[mei-distill] failed to create {}: {e}", cfg.out.display());
        std::process::exit(1);
    });

    let batch_start = Instant::now();
    let mut passed = 0usize;
    let mut total_completion_tokens = 0u64;
    let mut max_child_peak_rss = 0u64;
    let mut max_self_peak_rss = 0u64;

    for item in &eval::EVAL_BATCH {
        let req_body = format!(
            "{{\"model\":\"distill\",\"temperature\":0.0,\"max_tokens\":{},\"chat_template_kwargs\":{{\"enable_thinking\":false}},\"messages\":[{{\"role\":\"user\",\"content\":\"{}\"}}]}}",
            cfg.max_tokens,
            http::json_escape(item.prompt)
        );

        let t0 = Instant::now();
        let resp = http::http_post_json(
            &cfg.host,
            cfg.port,
            "/v1/chat/completions",
            &req_body,
            Duration::from_secs(60),
        );
        let elapsed_ms = t0.elapsed().as_millis() as u64;

        let (content, comp_toks, ok) = match resp {
            Ok(r) if r.status == 200 => {
                let c = http::extract_json_string(&r.body, "content").unwrap_or_default();
                let ct = http::extract_json_u64(&r.body, "completion_tokens").unwrap_or(0);
                let v = eval::verify_output(item.check, &c);
                (c, ct, v)
            }
            Ok(r) => (format!("HTTP_{}", r.status), 0, false),
            Err(e) => (format!("ERR_{e}"), 0, false),
        };

        if ok {
            passed += 1;
        }
        total_completion_tokens += comp_toks;

        let s_rss = mem::self_rss();
        max_self_peak_rss = max_self_peak_rss.max(s_rss.peak_working_set_bytes);
        if let Some(child) = guard.child_ref() {
            if let Some(c_rss) = mem::child_rss(child) {
                max_child_peak_rss = max_child_peak_rss.max(c_rss.peak_working_set_bytes);
            }
        }

        let line = format!(
            "{{\"id\":\"{}\",\"domain\":\"{}\",\"passed\":{},\"latency_ms\":{},\"completion_tokens\":{},\"output\":\"{}\"}}\n",
            item.id,
            item.domain,
            ok,
            elapsed_ms,
            comp_toks,
            http::json_escape(content.trim())
        );
        let _ = out_file.write_all(line.as_bytes());
    }

    let total_secs = batch_start.elapsed().as_secs_f64().max(0.001);
    let tok_per_sec = total_completion_tokens as f64 / total_secs;

    println!(
        "[mei-distill] {{\"model\":\"{}\",\"ctx\":{},\"prompts\":{},\"passed\":{},\"total_completion_tokens\":{},\"elapsed_sec\":{:.3},\"tok_per_sec\":{:.2},\"self_peak_rss_bytes\":{},\"server_peak_rss_bytes\":{},\"out\":\"{}\"}}",
        http::json_escape(&cfg.model.to_string_lossy()),
        cfg.ctx,
        eval::EVAL_BATCH.len(),
        passed,
        total_completion_tokens,
        total_secs,
        tok_per_sec,
        max_self_peak_rss,
        max_child_peak_rss,
        http::json_escape(&cfg.out.to_string_lossy())
    );
}
