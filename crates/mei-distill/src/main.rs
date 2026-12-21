mod eval;
mod http;
mod mem;

use std::env;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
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
    concurrency: usize,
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
        r"E:\imouto\models\bonsai\Ternary-Bonsai-8B-PQ2_0.gguf",
        r"E:\imouto\models\qwythos\Qwythos-9B-Claude-Mythos-5-1M-Q4_K_M.gguf",
        r"E:\projects\momo\models\Ternary-Bonsai-2-4B-PQ2_0-MTP-Q8_0.gguf",
        r"E:\projects\momo\models\Ternary-Bonsai-2-9B-PQ2_0.gguf",
    ];
    for c in candidates {
        let p = PathBuf::from(c);
        if p.exists() {
            return p;
        }
    }
    PathBuf::from(candidates[0])
}

fn parse_args_from<I>(mut args: I) -> Result<Config, String>
where
    I: Iterator<Item = String>,
{
    let mut cfg = Config {
        server: default_server(),
        model: default_model(),
        host: "127.0.0.1".to_string(),
        port: 8093,
        ctx: 2048,
        concurrency: 4,
        max_tokens: 96,
        out: PathBuf::from("target/distill_eval.jsonl"),
        connect_only: false,
    };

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
            "--concurrency" => {
                let n: usize = args
                    .next()
                    .ok_or("--concurrency requires value")?
                    .parse()
                    .map_err(|_| "invalid --concurrency")?;
                if n == 0 {
                    return Err("--concurrency must be >= 1".to_string());
                }
                cfg.concurrency = n;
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
                    "Usage: mei-distill [--server PATH] [--model PATH] [--port 8093] [--ctx 2048] [--concurrency 4] [--max-tokens 96] [--out target/distill_eval.jsonl] [--connect-only]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown arg: {other}")),
        }
    }
    Ok(cfg)
}

fn parse_args() -> Result<Config, String> {
    parse_args_from(env::args().skip(1))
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
                &cfg.concurrency.to_string(),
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
    let results = run_batch_concurrent(
        &cfg.host,
        cfg.port,
        cfg.max_tokens,
        cfg.concurrency,
        &eval::EVAL_BATCH,
    );

    let mut passed = 0usize;
    let mut total_completion_tokens = 0u64;
    let mut total_latency_ms = 0u64;
    let mut max_latency_ms = 0u64;

    for r in &results {
        if r.passed {
            passed += 1;
        }
        total_completion_tokens += r.completion_tokens;
        total_latency_ms += r.latency_ms;
        max_latency_ms = max_latency_ms.max(r.latency_ms);

        let line = format!(
            "{{\"id\":\"{}\",\"domain\":\"{}\",\"passed\":{},\"latency_ms\":{},\"completion_tokens\":{},\"output\":\"{}\"}}\n",
            r.id,
            r.domain,
            r.passed,
            r.latency_ms,
            r.completion_tokens,
            http::json_escape(r.output.trim())
        );
        let _ = out_file.write_all(line.as_bytes());
    }

    let max_self_peak_rss = mem::self_rss().peak_working_set_bytes;
    let max_child_peak_rss = guard
        .child_ref()
        .and_then(mem::child_rss)
        .map(|s| s.peak_working_set_bytes)
        .unwrap_or(0);

    let total_secs = batch_start.elapsed().as_secs_f64().max(0.001);
    let tok_per_sec = total_completion_tokens as f64 / total_secs;
    let total_prompts = results.len();
    let pass_rate = if total_prompts > 0 {
        passed as f64 / total_prompts as f64
    } else {
        0.0
    };
    let avg_latency_ms = if total_prompts > 0 {
        total_latency_ms as f64 / total_prompts as f64
    } else {
        0.0
    };

    println!(
        "[mei-distill] {{\"model\":\"{}\",\"ctx\":{},\"concurrency\":{},\"prompts\":{},\"passed\":{},\"pass_rate\":{:.4},\"total_completion_tokens\":{},\"elapsed_sec\":{:.3},\"tok_per_sec\":{:.2},\"avg_latency_ms\":{:.1},\"max_latency_ms\":{},\"self_peak_rss_bytes\":{},\"server_peak_rss_bytes\":{},\"out\":\"{}\"}}",
        http::json_escape(&cfg.model.to_string_lossy()),
        cfg.ctx,
        cfg.concurrency,
        total_prompts,
        passed,
        pass_rate,
        total_completion_tokens,
        total_secs,
        tok_per_sec,
        avg_latency_ms,
        max_latency_ms,
        max_self_peak_rss,
        max_child_peak_rss,
        http::json_escape(&cfg.out.to_string_lossy())
    );
}

#[derive(Debug, Clone)]
struct PromptResult {
    id: &'static str,
    domain: &'static str,
    passed: bool,
    latency_ms: u64,
    completion_tokens: u64,
    output: String,
}

fn run_batch_concurrent(
    host: &str,
    port: u16,
    max_tokens: u32,
    concurrency: usize,
    batch: &'static [eval::EvalPrompt],
) -> Vec<PromptResult> {
    let n = batch.len();
    if n == 0 {
        return Vec::new();
    }
    let workers = concurrency.clamp(1, n);
    let next_idx = Arc::new(AtomicUsize::new(0));
    let slots: Arc<Mutex<Vec<Option<PromptResult>>>> = Arc::new(Mutex::new(vec![None; n]));

    let mut handles = Vec::with_capacity(workers);
    for _ in 0..workers {
        let host = host.to_string();
        let next_idx = Arc::clone(&next_idx);
        let slots = Arc::clone(&slots);
        handles.push(thread::spawn(move || loop {
            let idx = next_idx.fetch_add(1, Ordering::Relaxed);
            if idx >= n {
                break;
            }
            let item = batch[idx];
            let req_body = format!(
                "{{\"model\":\"distill\",\"temperature\":0.0,\"max_tokens\":{},\"chat_template_kwargs\":{{\"enable_thinking\":false}},\"messages\":[{{\"role\":\"user\",\"content\":\"{}\"}}]}}",
                max_tokens,
                http::json_escape(item.prompt)
            );
            let t0 = Instant::now();
            let resp = http::http_post_json(
                &host,
                port,
                "/v1/chat/completions",
                &req_body,
                Duration::from_secs(60),
            );
            let latency_ms = t0.elapsed().as_millis() as u64;

            let (output, completion_tokens, passed) = match resp {
                Ok(r) if r.status == 200 => {
                    let c = http::extract_json_string(&r.body, "content").unwrap_or_default();
                    let ct = http::extract_json_u64(&r.body, "completion_tokens").unwrap_or(0);
                    let v = eval::verify_output(item.check, &c);
                    (c, ct, v)
                }
                Ok(r) => (format!("HTTP_{}", r.status), 0, false),
                Err(e) => (format!("ERR_{e}"), 0, false),
            };

            let res = PromptResult {
                id: item.id,
                domain: item.domain,
                passed,
                latency_ms,
                completion_tokens,
                output,
            };
            if let Ok(mut guard) = slots.lock() {
                guard[idx] = Some(res);
            }
        }));
    }

    for h in handles {
        let _ = h.join();
    }

    let mut guard = slots.lock().unwrap();
    guard.drain(..).flatten().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;
    use std::net::TcpListener;

    #[test]
    fn parses_concurrency_and_explicit_paths() {
        let args = vec![
            "--model".to_string(),
            r"E:\imouto\models\bonsai\Ternary-Bonsai-8B-PQ2_0.gguf".to_string(),
            "--server".to_string(),
            r"E:\imouto\llama.cpp\llama-server.exe".to_string(),
            "--concurrency".to_string(),
            "6".to_string(),
            "--ctx".to_string(),
            "4096".to_string(),
        ];
        let cfg = parse_args_from(args.into_iter()).unwrap();
        assert_eq!(cfg.concurrency, 6);
        assert_eq!(cfg.ctx, 4096);
        assert_eq!(
            cfg.model,
            PathBuf::from(r"E:\imouto\models\bonsai\Ternary-Bonsai-8B-PQ2_0.gguf")
        );
        assert_eq!(
            cfg.server,
            PathBuf::from(r"E:\imouto\llama.cpp\llama-server.exe")
        );
    }

    #[test]
    fn runs_concurrent_slots_against_mock_http_server() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();

        let server_thread = thread::spawn(move || {
            for _ in 0..eval::EVAL_BATCH.len() {
                if let Ok((mut stream, _)) = listener.accept() {
                    thread::spawn(move || {
                        let mut buf = [0u8; 4096];
                        let n = stream.read(&mut buf).unwrap_or(0);
                        let req = String::from_utf8_lossy(&buf[..n]);
                        let answer = if req.contains("37 * 24") {
                            "888"
                        } else if req.contains("1024 - 389") {
                            "635"
                        } else if req.contains("(15 + 27) * 3") {
                            "126"
                        } else if req.contains("2^10 + 128") {
                            "1152"
                        } else if req.contains("fn add") {
                            "fn add(a: i32, b: i32) -> i32 { a + b }"
                        } else if req.contains("fn is_even") {
                            "fn is_even(n: u64) -> bool { n % 2 == 0 }"
                        } else if req.contains("int max2") {
                            "int max2(int a, int b) { return a > b ? a : b; }"
                        } else if req.contains("sqrt(2)") {
                            "<|call:math|>"
                        } else if req.contains("borrow checker") {
                            "<|call:code|>"
                        } else {
                            "<|call:arch|>"
                        };
                        let body = format!(
                            "{{\"choices\":[{{\"message\":{{\"content\":\"{}\"}}}}],\"usage\":{{\"completion_tokens\":8}}}}",
                            http::json_escape(answer)
                        );
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            body
                        );
                        let _ = stream.write_all(resp.as_bytes());
                    });
                }
            }
        });

        let results = run_batch_concurrent("127.0.0.1", port, 64, 4, &eval::EVAL_BATCH);
        server_thread.join().unwrap();

        assert_eq!(results.len(), eval::EVAL_BATCH.len());
        assert!(results.iter().all(|r| r.passed));
        assert_eq!(results.iter().map(|r| r.completion_tokens).sum::<u64>(), 80);
    }
}
