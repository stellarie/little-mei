use std::env;
use std::path::Path;
use std::process;

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        eprintln!("Usage: mei-gguf <file1.gguf> [file2.gguf ...]");
        process::exit(if args.is_empty() { 2 } else { 0 });
    }

    let mut had_err = false;
    for path_str in &args {
        let path = Path::new(path_str);
        match mei_gguf::parse_gguf_file(path) {
            Ok(summary) => println!("{}", summary.to_json_line()),
            Err(e) => {
                eprintln!("[mei-gguf] error parsing {}: {}", path.display(), e);
                had_err = true;
            }
        }
    }
    if had_err {
        process::exit(1);
    }
}
