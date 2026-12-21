//! Multi-turn seed conversations and JSONL writer for `--distill-chat` mode.

pub struct SeedTurn {
    pub user: &'static str,
    /// Optional `(math_expr, exact_result)` for `<|call:math|>` routing synthesis.
    pub math_route: Option<(&'static str, &'static str)>,
}

pub struct SeedConversation {
    pub category: &'static str,
    pub system: &'static str,
    pub turns: &'static [SeedTurn],
}

const SYS_CONCISE: &str = "You are a helpful, concise assistant. Answer clearly in 1-2 short sentences.";
const SYS_REASON: &str = "You are a clear, logical assistant. Explain step by step in 2-3 short sentences.";
const SYS_ROUTE: &str = "You are a concise assistant that explains calculations and code clearly in 1-2 short sentences.";

pub fn seed_conversations() -> &'static [SeedConversation] {
    &[
        // === 1. Greetings, Introductions & Multi-Turn Recall (18 conversations) ===
        SeedConversation {
            category: "recall",
            system: SYS_CONCISE,
            turns: &[
                SeedTurn { user: "Hi! My name is Stella and I'm building a tiny 100 MB AI engine in Rust. Say hello!", math_route: None },
                SeedTurn { user: "What is my name and what language am I using?", math_route: None },
                SeedTurn { user: "What is the size goal of my engine?", math_route: None },
            ],
        },
        SeedConversation {
            category: "recall",
            system: SYS_CONCISE,
            turns: &[
                SeedTurn { user: "Hello! I'm Kenji from Osaka and I collect vintage mechanical keyboards.", math_route: None },
                SeedTurn { user: "Where am I from and what do I collect?", math_route: None },
            ],
        },
        SeedConversation {
            category: "recall",
            system: SYS_CONCISE,
            turns: &[
                SeedTurn { user: "Good morning! My dog's name is Mochi and he is a 3-year-old Shiba Inu.", math_route: None },
                SeedTurn { user: "What breed is Mochi and how old is he?", math_route: None },
            ],
        },
        SeedConversation {
            category: "recall",
            system: SYS_CONCISE,
            turns: &[
                SeedTurn { user: "Hey there, I'm Elena. I'm training a small OCR model on Vulkan for my RX 6600.", math_route: None },
                SeedTurn { user: "Which GPU and graphics API am I using?", math_route: None },
                SeedTurn { user: "What kind of model am I training?", math_route: None },
            ],
        },
        SeedConversation {
            category: "recall",
            system: SYS_CONCISE,
            turns: &[
                SeedTurn { user: "Hi! Call me Marcus. My favorite coffee is an iced oat latte.", math_route: None },
                SeedTurn { user: "What should you call me and what drink do I like?", math_route: None },
            ],
        },
        SeedConversation {
            category: "recall",
            system: SYS_CONCISE,
            turns: &[
                SeedTurn { user: "I'm planning a 5-day hiking trip to Banff in September with my sister Clara.", math_route: None },
                SeedTurn { user: "Who am I traveling with, where, and in which month?", math_route: None },
            ],
        },
        SeedConversation {
            category: "recall",
            system: SYS_CONCISE,
            turns: &[
                SeedTurn { user: "Hello! I work as an embedded firmware engineer writing C++ for drones.", math_route: None },
                SeedTurn { user: "What is my job and primary programming language?", math_route: None },
            ],
        },
        SeedConversation {
            category: "recall",
            system: SYS_CONCISE,
            turns: &[
                SeedTurn { user: "My project codename is Project Aurora, and its deadline is Friday at 5 PM.", math_route: None },
                SeedTurn { user: "Remind me of the codename and deadline.", math_route: None },
            ],
        },
        SeedConversation {
            category: "recall",
            system: SYS_CONCISE,
            turns: &[
                SeedTurn { user: "Hi! I'm Nora and I'm learning Japanese and playing the cello.", math_route: None },
                SeedTurn { user: "What two hobbies did I mention?", math_route: None },
            ],
        },
        SeedConversation {
            category: "recall",
            system: SYS_CONCISE,
            turns: &[
                SeedTurn { user: "I just bought a used ThinkPad T14 with 32 GB of RAM running Linux.", math_route: None },
                SeedTurn { user: "What laptop model, RAM size, and OS did I get?", math_route: None },
            ],
        },
        SeedConversation {
            category: "recall",
            system: SYS_CONCISE,
            turns: &[
                SeedTurn { user: "Hey! I'm David. I'm baking sourdough bread with 75% hydration today.", math_route: None },
                SeedTurn { user: "What am I baking and at what hydration?", math_route: None },
            ],
        },
        SeedConversation {
            category: "recall",
            system: SYS_CONCISE,
            turns: &[
                SeedTurn { user: "My team has three services: auth in Go, billing in Python, and search in Rust.", math_route: None },
                SeedTurn { user: "Which language is used for search and which for auth?", math_route: None },
            ],
        },
        SeedConversation {
            category: "recall",
            system: SYS_CONCISE,
            turns: &[
                SeedTurn { user: "Hi! I'm Priya. I love sci-fi novels, especially Dune and Hyperion.", math_route: None },
                SeedTurn { user: "Which two books did I say I love?", math_route: None },
            ],
        },
        SeedConversation {
            category: "recall",
            system: SYS_CONCISE,
            turns: &[
                SeedTurn { user: "Remember these three groceries for me: spinach, tofu, and sesame oil.", math_route: None },
                SeedTurn { user: "What were the three groceries?", math_route: None },
            ],
        },
        SeedConversation {
            category: "recall",
            system: SYS_CONCISE,
            turns: &[
                SeedTurn { user: "I'm Leo, and my server runs on port 8080 with SQLite in WAL mode.", math_route: None },
                SeedTurn { user: "What port and database mode is my server using?", math_route: None },
            ],
        },
        SeedConversation {
            category: "recall",
            system: SYS_CONCISE,
            turns: &[
                SeedTurn { user: "Good evening! I'm Hannah and I'm painting a watercolor of Mount Fuji.", math_route: None },
                SeedTurn { user: "What medium and subject am I painting?", math_route: None },
            ],
        },
        SeedConversation {
            category: "recall",
            system: SYS_CONCISE,
            turns: &[
                SeedTurn { user: "My cat's name is Pixel and she loves sleeping on top of my router.", math_route: None },
                SeedTurn { user: "Where does Pixel like to sleep?", math_route: None },
            ],
        },
        SeedConversation {
            category: "recall",
            system: SYS_CONCISE,
            turns: &[
                SeedTurn { user: "Hi! I'm Sam. I'm building a chess engine called Mimi in pure Rust.", math_route: None },
                SeedTurn { user: "What is my chess engine called and what language is it written in?", math_route: None },
            ],
        },

        // === 2. Step-by-Step Reasoning, Comparisons & Trade-offs (18 conversations) ===
        SeedConversation {
            category: "reasoning",
            system: SYS_REASON,
            turns: &[
                SeedTurn { user: "Why does ternary quantization (-1, 0, +1) reduce memory bandwidth during LLM inference?", math_route: None },
                SeedTurn { user: "What is the main trade-off compared to FP16 weights?", math_route: None },
            ],
        },
        SeedConversation {
            category: "reasoning",
            system: SYS_REASON,
            turns: &[
                SeedTurn { user: "Why is a hash map usually O(1) for lookups while a balanced binary tree is O(log n)?", math_route: None },
                SeedTurn { user: "When would you still choose a balanced binary tree over a hash map?", math_route: None },
            ],
        },
        SeedConversation {
            category: "reasoning",
            system: SYS_REASON,
            turns: &[
                SeedTurn { user: "If all roses are flowers and some flowers fade quickly, can we conclude that some roses fade quickly?", math_route: None },
                SeedTurn { user: "Give a one-sentence counterexample to prove your answer.", math_route: None },
            ],
        },
        SeedConversation {
            category: "reasoning",
            system: SYS_REASON,
            turns: &[
                SeedTurn { user: "Why does ice float on liquid water?", math_route: None },
                SeedTurn { user: "Why is that property important for aquatic life in winter?", math_route: None },
            ],
        },
        SeedConversation {
            category: "reasoning",
            system: SYS_REASON,
            turns: &[
                SeedTurn { user: "Compare TCP and UDP in two short sentences.", math_route: None },
                SeedTurn { user: "Which one is better for live voice calls and why?", math_route: None },
            ],
        },
        SeedConversation {
            category: "reasoning",
            system: SYS_REASON,
            turns: &[
                SeedTurn { user: "Why do CPUs use L1, L2, and L3 caches instead of one giant L1 cache?", math_route: None },
                SeedTurn { user: "What happens to performance when a program has poor spatial locality?", math_route: None },
            ],
        },
        SeedConversation {
            category: "reasoning",
            system: SYS_REASON,
            turns: &[
                SeedTurn { user: "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?", math_route: None },
                SeedTurn { user: "Verify the total by adding the bat and ball prices.", math_route: None },
            ],
        },
        SeedConversation {
            category: "reasoning",
            system: SYS_REASON,
            turns: &[
                SeedTurn { user: "Why does Rust's borrow checker prevent data races at compile time?", math_route: None },
                SeedTurn { user: "What is the main cost of this guarantee for the programmer?", math_route: None },
            ],
        },
        SeedConversation {
            category: "reasoning",
            system: SYS_REASON,
            turns: &[
                SeedTurn { user: "Why does SQLite WAL mode allow concurrent readers while a writer is active?", math_route: None },
                SeedTurn { user: "What maintenance step is needed periodically in WAL mode?", math_route: None },
            ],
        },
        SeedConversation {
            category: "reasoning",
            system: SYS_REASON,
            turns: &[
                SeedTurn { user: "Why does the sky look blue during the day and red at sunset?", math_route: None },
                SeedTurn { user: "Which color of visible light scatters more strongly?", math_route: None },
            ],
        },
        SeedConversation {
            category: "reasoning",
            system: SYS_REASON,
            turns: &[
                SeedTurn { user: "Compare stack allocation and heap allocation in terms of speed and lifetime.", math_route: None },
                SeedTurn { user: "When must you use heap allocation?", math_route: None },
            ],
        },
        SeedConversation {
            category: "reasoning",
            system: SYS_REASON,
            turns: &[
                SeedTurn { user: "Three light switches outside a closed room control three bulbs inside. You can enter the room only once. How do you tell which switch controls which bulb?", math_route: None },
                SeedTurn { user: "Which physical property of incandescent bulbs makes this trick work?", math_route: None },
            ],
        },
        SeedConversation {
            category: "reasoning",
            system: SYS_REASON,
            turns: &[
                SeedTurn { user: "Why do neural networks need non-linear activation functions like SiLU or ReLU?", math_route: None },
                SeedTurn { user: "What would a 10-layer linear network collapse into?", math_route: None },
            ],
        },
        SeedConversation {
            category: "reasoning",
            system: SYS_REASON,
            turns: &[
                SeedTurn { user: "Why is KV caching essential for fast autoregressive transformer decoding?", math_route: None },
                SeedTurn { user: "What resource grows linearly as context length increases?", math_route: None },
            ],
        },
        SeedConversation {
            category: "reasoning",
            system: SYS_REASON,
            turns: &[
                SeedTurn { user: "Compare breadth-first search (BFS) and depth-first search (DFS) for finding the shortest path in an unweighted graph.", math_route: None },
                SeedTurn { user: "Which data structure does BFS use?", math_route: None },
            ],
        },
        SeedConversation {
            category: "reasoning",
            system: SYS_REASON,
            turns: &[
                SeedTurn { user: "Why does adding an index speed up database SELECT queries but slow down INSERTs?", math_route: None },
                SeedTurn { user: "Should you index every column in a table?", math_route: None },
            ],
        },
        SeedConversation {
            category: "reasoning",
            system: SYS_REASON,
            turns: &[
                SeedTurn { user: "If it takes 5 machines 5 minutes to make 5 widgets, how long does it take 100 machines to make 100 widgets?", math_route: None },
                SeedTurn { user: "Why is the answer not 100 minutes?", math_route: None },
            ],
        },
        SeedConversation {
            category: "reasoning",
            system: SYS_REASON,
            turns: &[
                SeedTurn { user: "Why is immutability helpful in concurrent programming?", math_route: None },
                SeedTurn { user: "What is one downside of immutable data structures?", math_route: None },
            ],
        },

        // === 3. Routing / Delegation (Math & Code) (14 conversations) ===
        SeedConversation {
            category: "routing",
            system: SYS_ROUTE,
            turns: &[
                SeedTurn { user: "Calculate 17 * 23 and give the final answer clearly.", math_route: Some(("17 * 23", "391")) },
                SeedTurn { user: "Now add 109 to that result.", math_route: Some(("391 + 109", "500")) },
            ],
        },
        SeedConversation {
            category: "routing",
            system: SYS_ROUTE,
            turns: &[
                SeedTurn { user: "What is 144 / 12 + 37?", math_route: Some(("144 / 12 + 37", "49")) },
                SeedTurn { user: "What is the square root of that number?", math_route: Some(("sqrt(49)", "7")) },
            ],
        },
        SeedConversation {
            category: "routing",
            system: SYS_ROUTE,
            turns: &[
                SeedTurn { user: "Compute 256 * 16.", math_route: Some(("256 * 16", "4096")) },
                SeedTurn { user: "Divide that by 64.", math_route: Some(("4096 / 64", "64")) },
            ],
        },
        SeedConversation {
            category: "routing",
            system: SYS_ROUTE,
            turns: &[
                SeedTurn { user: "A GPU has 8192 MiB of VRAM. If a model uses 2350 MiB, how much VRAM is left?", math_route: Some(("8192 - 2350", "5842")) },
                SeedTurn { user: "How many 512 MiB caches fit in the remaining VRAM?", math_route: Some(("floor(5842 / 512)", "11")) },
            ],
        },
        SeedConversation {
            category: "routing",
            system: SYS_ROUTE,
            turns: &[
                SeedTurn { user: "Convert 72 degrees Fahrenheit to Celsius using (F - 32) * 5 / 9.", math_route: Some(("(72 - 32) * 5 / 9", "22.22")) },
                SeedTurn { user: "Is that comfortable room temperature?", math_route: None },
            ],
        },
        SeedConversation {
            category: "routing",
            system: SYS_ROUTE,
            turns: &[
                SeedTurn { user: "What is 15% of 240?", math_route: Some(("0.15 * 240", "36")) },
                SeedTurn { user: "What is 240 minus that 15% discount?", math_route: Some(("240 - 36", "204")) },
            ],
        },
        SeedConversation {
            category: "routing",
            system: SYS_ROUTE,
            turns: &[
                SeedTurn { user: "If a model generates 25 tokens per second, how many tokens does it generate in 120 seconds?", math_route: Some(("25 * 120", "3000")) },
                SeedTurn { user: "How many seconds would 1000 tokens take at that speed?", math_route: Some(("1000 / 25", "40")) },
            ],
        },
        SeedConversation {
            category: "routing",
            system: SYS_ROUTE,
            turns: &[
                SeedTurn { user: "What is 2^10 + 2^8?", math_route: Some(("2^10 + 2^8", "1280")) },
                SeedTurn { user: "Subtract 280 from that.", math_route: Some(("1280 - 280", "1000")) },
            ],
        },
        SeedConversation {
            category: "routing",
            system: SYS_ROUTE,
            turns: &[
                SeedTurn { user: "Compute the area of a rectangle with width 19 and height 14.", math_route: Some(("19 * 14", "266")) },
                SeedTurn { user: "What is its perimeter?", math_route: Some(("2 * (19 + 14)", "66")) },
            ],
        },
        SeedConversation {
            category: "routing",
            system: SYS_ROUTE,
            turns: &[
                SeedTurn { user: "Give me a one-line Rust function that adds two i32 numbers.", math_route: None },
                SeedTurn { user: "How would you make it generic over any type implementing std::ops::Add?", math_route: None },
            ],
        },
        SeedConversation {
            category: "routing",
            system: SYS_ROUTE,
            turns: &[
                SeedTurn { user: "Write a short Rust snippet to sum a slice of f32 values.", math_route: None },
                SeedTurn { user: "What does it return if the slice is empty?", math_route: None },
            ],
        },
        SeedConversation {
            category: "routing",
            system: SYS_ROUTE,
            turns: &[
                SeedTurn { user: "What is 999 * 7?", math_route: Some(("999 * 7", "6993")) },
                SeedTurn { user: "Explain the mental math shortcut using 1000 * 7.", math_route: None },
            ],
        },
        SeedConversation {
            category: "routing",
            system: SYS_ROUTE,
            turns: &[
                SeedTurn { user: "A file is 48 MiB and downloads at 6 MiB/s. How many seconds does it take?", math_route: Some(("48 / 6", "8")) },
                SeedTurn { user: "How many KiB is 48 MiB?", math_route: Some(("48 * 1024", "49152")) },
            ],
        },
        SeedConversation {
            category: "routing",
            system: SYS_ROUTE,
            turns: &[
                SeedTurn { user: "What is (45 + 55) * 12?", math_route: Some(("(45 + 55) * 12", "1200")) },
                SeedTurn { user: "Divide that result by 24.", math_route: Some(("1200 / 24", "50")) },
            ],
        },
    ]
}

/// Returns true if a generated reply is clean, non-empty, and non-degenerate.
pub fn is_clean_reply(reply: &str) -> bool {
    let trimmed = reply.trim();
    if trimmed.len() < 4 {
        return false;
    }
    let total_chars = trimmed.chars().count();
    if total_chars == 0 {
        return false;
    }
    let bad_chars = trimmed
        .chars()
        .filter(|&c| c == '\u{FFFD}' || (c.is_control() && c != '\n' && c != '\t'))
        .count();
    if bad_chars * 4 > total_chars {
        return false;
    }
    // Reject obvious short-loop repetition (same 6-char chunk repeated >= 5 times)
    let bytes = trimmed.as_bytes();
    if bytes.len() >= 36 {
        let tail = &bytes[bytes.len() - 36..];
        let pat = &tail[0..6];
        let mut repeats = 0usize;
        for chunk in tail.chunks_exact(6) {
            if chunk == pat {
                repeats += 1;
            }
        }
        if repeats >= 5 {
            return false;
        }
    }
    true
}

/// Escapes a string for JSON output (without surrounding quotes).
pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

/// Formats a distilled conversation as a single JSONL line (no trailing newline).
pub fn format_conversation_jsonl(
    id: usize,
    category: &str,
    system: &str,
    turns: &[(String, String)],
) -> String {
    let mut s = String::with_capacity(512);
    s.push_str(&format!(
        "{{\"id\":{},\"category\":\"{}\",\"turns\":{},\"messages\":[{{\"role\":\"system\",\"content\":\"{}\"}}",
        id,
        json_escape(category),
        turns.len(),
        json_escape(system),
    ));
    for (u, a) in turns {
        s.push_str(&format!(
            ",{{\"role\":\"user\",\"content\":\"{}\"}},{{\"role\":\"assistant\",\"content\":\"{}\"}}",
            json_escape(u),
            json_escape(a),
        ));
    }
    s.push_str("]}");
    s
}
