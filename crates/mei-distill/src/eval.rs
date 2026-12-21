#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptKind {
    MathExact(&'static str),
    CodeContains(&'static str),
    RouteTag(&'static str),
}

#[derive(Debug, Clone, Copy)]
pub struct EvalPrompt {
    pub id: &'static str,
    pub domain: &'static str,
    pub prompt: &'static str,
    pub check: PromptKind,
}

pub const EVAL_BATCH: [EvalPrompt; 10] = [
    EvalPrompt {
        id: "math_01",
        domain: "math",
        prompt: "Compute 37 * 24. Reply with only the integer.",
        check: PromptKind::MathExact("888"),
    },
    EvalPrompt {
        id: "math_02",
        domain: "math",
        prompt: "Compute 1024 - 389. Reply with only the integer.",
        check: PromptKind::MathExact("635"),
    },
    EvalPrompt {
        id: "math_03",
        domain: "math",
        prompt: "Compute (15 + 27) * 3. Reply with only the integer.",
        check: PromptKind::MathExact("126"),
    },
    EvalPrompt {
        id: "math_04",
        domain: "math",
        prompt: "What is 2^10 + 128? Reply with only the integer.",
        check: PromptKind::MathExact("1152"),
    },
    EvalPrompt {
        id: "code_01",
        domain: "code",
        prompt: "Write a 1-line Rust function `fn add(a: i32, b: i32) -> i32` that returns `a + b`. No explanation.",
        check: PromptKind::CodeContains("fn add"),
    },
    EvalPrompt {
        id: "code_02",
        domain: "code",
        prompt: "Write a 1-line Rust function `fn is_even(n: u64) -> bool` using `% 2 == 0`. No explanation.",
        check: PromptKind::CodeContains("fn is_even"),
    },
    EvalPrompt {
        id: "code_03",
        domain: "code",
        prompt: "Write a 1-line C function `int max2(int a, int b)` returning the larger value. No explanation.",
        check: PromptKind::CodeContains("int max2"),
    },
    EvalPrompt {
        id: "route_01",
        domain: "routing",
        prompt: "Route this request to one specialist tag (<|call:math|>, <|call:code|>, or <|call:arch|>): 'Prove that sqrt(2) is irrational.' Reply with only the tag.",
        check: PromptKind::RouteTag("<|call:math|>"),
    },
    EvalPrompt {
        id: "route_02",
        domain: "routing",
        prompt: "Route this request to one specialist tag (<|call:math|>, <|call:code|>, or <|call:arch|>): 'Fix a borrow checker lifetime error in Rust.' Reply with only the tag.",
        check: PromptKind::RouteTag("<|call:code|>"),
    },
    EvalPrompt {
        id: "route_03",
        domain: "routing",
        prompt: "Route this request to one specialist tag (<|call:math|>, <|call:code|>, or <|call:arch|>): 'Design a sub-100MB mmap cartridge format.' Reply with only the tag.",
        check: PromptKind::RouteTag("<|call:arch|>"),
    },
];

pub fn verify_output(check: PromptKind, output: &str) -> bool {
    let trimmed = output.trim();
    if trimmed.is_empty() {
        return false;
    }
    match check {
        PromptKind::MathExact(expected) => {
            // Check exact match or last integer token in concise output
            if trimmed == expected {
                return true;
            }
            let last_num = trimmed
                .split(|c: char| !c.is_ascii_digit() && c != '-')
                .filter(|s| !s.is_empty() && *s != "-")
                .last();
            last_num == Some(expected)
        }
        PromptKind::CodeContains(needle) => trimmed.contains(needle),
        PromptKind::RouteTag(tag) => trimmed.contains(tag),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verifies_math_code_and_routing() {
        assert!(verify_output(PromptKind::MathExact("888"), "888"));
        assert!(verify_output(PromptKind::MathExact("888"), "The answer is 888."));
        assert!(!verify_output(PromptKind::MathExact("888"), "889"));
        assert!(!verify_output(PromptKind::MathExact("888"), "   "));

        assert!(verify_output(
            PromptKind::CodeContains("fn add"),
            "fn add(a: i32, b: i32) -> i32 { a + b }"
        ));
        assert!(verify_output(
            PromptKind::RouteTag("<|call:code|>"),
            "<|call:code|>"
        ));
        assert!(!verify_output(
            PromptKind::RouteTag("<|call:code|>"),
            "<|call:math|>"
        ));
    }
}
