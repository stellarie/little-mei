//! `<|call:name|>` Cartridge Swapper & Orchestrator.
//!
//! Monitors the decoded byte/symbol stream from `chat.mei`. When it detects
//! `<|call:math|>expr<|end|>` (or another registered cartridge call), it:
//! 1. Pauses `chat.mei`
//! 2. Dispatches `expr` to the specialist cartridge handler
//! 3. Injects `<|result:math|>ans<|end|>` into the stream
//! 4. Resumes `chat.mei`

use crate::patcher::{decode_stream_string, encode_stream, ControlSymbol};
use std::collections::HashMap;

/// Specialist cartridge handler trait.
pub trait SpecialistCartridge {
    fn name(&self) -> &str;
    fn invoke(&self, payload: &str) -> Result<String, String>;
}

/// Deterministic arithmetic specialist cartridge (`math.mei` / deterministic evaluator).
/// Supports `+`, `-`, `*`, `/`, unary `-`, and parentheses.
#[derive(Debug, Default)]
pub struct MathCartridge;

impl SpecialistCartridge for MathCartridge {
    fn name(&self) -> &str {
        "math"
    }

    fn invoke(&self, payload: &str) -> Result<String, String> {
        let val = eval_expr(payload.trim())?;
        if (val - val.round()).abs() < 1e-9 {
            Ok(format!("{}", val.round() as i64))
        } else {
            Ok(format!("{:.6}", val)
                .trim_end_matches('0')
                .trim_end_matches('.')
                .to_string())
        }
    }
}

/// Record of a cartridge swap event during generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwapEvent {
    pub cartridge: String,
    pub payload: String,
    pub result: String,
}

/// Cartridge Swapper orchestrating `chat.mei` and specialist cartridges.
pub struct CartridgeSwapper {
    cartridges: HashMap<String, Box<dyn SpecialistCartridge>>,
    pub swap_log: Vec<SwapEvent>,
}

impl Default for CartridgeSwapper {
    fn default() -> Self {
        let mut s = Self {
            cartridges: HashMap::new(),
            swap_log: Vec::new(),
        };
        s.register(Box::new(MathCartridge));
        s
    }
}

impl CartridgeSwapper {
    pub fn register(&mut self, cartridge: Box<dyn SpecialistCartridge>) {
        self.cartridges
            .insert(cartridge.name().to_string(), cartridge);
    }

    /// Process a decoded symbol stream from `chat.mei`, pausing on any `<|call:name|>...<|end|>`,
    /// dispatching to the specialist cartridge, injecting `<|result:name|>ans<|end|>`, and
    /// resuming `chat.mei`.
    pub fn process_stream(&mut self, symbols: &[u16]) -> Result<Vec<u16>, String> {
        let mut out = Vec::with_capacity(symbols.len() + 32);
        let mut i = 0;

        while i < symbols.len() {
            let sym = symbols[i];
            let call_info = match ControlSymbol::from_id(sym) {
                Some(ControlSymbol::CallMath) => Some(("math", ControlSymbol::ResultMath)),
                Some(ControlSymbol::CallCode) => Some(("code", ControlSymbol::ResultCode)),
                Some(ControlSymbol::CallArch) => Some(("arch", ControlSymbol::ResultArch)),
                Some(ControlSymbol::CallSearch) => Some(("search", ControlSymbol::ResultSearch)),
                _ => None,
            };

            if let Some((name, result_sym)) = call_info {
                // Copy the call tag itself into the transcript.
                out.push(sym);
                i += 1;

                // Collect payload until `<|end|>`.
                let start = i;
                while i < symbols.len() && symbols[i] != ControlSymbol::End.id() {
                    out.push(symbols[i]);
                    i += 1;
                }
                let payload_syms = &symbols[start..i];
                if i < symbols.len() && symbols[i] == ControlSymbol::End.id() {
                    out.push(ControlSymbol::End.id());
                    i += 1;
                }

                // Pause `chat.mei` -> dispatch to specialist cartridge.
                let payload_str = decode_stream_string(payload_syms);
                let handler = self
                    .cartridges
                    .get(name)
                    .ok_or_else(|| format!("no cartridge registered for '{name}'"))?;
                let answer = handler.invoke(&payload_str)?;

                self.swap_log.push(SwapEvent {
                    cartridge: name.to_string(),
                    payload: payload_str,
                    result: answer.clone(),
                });

                // Inject `<|result:name|>ans<|end|>` and resume `chat.mei`.
                out.push(result_sym.id());
                out.extend_from_slice(&encode_stream(&answer));
                out.push(ControlSymbol::End.id());
            } else {
                out.push(sym);
                i += 1;
            }
        }

        Ok(out)
    }
}

// --- Minimal recursive-descent arithmetic evaluator ---

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn parse_expr(&mut self) -> Result<f64, String> {
        let mut lhs = self.parse_term()?;
        loop {
            self.skip_ws();
            if self.pos >= self.bytes.len() {
                break;
            }
            match self.bytes[self.pos] {
                b'+' => {
                    self.pos += 1;
                    lhs += self.parse_term()?;
                }
                b'-' => {
                    self.pos += 1;
                    lhs -= self.parse_term()?;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_term(&mut self) -> Result<f64, String> {
        let mut lhs = self.parse_factor()?;
        loop {
            self.skip_ws();
            if self.pos >= self.bytes.len() {
                break;
            }
            match self.bytes[self.pos] {
                b'*' => {
                    self.pos += 1;
                    lhs *= self.parse_factor()?;
                }
                b'/' => {
                    self.pos += 1;
                    let rhs = self.parse_factor()?;
                    if rhs == 0.0 {
                        return Err("division by zero".to_string());
                    }
                    lhs /= rhs;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_factor(&mut self) -> Result<f64, String> {
        self.skip_ws();
        if self.pos >= self.bytes.len() {
            return Err("unexpected end of expression".to_string());
        }
        if self.bytes[self.pos] == b'-' {
            self.pos += 1;
            return Ok(-self.parse_factor()?);
        }
        if self.bytes[self.pos] == b'(' {
            self.pos += 1;
            let v = self.parse_expr()?;
            self.skip_ws();
            if self.pos >= self.bytes.len() || self.bytes[self.pos] != b')' {
                return Err("missing closing ')'".to_string());
            }
            self.pos += 1;
            return Ok(v);
        }
        let start = self.pos;
        while self.pos < self.bytes.len()
            && (self.bytes[self.pos].is_ascii_digit() || self.bytes[self.pos] == b'.')
        {
            self.pos += 1;
        }
        if start == self.pos {
            return Err(format!(
                "unexpected byte '{}' at pos {}",
                self.bytes[self.pos] as char, self.pos
            ));
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|e| e.to_string())?;
        s.parse::<f64>().map_err(|e| e.to_string())
    }
}

pub fn eval_expr(expr: &str) -> Result<f64, String> {
    let mut p = Parser {
        bytes: expr.as_bytes(),
        pos: 0,
    };
    let val = p.parse_expr()?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(format!("trailing characters at pos {}", p.pos));
    }
    Ok(val)
}
