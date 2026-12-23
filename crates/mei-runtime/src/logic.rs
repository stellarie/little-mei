//! Deterministic 3-valued open-world + classical negation logic engine (`MeiLogic`).
//!
//! Zero external crates. Designed for `< 100 µs` execution and `< 64 KiB` working memory
//! with strict resource caps and a pre-seeded FDA Big-9 allergen & dietary taxonomy micro-KB.

use std::collections::{HashMap, HashSet};
use std::fmt;

pub const MAX_DSL_BYTES: usize = 4096;
pub const MAX_USER_FACTS: usize = 64;
pub const MAX_USER_RULES: usize = 32;
pub const MAX_BODY_LITERALS: usize = 4;
pub const MAX_DERIVED_FACTS: usize = 512;
pub const MAX_DEPTH: usize = 16;

/// 3-valued open-world verdict with explicit contradiction detection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogicVerdict {
    Yes,
    No,
    Unknown,
    Conflict,
}

impl LogicVerdict {
    pub fn as_str(self) -> &'static str {
        match self {
            LogicVerdict::Yes => "YES",
            LogicVerdict::No => "NO",
            LogicVerdict::Unknown => "UNKNOWN",
            LogicVerdict::Conflict => "CONFLICT",
        }
    }
}

impl fmt::Display for LogicVerdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Structured evaluation result for a `MeiLogic` program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogicResult {
    pub verdict: LogicVerdict,
    pub query: String,
    pub proof: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Term {
    Const(u16),
    Var(u16),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Atom {
    negated: bool,
    pred: u16,
    arity: u8,
    args: [Term; 2],
}

impl Atom {
    fn flip(self) -> Self {
        Self {
            negated: !self.negated,
            ..self
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct GroundFact {
    negated: bool,
    pred: u16,
    arity: u8,
    args: [u16; 2],
}

impl GroundFact {
    fn flip(self) -> Self {
        Self {
            negated: !self.negated,
            ..self
        }
    }

    fn from_atom(atom: &Atom) -> Option<Self> {
        let mut args = [0u16; 2];
        for i in 0..atom.arity as usize {
            match atom.args[i] {
                Term::Const(c) => args[i] = c,
                Term::Var(_) => return None,
            }
        }
        Some(Self {
            negated: atom.negated,
            pred: atom.pred,
            arity: atom.arity,
            args,
        })
    }
}

#[derive(Debug, Clone)]
struct Rule {
    head: Atom,
    body: Vec<Atom>,
    is_contrapositive: bool,
}

#[derive(Debug, Clone)]
enum Derivation {
    Fact,
    Kb,
    Rule {
        premises: Vec<GroundFact>,
        is_contrapositive: bool,
    },
}

struct Interner {
    to_id: HashMap<String, u16>,
    names: Vec<String>,
}

impl Interner {
    fn new() -> Self {
        Self {
            to_id: HashMap::with_capacity(128),
            names: Vec::with_capacity(128),
        }
    }

    fn intern(&mut self, s: &str) -> Result<u16, String> {
        if let Some(&id) = self.to_id.get(s) {
            return Ok(id);
        }
        if self.names.len() >= u16::MAX as usize {
            return Err("symbol table overflow".to_string());
        }
        let id = self.names.len() as u16;
        self.names.push(s.to_string());
        self.to_id.insert(s.to_string(), id);
        Ok(id)
    }

    fn name(&self, id: u16) -> &str {
        &self.names[id as usize]
    }

    fn format_fact(&self, f: &GroundFact) -> String {
        let neg = if f.negated { "!" } else { "" };
        if f.arity == 1 {
            format!("{}{}({})", neg, self.name(f.pred), self.name(f.args[0]))
        } else {
            format!(
                "{}{}({}, {})",
                neg,
                self.name(f.pred),
                self.name(f.args[0]),
                self.name(f.args[1])
            )
        }
    }
}

/// Static FDA Big-9 Allergen & Dietary Taxonomy Micro-KB.
const MICRO_KB_ISA: &[(&str, &str)] = &[
    // Shellfish
    ("shrimp", "shellfish"),
    ("prawn", "shellfish"),
    ("crab", "shellfish"),
    ("lobster", "shellfish"),
    ("clam", "shellfish"),
    ("oyster", "shellfish"),
    ("scallop", "shellfish"),
    // Dairy
    ("milk", "dairy"),
    ("cheese", "dairy"),
    ("butter", "dairy"),
    ("cream", "dairy"),
    ("whey", "dairy"),
    // Tree nuts
    ("almond", "tree_nuts"),
    ("walnut", "tree_nuts"),
    ("cashew", "tree_nuts"),
    ("pecan", "tree_nuts"),
    ("pistachio", "tree_nuts"),
    // Gluten
    ("wheat", "gluten"),
    ("barley", "gluten"),
    ("rye", "gluten"),
    ("pasta", "gluten"),
    ("bread", "gluten"),
    // Peanuts, Soy, Eggs, Sesame, Fish (FDA Big-9)
    ("peanut", "peanuts"),
    ("soy", "soy"),
    ("tofu", "soy"),
    ("edamame", "soy"),
    ("soy_sauce", "soy"),
    ("egg", "eggs"),
    ("sesame", "sesame"),
    ("tahini", "sesame"),
    ("salmon", "fish"),
    ("tuna", "fish"),
    ("cod", "fish"),
    ("anchovy", "fish"),
];

const MICRO_KB_RULES: &[&str] = &[
    "isa(X, Z) :- isa(X, Y), isa(Y, Z)",
    "unsafe(P, F) :- allergic(P, C), contains(F, C)",
    "unsafe(P, F) :- allergic(P, C), contains(F, I), isa(I, C)",
    "!eat(P, F) :- unsafe(P, F)",
];

fn is_valid_ident(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn is_var_ident(s: &str) -> bool {
    s.bytes().next().is_some_and(|b| b.is_ascii_uppercase())
}

fn parse_atom(raw: &str, interner: &mut Interner, allow_vars: bool) -> Result<Atom, String> {
    let s = raw.trim();
    if s.is_empty() {
        return Err("empty atom".to_string());
    }
    let (negated, rest) = if let Some(stripped) = s.strip_prefix('!') {
        (true, stripped.trim())
    } else {
        (false, s)
    };

    let open = rest
        .find('(')
        .ok_or_else(|| format!("missing '(' in atom `{s}`"))?;
    let close = rest
        .rfind(')')
        .ok_or_else(|| format!("missing ')' in atom `{s}`"))?;
    if close != rest.len() - 1 || close <= open + 1 {
        return Err(format!("malformed atom `{s}`"));
    }

    let pred_str = rest[..open].trim();
    if !is_valid_ident(pred_str) || is_var_ident(pred_str) {
        return Err(format!("invalid predicate `{pred_str}`"));
    }
    let pred = interner.intern(pred_str)?;

    let inner = &rest[open + 1..close];
    let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
    if parts.is_empty() || parts.len() > 2 {
        return Err(format!(
            "atom `{s}` must have 1 or 2 arguments, got {}",
            parts.len()
        ));
    }

    let mut args = [Term::Const(0); 2];
    for (i, part) in parts.iter().enumerate() {
        if !is_valid_ident(part) {
            return Err(format!("invalid term `{part}` in `{s}`"));
        }
        let id = interner.intern(part)?;
        if is_var_ident(part) {
            if !allow_vars {
                return Err(format!("variable `{part}` not allowed in ground atom `{s}`"));
            }
            args[i] = Term::Var(id);
        } else {
            args[i] = Term::Const(id);
        }
    }

    Ok(Atom {
        negated,
        pred,
        arity: parts.len() as u8,
        args,
    })
}

fn split_body_literals(body_str: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (i, ch) in body_str.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                out.push(body_str[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    let tail = body_str[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

fn parse_rule(raw: &str, interner: &mut Interner) -> Result<Rule, String> {
    let (head_str, body_str) = raw
        .split_once(":-")
        .ok_or_else(|| format!("rule missing `:-`: `{raw}`"))?;
    let head = parse_atom(head_str, interner, true)?;
    let body_parts = split_body_literals(body_str);
    if body_parts.is_empty() || body_parts.len() > MAX_BODY_LITERALS {
        return Err(format!(
            "rule must have 1..={MAX_BODY_LITERALS} body literals, got {}",
            body_parts.len()
        ));
    }
    let mut body = Vec::with_capacity(body_parts.len());
    for part in body_parts {
        body.push(parse_atom(part, interner, true)?);
    }
    Ok(Rule {
        head,
        body,
        is_contrapositive: false,
    })
}

fn make_contrapositive(rule: &Rule) -> Option<Rule> {
    if rule.body.len() != 1 {
        return None;
    }
    let new_head = rule.body[0].flip();
    let new_body_atom = rule.head.flip();

    // Ensure range-restriction: every variable in new_head must appear in new_body_atom.
    let mut body_vars = [0u16; 2];
    let mut body_var_count = 0usize;
    for i in 0..new_body_atom.arity as usize {
        if let Term::Var(v) = new_body_atom.args[i] {
            body_vars[body_var_count] = v;
            body_var_count += 1;
        }
    }
    for i in 0..new_head.arity as usize {
        if let Term::Var(v) = new_head.args[i] {
            if !body_vars[..body_var_count].contains(&v) {
                return None;
            }
        }
    }

    Some(Rule {
        head: new_head,
        body: vec![new_body_atom],
        is_contrapositive: true,
    })
}

fn unify_atom(atom: &Atom, fact: &GroundFact, env: &[(u16, u16)]) -> Option<Vec<(u16, u16)>> {
    if atom.negated != fact.negated || atom.pred != fact.pred || atom.arity != fact.arity {
        return None;
    }
    let mut next_env = env.to_vec();
    for i in 0..atom.arity as usize {
        match atom.args[i] {
            Term::Const(c) => {
                if c != fact.args[i] {
                    return None;
                }
            }
            Term::Var(v) => {
                if let Some(&(_, bound)) = next_env.iter().find(|&&(k, _)| k == v) {
                    if bound != fact.args[i] {
                        return None;
                    }
                } else {
                    next_env.push((v, fact.args[i]));
                }
            }
        }
    }
    Some(next_env)
}

fn instantiate_atom(atom: &Atom, env: &[(u16, u16)]) -> Option<GroundFact> {
    let mut args = [0u16; 2];
    for i in 0..atom.arity as usize {
        match atom.args[i] {
            Term::Const(c) => args[i] = c,
            Term::Var(v) => {
                let &(_, bound) = env.iter().find(|&&(k, _)| k == v)?;
                args[i] = bound;
            }
        }
    }
    Some(GroundFact {
        negated: atom.negated,
        pred: atom.pred,
        arity: atom.arity,
        args,
    })
}

fn match_body(
    body: &[Atom],
    idx: usize,
    env: &[(u16, u16)],
    facts: &[GroundFact],
    chosen: &mut Vec<GroundFact>,
    out: &mut Vec<(Vec<(u16, u16)>, Vec<GroundFact>)>,
) {
    if idx == body.len() {
        out.push((env.to_vec(), chosen.clone()));
        return;
    }
    let lit = &body[idx];
    for &f in facts {
        if let Some(next_env) = unify_atom(lit, &f, env) {
            chosen.push(f);
            match_body(body, idx + 1, &next_env, facts, chosen, out);
            chosen.pop();
        }
    }
}

fn collect_proof(
    target: GroundFact,
    derivations: &HashMap<GroundFact, Derivation>,
    interner: &Interner,
    visited: &mut HashSet<GroundFact>,
    steps: &mut Vec<String>,
) {
    if !visited.insert(target) {
        return;
    }
    if let Some(deriv) = derivations.get(&target) {
        match deriv {
            Derivation::Fact => {
                steps.push(format!("fact {}", interner.format_fact(&target)));
            }
            Derivation::Kb => {
                steps.push(format!("kb {}", interner.format_fact(&target)));
            }
            Derivation::Rule {
                premises,
                is_contrapositive,
            } => {
                for &p in premises {
                    collect_proof(p, derivations, interner, visited, steps);
                }
                let lhs: Vec<String> = premises.iter().map(|p| interner.format_fact(p)).collect();
                let tag = if *is_contrapositive { " [MT]" } else { "" };
                steps.push(format!(
                    "{} => {}{}",
                    lhs.join(" & "),
                    interner.format_fact(&target),
                    tag
                ));
            }
        }
    }
}

/// Evaluates a `MeiLogic` program and returns a structured [`LogicResult`].
pub fn evaluate_logic(src: &str) -> Result<LogicResult, String> {
    if src.len() > MAX_DSL_BYTES {
        return Err(format!(
            "MeiLogic program {} bytes exceeds {MAX_DSL_BYTES} byte cap",
            src.len()
        ));
    }

    let mut interner = Interner::new();
    let mut facts: Vec<GroundFact> = Vec::with_capacity(128);
    let mut derivations: HashMap<GroundFact, Derivation> = HashMap::with_capacity(128);
    let mut rules: Vec<Rule> = Vec::with_capacity(64);

    // 1. Pre-seed static FDA Big-9 Allergen & Dietary Taxonomy Micro-KB.
    let isa_pred = interner.intern("isa")?;
    for &(sub, sup) in MICRO_KB_ISA {
        let a = interner.intern(sub)?;
        let b = interner.intern(sup)?;
        let gf = GroundFact {
            negated: false,
            pred: isa_pred,
            arity: 2,
            args: [a, b],
        };
        if !derivations.contains_key(&gf) {
            derivations.insert(gf, Derivation::Kb);
            facts.push(gf);
        }
    }
    for &rule_src in MICRO_KB_RULES {
        let r = parse_rule(rule_src, &mut interner)?;
        if let Some(cp) = make_contrapositive(&r) {
            rules.push(cp);
        }
        rules.push(r);
    }

    // 2. Parse user DSL statements (separated by newline or semicolon).
    let mut user_facts = 0usize;
    let mut user_rules = 0usize;
    let mut query: Option<GroundFact> = None;

    for raw_line in src.lines() {
        let line_no_comment = raw_line
            .split("//")
            .next()
            .unwrap_or("")
            .split('#')
            .next()
            .unwrap_or("");
        for stmt_raw in line_no_comment.split(';') {
            let stmt = stmt_raw.trim();
            if stmt.is_empty() {
                continue;
            }
            if let Some(rest) = stmt.strip_prefix("fact:") {
                user_facts += 1;
                if user_facts > MAX_USER_FACTS {
                    return Err(format!("exceeded max {MAX_USER_FACTS} user facts"));
                }
                let atom = parse_atom(rest, &mut interner, false)?;
                let gf = GroundFact::from_atom(&atom).ok_or("fact must be ground")?;
                if !derivations.contains_key(&gf) {
                    derivations.insert(gf, Derivation::Fact);
                    facts.push(gf);
                }
            } else if let Some(rest) = stmt.strip_prefix("rule:") {
                user_rules += 1;
                if user_rules > MAX_USER_RULES {
                    return Err(format!("exceeded max {MAX_USER_RULES} user rules"));
                }
                let r = parse_rule(rest, &mut interner)?;
                if let Some(cp) = make_contrapositive(&r) {
                    rules.push(cp);
                }
                rules.push(r);
            } else if let Some(rest) = stmt.strip_prefix("query:") {
                let q_str = rest.trim().strip_prefix('?').unwrap_or(rest.trim());
                let atom = parse_atom(q_str, &mut interner, false)?;
                query = Some(GroundFact::from_atom(&atom).ok_or("query must be ground")?);
            } else if let Some(rest) = stmt.strip_prefix('?') {
                let atom = parse_atom(rest, &mut interner, false)?;
                query = Some(GroundFact::from_atom(&atom).ok_or("query must be ground")?);
            } else if stmt.contains(":-") {
                user_rules += 1;
                if user_rules > MAX_USER_RULES {
                    return Err(format!("exceeded max {MAX_USER_RULES} user rules"));
                }
                let r = parse_rule(stmt, &mut interner)?;
                if let Some(cp) = make_contrapositive(&r) {
                    rules.push(cp);
                }
                rules.push(r);
            } else {
                user_facts += 1;
                if user_facts > MAX_USER_FACTS {
                    return Err(format!("exceeded max {MAX_USER_FACTS} user facts"));
                }
                let atom = parse_atom(stmt, &mut interner, false)?;
                let gf = GroundFact::from_atom(&atom).ok_or("fact must be ground")?;
                if !derivations.contains_key(&gf) {
                    derivations.insert(gf, Derivation::Fact);
                    facts.push(gf);
                }
            }
        }
    }

    let target = query.ok_or_else(|| "MeiLogic program missing `query: ?...`".to_string())?;

    // 3. Forward-chaining fixpoint up to MAX_DEPTH and MAX_DERIVED_FACTS.
    let mut derived_count = 0usize;
    for _depth in 0..MAX_DEPTH {
        let mut newly_derived: Vec<(GroundFact, Derivation)> = Vec::new();
        for rule in &rules {
            let mut matches = Vec::new();
            let mut chosen = Vec::with_capacity(rule.body.len());
            match_body(&rule.body, 0, &[], &facts, &mut chosen, &mut matches);
            for (env, premises) in matches {
                if let Some(head_fact) = instantiate_atom(&rule.head, &env) {
                    if !derivations.contains_key(&head_fact)
                        && !newly_derived.iter().any(|(f, _)| *f == head_fact)
                    {
                        newly_derived.push((
                            head_fact,
                            Derivation::Rule {
                                premises,
                                is_contrapositive: rule.is_contrapositive,
                            },
                        ));
                        if derived_count + newly_derived.len() >= MAX_DERIVED_FACTS {
                            break;
                        }
                    }
                }
            }
            if derived_count + newly_derived.len() >= MAX_DERIVED_FACTS {
                break;
            }
        }

        if newly_derived.is_empty() {
            break;
        }
        for (f, d) in newly_derived {
            derivations.insert(f, d);
            facts.push(f);
            derived_count += 1;
        }
        if derived_count >= MAX_DERIVED_FACTS {
            break;
        }
    }

    // 4. 3-valued open-world + classical negation verdict.
    let neg_target = target.flip();
    let has_pos = derivations.contains_key(&target);
    let has_neg = derivations.contains_key(&neg_target);

    let mut proof = Vec::new();
    let mut visited = HashSet::new();
    let verdict = match (has_pos, has_neg) {
        (true, true) => {
            collect_proof(target, &derivations, &interner, &mut visited, &mut proof);
            collect_proof(neg_target, &derivations, &interner, &mut visited, &mut proof);
            LogicVerdict::Conflict
        }
        (true, false) => {
            collect_proof(target, &derivations, &interner, &mut visited, &mut proof);
            LogicVerdict::Yes
        }
        (false, true) => {
            collect_proof(neg_target, &derivations, &interner, &mut visited, &mut proof);
            LogicVerdict::No
        }
        (false, false) => LogicVerdict::Unknown,
    };

    Ok(LogicResult {
        verdict,
        query: interner.format_fact(&target),
        proof,
    })
}

/// Evaluates a `MeiLogic` DSL program and formats `VERDICT=<V> | PROOF: <steps>`.
pub fn evaluate_logic_prog(src: &str) -> Result<String, String> {
    let res = evaluate_logic(src)?;
    if res.proof.is_empty() {
        Ok(format!("VERDICT={} | PROOF: none", res.verdict))
    } else {
        Ok(format!(
            "VERDICT={} | PROOF: {}",
            res.verdict,
            res.proof.join(" ; ")
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modus_ponens_chain() {
        let prog = "\
            fact: human(socrates);
            rule: mortal(X) :- human(X);
            query: ?mortal(socrates)
        ";
        let res = evaluate_logic(prog).expect("eval modus ponens");
        assert_eq!(res.verdict, LogicVerdict::Yes);
        assert!(!res.proof.is_empty());
        let formatted = evaluate_logic_prog(prog).expect("format");
        assert!(formatted.starts_with("VERDICT=YES | PROOF: "));
    }

    #[test]
    fn modus_tollens_contrapositive() {
        let prog = "\
            fact: !wet(ground);
            rule: wet(X) :- rained(X);
            query: ?rained(ground)
        ";
        let res = evaluate_logic(prog).expect("eval modus tollens");
        assert_eq!(res.verdict, LogicVerdict::No);
        assert!(
            res.proof.iter().any(|s| s.contains("[MT]")),
            "expected [MT] contrapositive step in proof: {:?}",
            res.proof
        );
    }

    #[test]
    fn open_world_unknown() {
        let prog = "\
            fact: bird(tweety);
            rule: flies(X) :- penguin(X);
            query: ?flies(tweety)
        ";
        let res = evaluate_logic(prog).expect("eval open-world unknown");
        assert_eq!(res.verdict, LogicVerdict::Unknown);
        assert!(res.proof.is_empty());
        let formatted = evaluate_logic_prog(prog).expect("format");
        assert_eq!(formatted, "VERDICT=UNKNOWN | PROOF: none");
    }

    #[test]
    fn classical_negation_conflict() {
        let prog = "\
            fact: safe(tea);
            fact: !safe(tea);
            query: ?safe(tea)
        ";
        let res = evaluate_logic(prog).expect("eval conflict");
        assert_eq!(res.verdict, LogicVerdict::Conflict);
        assert!(res.proof.len() >= 2);
    }

    #[test]
    fn fda_big9_allergen_shellfish_denial() {
        let prog = "\
            fact: allergic(ren, shellfish);
            fact: contains(shrimp_dumplings, shrimp);
            query: ?eat(ren, shrimp_dumplings)
        ";
        let res = evaluate_logic(prog).expect("eval allergen denial");
        assert_eq!(res.verdict, LogicVerdict::No);
        let formatted = evaluate_logic_prog(prog).expect("format");
        assert!(
            formatted.starts_with("VERDICT=NO | PROOF: "),
            "unexpected output: {formatted}"
        );
        assert!(formatted.contains("isa(shrimp, shellfish)"));
        assert!(formatted.contains("!eat(ren, shrimp_dumplings)"));
    }

    #[test]
    fn transitive_isa_taxonomy() {
        let prog = "\
            fact: isa(tiger_shrimp, shrimp);
            fact: allergic(ren, shellfish);
            fact: contains(roll, tiger_shrimp);
            query: ?eat(ren, roll)
        ";
        let res = evaluate_logic(prog).expect("eval transitive isa");
        assert_eq!(res.verdict, LogicVerdict::No);
    }

    #[test]
    fn resource_cap_rejects_oversized_dsl() {
        let big = "a".repeat(MAX_DSL_BYTES + 1);
        let err = evaluate_logic_prog(&big).unwrap_err();
        assert!(err.contains("exceeds"));
    }
}
