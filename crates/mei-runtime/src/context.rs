//! Zero-dependency 4-tier 640K ContextManager (L0/L1/L2/L3), Typed L1 State,
//! 3-slot `$ans` numeric register, and inline `<|mem|>` delta micro-tags.
//!
//! Uses `mei_core::trie::CompactTrie` for exact native token counts and
//! `TOK_MEM` (`271`, `<|mem|>`) / `TOK_END` (`261`, `<|end|>`) control tokens.

use std::collections::{HashMap, HashSet, VecDeque};

use mei_core::trie::{CompactTrie, TOK_END, TOK_MEM};

/// Default L0 physical KV budget in native `CompactTrie` tokens.
pub const DEFAULT_PHYSICAL_CTX: usize = 2_048;
/// Default L3 logical archive capacity (`640K` = 655,360 logical tokens).
pub const DEFAULT_LOGICAL_CTX: usize = 655_360;
/// Maximum tokens injected on demand from L3 recall.
pub const DEFAULT_L3_INJECT_MAX_TOKENS: usize = 192;
/// Hard byte cap for L3 archive text so total L3 memory stays `< 6 MiB`.
pub const DEFAULT_L3_MAX_BYTES: usize = 4 * 1024 * 1024;
/// Maximum byte budget for L2 rolling episodic summary.
pub const L2_SUMMARY_MAX_BYTES: usize = 2_048;
/// L0 hysteresis compaction high-water mark (% of L0 cap).
pub const L0_HIGH_WATER_PCT: usize = 85;
/// L0 hysteresis compaction low-water target (% of L0 cap).
pub const L0_LOW_WATER_PCT: usize = 60;

/// Native `little-mei` turn roles (no ChatML `<|im_start|>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurnRole {
    System,
    User,
    Assistant,
    Mem,
    ToolMath,
    ToolCode,
    ToolArch,
}

impl TurnRole {
    pub fn open_tag(&self) -> &'static str {
        match self {
            TurnRole::System => "<|sys|>",
            TurnRole::User => "<|user|>",
            TurnRole::Assistant => "<|assistant|>",
            TurnRole::Mem => "<|mem|>",
            TurnRole::ToolMath => "<|result:math|>",
            TurnRole::ToolCode => "<|result:code|>",
            TurnRole::ToolArch => "<|result:arch|>",
        }
    }

    pub fn short_label(&self) -> &'static str {
        match self {
            TurnRole::System => "sys",
            TurnRole::User => "usr",
            TurnRole::Assistant => "ast",
            TurnRole::Mem => "mem",
            TurnRole::ToolMath => "math",
            TurnRole::ToolCode => "code",
            TurnRole::ToolArch => "arch",
        }
    }
}

/// A single turn stored in L0 active context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Turn {
    pub id: usize,
    pub role: TurnRole,
    pub content: String,
    pub token_count: usize,
}

impl Turn {
    pub fn format_block(&self) -> String {
        format!("{}{}<|end|>", self.role.open_tag(), self.content)
    }
}

/// Typed value stored in L1 pinned working memory.
#[derive(Debug, Clone, PartialEq)]
pub enum L1Value {
    Entity(String),
    Text(String),
    Number(f64),
    Predicate(String),
}

impl L1Value {
    pub fn format_compact(&self) -> String {
        match self {
            L1Value::Entity(s) => s.clone(),
            L1Value::Text(s) => s.clone(),
            L1Value::Number(v) => format_number(*v),
            L1Value::Predicate(s) => s.clone(),
        }
    }

    pub fn type_tag(&self) -> &'static str {
        match self {
            L1Value::Entity(_) => "ent",
            L1Value::Text(_) => "txt",
            L1Value::Number(_) => "num",
            L1Value::Predicate(_) => "pred",
        }
    }
}

/// A single pinned fact in L1.
#[derive(Debug, Clone, PartialEq)]
pub struct L1Fact {
    pub key: String,
    pub value: L1Value,
    pub turn_id: usize,
}

/// L1 typed working memory + 3-slot numeric register (`$ans`, `$ans1`, `$ans2`).
#[derive(Debug, Clone)]
pub struct TypedL1Store {
    facts: Vec<L1Fact>,
    cap_tokens: usize,
    /// Most recent math result (`$ans`).
    ans: Option<f64>,
    /// Previous math result (`$ans1`).
    ans1: Option<f64>,
    /// Second previous math result (`$ans2`).
    ans2: Option<f64>,
}

impl TypedL1Store {
    pub fn new(cap_tokens: usize) -> Self {
        Self {
            facts: Vec::new(),
            cap_tokens: cap_tokens.max(16),
            ans: None,
            ans1: None,
            ans2: None,
        }
    }

    pub fn cap_tokens(&self) -> usize {
        self.cap_tokens
    }

    pub fn len(&self) -> usize {
        self.facts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.facts.is_empty()
    }

    pub fn facts(&self) -> &[L1Fact] {
        &self.facts
    }

    pub fn ans(&self) -> Option<f64> {
        self.ans
    }

    pub fn ans1(&self) -> Option<f64> {
        self.ans1
    }

    pub fn ans2(&self) -> Option<f64> {
        self.ans2
    }

    /// Upsert a typed fact by key, returning its inline `<|mem|>key=val<|end|>` delta tag.
    pub fn pin(&mut self, key: impl Into<String>, value: L1Value, turn_id: usize) -> String {
        let key = key.into();
        let val_str = value.format_compact();
        if let Some(existing) = self.facts.iter_mut().find(|f| f.key == key) {
            existing.value = value;
            existing.turn_id = turn_id;
        } else {
            self.facts.push(L1Fact {
                key: key.clone(),
                value,
                turn_id,
            });
        }
        Self::format_delta_tag(&key, &val_str)
    }

    pub fn get(&self, key: &str) -> Option<&L1Fact> {
        self.facts.iter().find(|f| f.key == key)
    }

    pub fn unpin(&mut self, key: &str) -> bool {
        let before = self.facts.len();
        self.facts.retain(|f| f.key != key);
        self.facts.len() != before
    }

    /// Shift the 3-slot numeric register (`ans2 <- ans1 <- ans <- val`) and return
    /// the inline delta micro-tag `<|mem|>ans=<val><|end|>` (zero KV reset per turn).
    pub fn record_math_result(&mut self, val: f64) -> String {
        self.ans2 = self.ans1;
        self.ans1 = self.ans;
        self.ans = Some(val);
        Self::format_delta_tag("ans", &format_number(val))
    }

    /// Deterministically substitute `$ans`, `$ans1`, and `$ans2` in `expr`.
    pub fn resolve_ans_vars(&self, expr: &str) -> String {
        let bytes = expr.as_bytes();
        let mut out = String::with_capacity(expr.len() + 16);
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'$' {
                let rest = &expr[i..];
                if rest.starts_with("$ans2") && !is_ident_char(bytes.get(i + 5).copied()) {
                    if let Some(v) = self.ans2 {
                        out.push_str(&format_number(v));
                        i += 5;
                        continue;
                    }
                } else if rest.starts_with("$ans1") && !is_ident_char(bytes.get(i + 5).copied()) {
                    if let Some(v) = self.ans1 {
                        out.push_str(&format_number(v));
                        i += 5;
                        continue;
                    }
                } else if rest.starts_with("$ans") && !is_ident_char(bytes.get(i + 4).copied()) {
                    if let Some(v) = self.ans {
                        out.push_str(&format_number(v));
                        i += 4;
                        continue;
                    }
                }
            }
            let ch = expr[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
        out
    }

    /// Format a single inline delta micro-tag (`<|mem|>k=v<|end|>`).
    pub fn format_delta_tag(key: &str, value: &str) -> String {
        format!("<|mem|>{}={}<|end|>", key, value)
    }

    /// Encode a single inline delta micro-tag directly to native token IDs using `TOK_MEM` and `TOK_END`.
    pub fn encode_delta_tag(trie: &CompactTrie, key: &str, value: &str) -> Vec<u16> {
        let body = format!("{}={}", key, value);
        let mut toks = Vec::with_capacity(body.len() + 2);
        toks.push(TOK_MEM);
        toks.extend_from_slice(&trie.encode(body.as_bytes()));
        toks.push(TOK_END);
        toks
    }

    /// Format the full L1 block for prefix rebuilds.
    pub fn format_block(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        for f in &self.facts {
            parts.push(format!("{}={}", f.key, f.value.format_compact()));
        }
        if let Some(v) = self.ans {
            parts.push(format!("ans={}", format_number(v)));
        }
        if let Some(v) = self.ans1 {
            parts.push(format!("ans1={}", format_number(v)));
        }
        if let Some(v) = self.ans2 {
            parts.push(format!("ans2={}", format_number(v)));
        }
        if parts.is_empty() {
            String::new()
        } else {
            format!("<|mem|>{}<|end|>", parts.join(";"))
        }
    }

    pub fn token_count(&self, trie: &CompactTrie) -> usize {
        let block = self.format_block();
        if block.is_empty() {
            0
        } else {
            trie.encode(block.as_bytes()).len()
        }
    }

    pub fn clear(&mut self) {
        self.facts.clear();
        self.ans = None;
        self.ans1 = None;
        self.ans2 = None;
    }
}

/// One compacted turn summary in L2.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Episode {
    pub turn_id: usize,
    pub role: TurnRole,
    pub summary: String,
    pub token_count: usize,
}

/// L2 rolling 1-line episodic ledger of compacted turns.
#[derive(Debug, Clone)]
pub struct EpisodicLedger {
    episodes: VecDeque<Episode>,
    cap_tokens: usize,
    max_bytes: usize,
    total_tokens: usize,
    total_bytes: usize,
}

impl EpisodicLedger {
    pub fn new(cap_tokens: usize, max_bytes: usize) -> Self {
        Self {
            episodes: VecDeque::new(),
            cap_tokens: cap_tokens.max(16),
            max_bytes: max_bytes.max(128),
            total_tokens: 0,
            total_bytes: 0,
        }
    }

    pub fn push_turn(&mut self, turn: &Turn, trie: &CompactTrie) {
        let one_line = collapse_one_line(&turn.content, 96);
        let summary = format!("#{} {}: {}", turn.id, turn.role.short_label(), one_line);
        let token_count = trie.encode(summary.as_bytes()).len().max(1);
        let bytes = summary.len();
        self.total_tokens += token_count;
        self.total_bytes += bytes;
        self.episodes.push_back(Episode {
            turn_id: turn.id,
            role: turn.role,
            summary,
            token_count,
        });
        while self.episodes.len() > 1
            && (self.total_tokens > self.cap_tokens || self.total_bytes > self.max_bytes)
        {
            if let Some(evicted) = self.episodes.pop_front() {
                self.total_tokens = self.total_tokens.saturating_sub(evicted.token_count);
                self.total_bytes = self.total_bytes.saturating_sub(evicted.summary.len());
            }
        }
    }

    pub fn format_block(&self) -> String {
        if self.episodes.is_empty() {
            return String::new();
        }
        let joined: Vec<&str> = self.episodes.iter().map(|e| e.summary.as_str()).collect();
        format!("<|mem|>L2: {}<|end|>", joined.join(" | "))
    }

    pub fn len(&self) -> usize {
        self.episodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.episodes.is_empty()
    }

    pub fn total_tokens(&self) -> usize {
        self.total_tokens
    }

    pub fn cap_tokens(&self) -> usize {
        self.cap_tokens
    }

    pub fn clear(&mut self) {
        self.episodes.clear();
        self.total_tokens = 0;
        self.total_bytes = 0;
    }
}

/// An archived turn in L3.
#[derive(Debug, Clone)]
struct ArchivedTurn {
    turn_id: usize,
    role: TurnRole,
    content: String,
    token_count: usize,
    doc_len: usize,
}

/// A scored recall hit from L3.
#[derive(Debug, Clone, PartialEq)]
pub struct RecallHit {
    pub turn_id: usize,
    pub role: TurnRole,
    pub snippet: String,
    pub token_count: usize,
    pub score: f32,
}

/// L3 compact 640K turn archive with lightweight BM25/keyword recall (`< 6 MiB` RAM).
#[derive(Debug, Clone)]
pub struct TurnArchive {
    entries: VecDeque<ArchivedTurn>,
    /// Inverted index: lowercase term -> list of `(turn_id, term_freq)`.
    postings: HashMap<String, Vec<(usize, u16)>>,
    logical_ctx: usize,
    max_bytes: usize,
    total_tokens: usize,
    total_bytes: usize,
    total_doc_len: usize,
}

impl TurnArchive {
    pub fn new(logical_ctx: usize, max_bytes: usize) -> Self {
        Self {
            entries: VecDeque::new(),
            postings: HashMap::new(),
            logical_ctx: logical_ctx.max(256),
            max_bytes: max_bytes.max(4096),
            total_tokens: 0,
            total_bytes: 0,
            total_doc_len: 0,
        }
    }

    pub fn push(&mut self, turn_id: usize, role: TurnRole, content: String, token_count: usize) {
        let mut tf: HashMap<String, u16> = HashMap::new();
        let mut doc_len = 0usize;
        for term in tokenize_keywords(&content) {
            doc_len += 1;
            let e = tf.entry(term).or_insert(0);
            *e = e.saturating_add(1);
        }

        for (term, freq) in tf {
            self.postings.entry(term).or_default().push((turn_id, freq));
        }

        let bytes = content.len();
        self.total_tokens += token_count;
        self.total_bytes += bytes;
        self.total_doc_len += doc_len;
        self.entries.push_back(ArchivedTurn {
            turn_id,
            role,
            content,
            token_count,
            doc_len,
        });

        self.enforce_limits();
    }

    fn enforce_limits(&mut self) {
        let mut evicted_ids: Vec<usize> = Vec::new();
        while self.entries.len() > 1
            && (self.total_tokens > self.logical_ctx || self.total_bytes > self.max_bytes)
        {
            if let Some(old) = self.entries.pop_front() {
                self.total_tokens = self.total_tokens.saturating_sub(old.token_count);
                self.total_bytes = self.total_bytes.saturating_sub(old.content.len());
                self.total_doc_len = self.total_doc_len.saturating_sub(old.doc_len);
                evicted_ids.push(old.turn_id);
            }
        }
        if !evicted_ids.is_empty() {
            let min_live_id = self.entries.front().map(|e| e.turn_id).unwrap_or(usize::MAX);
            self.postings.retain(|_, list| {
                list.retain(|&(id, _)| id >= min_live_id);
                !list.is_empty()
            });
        }
    }

    /// Lightweight BM25 + recency recall bounded to `max_tokens` native tokens.
    pub fn recall(
        &self,
        query: &str,
        limit: usize,
        max_tokens: usize,
        trie: &CompactTrie,
    ) -> Vec<RecallHit> {
        if self.entries.is_empty() || limit == 0 || max_tokens == 0 {
            return Vec::new();
        }
        let q_terms: Vec<String> = {
            let mut seen = HashSet::new();
            tokenize_keywords(query)
                .into_iter()
                .filter(|t| seen.insert(t.clone()))
                .collect()
        };
        if q_terms.is_empty() {
            return Vec::new();
        }

        let n_docs = self.entries.len() as f32;
        let avg_dl = (self.total_doc_len as f32 / n_docs).max(1.0);
        let k1 = 1.2f32;
        let b = 0.75f32;

        // Build lookup from turn_id -> index in VecDeque
        let mut id_to_idx: HashMap<usize, usize> = HashMap::with_capacity(self.entries.len());
        for (idx, e) in self.entries.iter().enumerate() {
            id_to_idx.insert(e.turn_id, idx);
        }

        let mut scores: HashMap<usize, f32> = HashMap::new();
        for term in &q_terms {
            if let Some(postings) = self.postings.get(term) {
                let df = postings.len() as f32;
                let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.0);
                for &(turn_id, tf) in postings {
                    if let Some(&idx) = id_to_idx.get(&turn_id) {
                        let dl = self.entries[idx].doc_len.max(1) as f32;
                        let tf_f = tf as f32;
                        let denom = tf_f + k1 * (1.0 - b + b * (dl / avg_dl));
                        let bm25 = idf * ((tf_f * (k1 + 1.0)) / denom);
                        *scores.entry(idx).or_insert(0.0) += bm25;
                    }
                }
            }
        }

        let mut ranked: Vec<(usize, f32)> = scores
            .into_iter()
            .map(|(idx, s)| {
                let recency = 1.0 + 0.05 * ((idx + 1) as f32 / n_docs);
                (idx, s * recency)
            })
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| b.0.cmp(&a.0)));

        let mut hits = Vec::new();
        let mut used_tokens = 0usize;
        for (idx, score) in ranked.into_iter().take(limit * 2) {
            if hits.len() >= limit {
                break;
            }
            let entry = &self.entries[idx];
            let snippet = collapse_one_line(&entry.content, 160);
            let formatted = format!("#{} {}: {}", entry.turn_id, entry.role.short_label(), snippet);
            let tok_len = trie.encode(formatted.as_bytes()).len();
            if used_tokens + tok_len > max_tokens {
                continue;
            }
            used_tokens += tok_len;
            hits.push(RecallHit {
                turn_id: entry.turn_id,
                role: entry.role,
                snippet,
                token_count: tok_len,
                score,
            });
        }
        hits
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn logical_ctx(&self) -> usize {
        self.logical_ctx
    }

    pub fn total_tokens(&self) -> usize {
        self.total_tokens
    }

    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Approximate total heap bytes used by L3 archive + inverted index.
    pub fn estimated_ram_bytes(&self) -> usize {
        let entries_bytes =
            self.total_bytes + self.entries.len() * std::mem::size_of::<ArchivedTurn>();
        let postings_bytes: usize = self
            .postings
            .iter()
            .map(|(k, v)| k.len() + 24 + v.len() * std::mem::size_of::<(usize, u16)>())
            .sum();
        entries_bytes + postings_bytes
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.postings.clear();
        self.total_tokens = 0;
        self.total_bytes = 0;
        self.total_doc_len = 0;
    }
}

/// Snapshot of memory usage across all 4 tiers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContextStats {
    pub l0_tokens: usize,
    pub l0_cap: usize,
    pub l1_tokens: usize,
    pub l1_facts: usize,
    pub l2_tokens: usize,
    pub l2_episodes: usize,
    pub l3_tokens: usize,
    pub l3_cap: usize,
    pub l3_turns: usize,
    pub l3_ram_bytes: usize,
    pub rebuilds: usize,
}

/// 4-tier 640K ContextManager for `little-mei`.
#[derive(Debug, Clone)]
pub struct ContextManager {
    trie: CompactTrie,
    turns: Vec<Turn>,
    next_turn_id: usize,
    physical_ctx: usize,
    l0_cap: usize,
    l1: TypedL1Store,
    l2: EpisodicLedger,
    l3: TurnArchive,
    rebuilds: usize,
    dirty_prefix: bool,
}

impl ContextManager {
    /// Create a `ContextManager` with default `2048` physical KV budget and `640K` L3 archive.
    pub fn new(trie: CompactTrie) -> Self {
        Self::with_budgets(trie, DEFAULT_PHYSICAL_CTX, DEFAULT_LOGICAL_CTX)
    }

    /// Create a `ContextManager` with explicit L0 physical KV budget (e.g. `2048` or `4096`)
    /// and L3 logical token budget (default `655_360`).
    pub fn with_budgets(trie: CompactTrie, physical_ctx: usize, logical_ctx: usize) -> Self {
        let physical_ctx = physical_ctx.max(64);
        let logical_ctx = logical_ctx.max(physical_ctx);
        let gen_reserve = 256.min(physical_ctx / 4);
        let l0_cap = physical_ctx.saturating_sub(gen_reserve).max(32);
        let l1_cap = (l0_cap / 4).clamp(16, 320);
        let l2_cap = (l0_cap / 3).clamp(16, 512);

        Self {
            trie,
            turns: Vec::new(),
            next_turn_id: 1,
            physical_ctx,
            l0_cap,
            l1: TypedL1Store::new(l1_cap),
            l2: EpisodicLedger::new(l2_cap, L2_SUMMARY_MAX_BYTES),
            l3: TurnArchive::new(logical_ctx, DEFAULT_L3_MAX_BYTES),
            rebuilds: 0,
            dirty_prefix: false,
        }
    }

    pub fn physical_ctx(&self) -> usize {
        self.physical_ctx
    }

    pub fn l0_cap(&self) -> usize {
        self.l0_cap
    }

    pub fn turns(&self) -> &[Turn] {
        &self.turns
    }

    pub fn l1(&self) -> &TypedL1Store {
        &self.l1
    }

    pub fn l1_mut(&mut self) -> &mut TypedL1Store {
        &mut self.l1
    }

    pub fn l2(&self) -> &EpisodicLedger {
        &self.l2
    }

    pub fn l3(&self) -> &TurnArchive {
        &self.l3
    }

    pub fn needs_rebuild(&self) -> bool {
        self.dirty_prefix
    }

    pub fn mark_synced(&mut self) {
        self.dirty_prefix = false;
    }

    /// Exact native `CompactTrie` token count for `text`.
    pub fn count_tokens(&self, text: &str) -> usize {
        self.trie.encode(text.as_bytes()).len()
    }

    /// Total active tokens in L0 (active turns + L1 block + L2 block).
    pub fn l0_tokens(&self) -> usize {
        let turn_toks: usize = self.turns.iter().map(|t| t.token_count).sum();
        turn_toks + self.l1.token_count(&self.trie) + self.l2.total_tokens()
    }

    /// Push a turn into L0, running auto-pinner on user turns and enforcing
    /// `85% -> 60%` hysteresis compaction into L2 + L3.
    pub fn push_turn(&mut self, role: TurnRole, content: impl Into<String>) -> usize {
        let content = content.into();
        let id = self.next_turn_id;
        self.next_turn_id += 1;

        if role == TurnRole::User {
            self.auto_pin_from_user_turn(&content);
        }

        let formatted = format!("{}{}<|end|>", role.open_tag(), content);
        let token_count = self.trie.encode(formatted.as_bytes()).len();
        self.turns.push(Turn {
            id,
            role,
            content,
            token_count,
        });

        self.maybe_compact_l0();
        id
    }

    /// Record a math specialist result into the 3-slot `$ans` register (`$ans`, `$ans1`, `$ans2`)
    /// and return its inline `<|mem|>ans=<val><|end|>` delta micro-tag (zero KV reset).
    pub fn record_math_result(&mut self, val: f64) -> String {
        self.l1.record_math_result(val)
    }

    /// Deterministically substitute `$ans`, `$ans1`, `$ans2` in a math expression.
    pub fn resolve_ans_vars(&self, expr: &str) -> String {
        self.l1.resolve_ans_vars(expr)
    }

    /// Auto-pin simple identity, allergy, preference, and project facts from a user turn into L1.
    /// Returns inline `<|mem|>...<|end|>` delta micro-tags for each pinned fact.
    pub fn auto_pin_from_user_turn(&mut self, text: &str) -> Vec<String> {
        let turn_id = self.next_turn_id.saturating_sub(1).max(1);
        let mut tags = Vec::new();
        let lower = text.to_ascii_lowercase();

        // 1. Allergy: "allergic to <Y>"
        if let Some(pos) = lower.find("allergic to ") {
            let raw = &text[pos + "allergic to ".len()..];
            if let Some(item) = extract_clause_phrase(raw) {
                tags.push(self.l1.pin(
                    "user.allergy",
                    L1Value::Predicate(format!("allergic_to:{}", item)),
                    turn_id,
                ));
            }
        }

        // 2. Identity: "my name is <X>", "call me <X>", "I'm <X>", "I am <X>"
        let name_candidate = extract_after_any(
            text,
            &lower,
            &["my name is ", "call me ", "i'm ", "i am "],
        )
        .filter(|cand| !is_non_name_predicate(cand));
        if let Some(name) = name_candidate {
            tags.push(self.l1.pin("user.name", L1Value::Entity(name), turn_id));
        }

        // 3. Preference: "loves <Z>" / "love <Z>"
        if let Some(item) = extract_after_any(text, &lower, &["loves ", "i love "]) {
            tags.push(self.l1.pin(
                "user.loves",
                L1Value::Predicate(format!("loves:{}", item)),
                turn_id,
            ));
        }

        // 4. Project: "working on <P>" / "building <P>" / "project is <P>"
        if let Some(proj) = extract_after_any(
            text,
            &lower,
            &["working on ", "building ", "project is "],
        ) {
            tags.push(self.l1.pin("user.project", L1Value::Entity(proj), turn_id));
        }

        tags
    }

    /// Recall relevant turns from L3 archive, bounded to `<= DEFAULT_L3_INJECT_MAX_TOKENS` (192).
    pub fn recall_l3(&self, query: &str, limit: usize) -> Vec<RecallHit> {
        self.l3
            .recall(query, limit, DEFAULT_L3_INJECT_MAX_TOKENS, &self.trie)
    }

    /// Format on-demand L3 recall as a `<|mem|>...<|end|>` block (`<= 192` tokens).
    pub fn format_l3_recall_block(&self, query: &str, limit: usize) -> Option<String> {
        // Reserve 4 tokens for `<|mem|>L3: ...<|end|>`
        let budget = DEFAULT_L3_INJECT_MAX_TOKENS.saturating_sub(4);
        let hits = self.l3.recall(query, limit, budget, &self.trie);
        if hits.is_empty() {
            return None;
        }
        let parts: Vec<String> = hits
            .into_iter()
            .map(|h| format!("#{} {}: {}", h.turn_id, h.role.short_label(), h.snippet))
            .collect();
        Some(format!("<|mem|>L3: {}<|end|>", parts.join(" | ")))
    }

    /// Build the full native prompt string (L1 + L2 + L0 turns + optional L3 recall).
    pub fn build_prompt(&self, recall_query: Option<&str>) -> String {
        let mut out = String::new();
        let l1_block = self.l1.format_block();
        if !l1_block.is_empty() {
            out.push_str(&l1_block);
        }
        let l2_block = self.l2.format_block();
        if !l2_block.is_empty() {
            out.push_str(&l2_block);
        }
        if let Some(q) = recall_query {
            if let Some(l3_block) = self.format_l3_recall_block(q, 3) {
                out.push_str(&l3_block);
            }
        }
        for turn in &self.turns {
            out.push_str(&turn.format_block());
        }
        out
    }

    /// Return a snapshot of usage across L0, L1, L2, and L3.
    pub fn stats(&self) -> ContextStats {
        ContextStats {
            l0_tokens: self.l0_tokens(),
            l0_cap: self.l0_cap,
            l1_tokens: self.l1.token_count(&self.trie),
            l1_facts: self.l1.len(),
            l2_tokens: self.l2.total_tokens(),
            l2_episodes: self.l2.len(),
            l3_tokens: self.l3.total_tokens(),
            l3_cap: self.l3.logical_ctx(),
            l3_turns: self.l3.len(),
            l3_ram_bytes: self.l3.estimated_ram_bytes(),
            rebuilds: self.rebuilds,
        }
    }

    /// Enforce `85% -> 60%` hysteresis compaction on L0, archiving evicted turns to L2 & L3.
    fn maybe_compact_l0(&mut self) {
        let high_water = (self.l0_cap * L0_HIGH_WATER_PCT) / 100;
        if self.l0_tokens() <= high_water {
            return;
        }
        let low_water = (self.l0_cap * L0_LOW_WATER_PCT) / 100;
        let mut compacted_any = false;

        while self.l0_tokens() > low_water && self.turns.len() > 1 {
            // Find the oldest non-System turn to evict.
            let Some(pos) = self.turns.iter().position(|t| t.role != TurnRole::System) else {
                break;
            };
            // Always keep the most recent turn in L0.
            if pos + 1 >= self.turns.len() {
                break;
            }
            let evicted = self.turns.remove(pos);
            self.l2.push_turn(&evicted, &self.trie);
            self.l3
                .push(evicted.id, evicted.role, evicted.content, evicted.token_count);
            compacted_any = true;
        }

        if compacted_any {
            self.rebuilds += 1;
            self.dirty_prefix = true;
        }
    }
}

fn format_number(v: f64) -> String {
    if (v - v.round()).abs() < 1e-9 && v.abs() < 1e15 {
        format!("{}", v.round() as i64)
    } else {
        let s = format!("{v:.6}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

fn is_ident_char(b: Option<u8>) -> bool {
    matches!(b, Some(c) if c.is_ascii_alphanumeric() || c == b'_')
}

fn collapse_one_line(s: &str, max_chars: usize) -> String {
    let mut out = String::with_capacity(max_chars.min(s.len()));
    let mut prev_ws = false;
    for ch in s.chars() {
        let c = if ch.is_whitespace() { ' ' } else { ch };
        if c == ' ' {
            if prev_ws || out.is_empty() {
                continue;
            }
            prev_ws = true;
        } else {
            prev_ws = false;
        }
        if out.chars().count() >= max_chars {
            out.push_str("...");
            break;
        }
        out.push(c);
    }
    out.trim_end().to_string()
}

fn tokenize_keywords(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            cur.push(ch.to_ascii_lowercase());
        } else if !cur.is_empty() {
            if cur.len() >= 2 {
                out.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
    }
    if cur.len() >= 2 {
        out.push(cur);
    }
    out
}

fn extract_clause_phrase(raw: &str) -> Option<String> {
    let mut end = raw.len();
    for (idx, ch) in raw.char_indices() {
        if matches!(ch, '.' | ',' | '!' | '?' | ';' | '\n') {
            end = idx;
            break;
        }
    }
    let slice = raw[..end].trim();
    // Stop before coordinating conjunctions like " and " or " but ".
    let lower = slice.to_ascii_lowercase();
    let trimmed = if let Some(p) = lower.find(" and ").or_else(|| lower.find(" but ")) {
        slice[..p].trim()
    } else {
        slice
    };
    if trimmed.is_empty() || trimmed.len() > 64 {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn extract_after_any(text: &str, lower: &str, prefixes: &[&str]) -> Option<String> {
    for &p in prefixes {
        if let Some(pos) = lower.find(p) {
            // Ensure word boundary before prefix
            if pos > 0 && lower.as_bytes()[pos - 1].is_ascii_alphanumeric() {
                continue;
            }
            let raw = &text[pos + p.len()..];
            if let Some(phrase) = extract_clause_phrase(raw) {
                return Some(phrase);
            }
        }
    }
    None
}

fn is_non_name_predicate(cand: &str) -> bool {
    let l = cand.to_ascii_lowercase();
    for stop in [
        "allergic",
        "working",
        "building",
        "trying",
        "looking",
        "going",
        "having",
        "feeling",
        "happy",
        "sad",
        "tired",
        "hungry",
        "ready",
        "sure",
        "not ",
        "a ",
        "an ",
        "the ",
    ] {
        if l.starts_with(stop) {
            return true;
        }
    }
    // Names should be 1..=3 words
    cand.split_whitespace().count() > 3
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::evaluate_math_expr;

    #[test]
    fn ans_register_carry_over_and_substitution() {
        let trie = CompactTrie::p0_default();
        let mut ctx = ContextManager::new(trie);

        // Turn 1: 5 * 14 - 10 = 60
        let res1 = evaluate_math_expr("5 * 14 - 10").unwrap();
        assert_eq!(res1, "60");
        let tag1 = ctx.record_math_result(res1.parse::<f64>().unwrap());
        assert_eq!(tag1, "<|mem|>ans=60<|end|>");

        // Turn 2: $ans / 6 -> 60 / 6 = 10
        let resolved = ctx.resolve_ans_vars("$ans / 6");
        assert_eq!(resolved, "60 / 6");
        let res2 = evaluate_math_expr(&resolved).unwrap();
        assert_eq!(res2, "10");
        let tag2 = ctx.record_math_result(res2.parse::<f64>().unwrap());
        assert_eq!(tag2, "<|mem|>ans=10<|end|>");

        // Turn 3: $ans + $ans1 -> 10 + 60 = 70
        let resolved3 = ctx.resolve_ans_vars("$ans + $ans1");
        assert_eq!(resolved3, "10 + 60");
        let _ = ctx.record_math_result(70.0);

        // Verify all 3 slots shifted cleanly ($ans=70, $ans1=10, $ans2=60)
        assert_eq!(ctx.resolve_ans_vars("$ans + $ans1 + $ans2"), "70 + 10 + 60");
    }

    #[test]
    fn auto_pinner_captures_name_allergy_loves_and_project() {
        let trie = CompactTrie::p0_default();
        let mut ctx = ContextManager::new(trie);

        ctx.push_turn(
            TurnRole::User,
            "Hi! I'm Stella, I'm allergic to peanuts, and I love matcha. I'm working on little-mei.",
        );

        let name = ctx.l1().get("user.name").expect("user.name pinned");
        assert_eq!(name.value, L1Value::Entity("Stella".to_string()));

        let allergy = ctx.l1().get("user.allergy").expect("user.allergy pinned");
        assert_eq!(
            allergy.value,
            L1Value::Predicate("allergic_to:peanuts".to_string())
        );

        let loves = ctx.l1().get("user.loves").expect("user.loves pinned");
        assert_eq!(loves.value, L1Value::Predicate("loves:matcha".to_string()));

        let proj = ctx.l1().get("user.project").expect("user.project pinned");
        assert_eq!(proj.value, L1Value::Entity("little-mei".to_string()));

        // Prompt uses native <|mem|> tokens, never ChatML <|im_start|>
        let prompt = ctx.build_prompt(None);
        assert!(prompt.contains("<|mem|>"));
        assert!(prompt.contains("user.name=Stella"));
        assert!(!prompt.contains("<|im_start|>"));
    }

    #[test]
    fn l0_hysteresis_compaction_and_l3_recall_within_memory_bounds() {
        let trie = CompactTrie::p0_default();
        // Small physical budget (256 tokens) to trigger multiple 85% -> 60% compactions
        let mut ctx = ContextManager::with_budgets(trie, 256, DEFAULT_LOGICAL_CTX);

        ctx.push_turn(TurnRole::System, "You are Mei, a compact local assistant.");
        ctx.push_turn(
            TurnRole::User,
            "Remember the secret launch codename is AuroraValkyrie99 for the Vulkan shader pipeline.",
        );
        ctx.push_turn(
            TurnRole::Assistant,
            "Noted! AuroraValkyrie99 is saved for the Vulkan shader pipeline.",
        );

        // Push 120 filler turns to force L0 compaction into L2 + L3
        for i in 0..120 {
            ctx.push_turn(
                TurnRole::User,
                format!("Filler turn #{i}: discussing routine matrix tiling and cache lines."),
            );
            ctx.push_turn(
                TurnRole::Assistant,
                format!("Acknowledged filler turn #{i} with standard GEMM block parameters."),
            );
        }

        let stats = ctx.stats();
        assert!(stats.rebuilds > 0, "expected L0 hysteresis compactions");
        assert!(stats.l2_episodes > 0, "expected L2 episodic summaries");
        assert!(stats.l3_turns > 100, "expected turns archived in L3");
        assert!(
            stats.l3_ram_bytes < 6 * 1024 * 1024,
            "L3 RAM {} exceeded 6 MiB",
            stats.l3_ram_bytes
        );

        // BM25 recall should retrieve the AuroraValkyrie99 turn within <= 192 tokens
        let hits = ctx.recall_l3("AuroraValkyrie99 Vulkan shader", 3);
        assert!(!hits.is_empty(), "expected L3 recall hit");
        assert!(
            hits[0].snippet.contains("AuroraValkyrie99"),
            "top hit should contain AuroraValkyrie99, got: {}",
            hits[0].snippet
        );

        let recall_block = ctx
            .format_l3_recall_block("AuroraValkyrie99 Vulkan shader", 3)
            .expect("recall block");
        assert!(recall_block.starts_with("<|mem|>"));
        assert!(recall_block.ends_with("<|end|>"));
        assert!(
            ctx.count_tokens(&recall_block) <= DEFAULT_L3_INJECT_MAX_TOKENS,
            "recall block exceeded {} tokens",
            DEFAULT_L3_INJECT_MAX_TOKENS
        );
    }
}
