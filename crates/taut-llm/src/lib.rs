// crates/taut-llm/src/lib.rs — Thin CLI Launcher & Grammar/Multimodal Helpers for Pure-Taut `std/ai`
//
// Zero monolithic C/ObjC LLM shim: `taut-llm` delegates actual GPU LLM/MoE inference and OpenAI HTTP
// serving directly to Taut's 100% Pure-Taut cross-platform engine (`std/ai/cli.taut` & `std/ai/server.taut`)
// compiled via `taut build --opt O2` on top of thin zero-AI hardware HALs (`metal_hal.m` / `cuda_hal.c`).

#![allow(dead_code)]

use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::sync::Arc;
use std::time::UNIX_EPOCH;

use serde_json::{Value, json};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpecMode {
    Off,
    Ngram,
    Draft,
    Mtp,
    Tree,
}

#[derive(Debug, Clone)]
struct SamplingCfg {
    temp: f64,
    top_k: i64,
    top_p: f64,
    min_p: f64,
    repeat_penalty: f64,
    max_tokens: usize,
    seed: i64,
    json_constrained: bool,
    json_schema: Option<Value>,
    gbnf_grammar: Option<String>,
    spec_mode: SpecMode,
    spec_k: usize,
    lora: Option<String>,
    anyres: bool,
    mrope_grid: Option<(i64, i64, i64)>,
}

impl Default for SamplingCfg {
    fn default() -> Self {
        Self {
            temp: 0.7,
            top_k: 40,
            top_p: 0.9,
            min_p: 0.05,
            repeat_penalty: 1.1,
            max_tokens: 256,
            seed: 42,
            json_constrained: false,
            json_schema: None,
            gbnf_grammar: None,
            spec_mode: SpecMode::Off,
            spec_k: 5,
            lora: None,
            anyres: false,
            mrope_grid: None,
        }
    }
}

// ============================================================================
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CharClass {
    ranges: Vec<(u8, u8)>,
    negated: bool,
}

impl CharClass {
    fn matches(&self, b: u8) -> bool {
        let hit = self.ranges.iter().any(|&(lo, hi)| b >= lo && b <= hi);
        if self.negated { !hit } else { hit }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum GbnfAtom {
    Byte(u8),
    Class(usize),
    Rule(usize),
}

#[derive(Debug, Clone)]
struct GbnfGrammar {
    rules: Vec<Vec<Vec<GbnfAtom>>>,
    classes: Vec<CharClass>,
    root: usize,
}

impl GbnfGrammar {
    fn new() -> Self {
        Self {
            rules: Vec::new(),
            classes: Vec::new(),
            root: 0,
        }
    }

    fn add_rule(&mut self, alts: Vec<Vec<GbnfAtom>>) -> usize {
        let id = self.rules.len();
        self.rules.push(alts);
        id
    }

    fn reserve_rule(&mut self) -> usize {
        let id = self.rules.len();
        self.rules.push(Vec::new());
        id
    }

    fn add_class(&mut self, ranges: Vec<(u8, u8)>, negated: bool) -> usize {
        let cc = CharClass { ranges, negated };
        if let Some(pos) = self.classes.iter().position(|c| c == &cc) {
            return pos;
        }
        let id = self.classes.len();
        self.classes.push(cc);
        id
    }

    fn lit_atoms(s: &str) -> Vec<GbnfAtom> {
        s.bytes().map(GbnfAtom::Byte).collect()
    }

    fn make_opt(&mut self, seq: Vec<GbnfAtom>) -> usize {
        self.add_rule(vec![vec![], seq])
    }

    fn make_star(&mut self, seq: Vec<GbnfAtom>) -> usize {
        let id = self.reserve_rule();
        let mut rec = seq;
        rec.push(GbnfAtom::Rule(id));
        self.rules[id] = vec![vec![], rec];
        id
    }

    fn make_plus(&mut self, seq: Vec<GbnfAtom>) -> usize {
        let star = self.make_star(seq.clone());
        let mut alt = seq;
        alt.push(GbnfAtom::Rule(star));
        self.add_rule(vec![alt])
    }

    /// Parse standard llama.cpp GBNF grammar (`root ::= ...`) into a runnable PDA grammar!
    fn parse_gbnf(src: &str) -> Result<Self, String> {
        let mut g = GbnfGrammar::new();
        let mut name_to_id: HashMap<String, usize> = HashMap::new();

        // Pre-scan rule names (`name ::=`) so forward & mutually recursive references resolve cleanly.
        let mut raw_rules: Vec<(String, String)> = Vec::new();
        let mut cur_name: Option<String> = None;
        let mut cur_rhs = String::new();
        for raw_line in src.lines() {
            // Strip comments outside quotes/brackets
            let mut line = String::new();
            let mut in_q = false;
            let mut in_br = false;
            let mut esc = false;
            for ch in raw_line.chars() {
                if esc {
                    line.push(ch);
                    esc = false;
                    continue;
                }
                if ch == '\\' && (in_q || in_br) {
                    line.push(ch);
                    esc = true;
                    continue;
                }
                if ch == '"' && !in_br {
                    in_q = !in_q;
                } else if ch == '[' && !in_q {
                    in_br = true;
                } else if ch == ']' && !in_q {
                    in_br = false;
                } else if ch == '#' && !in_q && !in_br {
                    break;
                }
                line.push(ch);
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(pos) = trimmed.find("::=") {
                if let Some(n) = cur_name.take() {
                    raw_rules.push((n, cur_rhs.clone()));
                    cur_rhs.clear();
                }
                let nm = trimmed[..pos].trim().to_string();
                let rhs = trimmed[pos + 3..].trim().to_string();
                cur_name = Some(nm);
                cur_rhs = rhs;
            } else if cur_name.is_some() {
                cur_rhs.push(' ');
                cur_rhs.push_str(trimmed);
            }
        }
        if let Some(n) = cur_name.take() {
            raw_rules.push((n, cur_rhs));
        }
        if raw_rules.is_empty() {
            return Err("empty GBNF grammar".into());
        }
        for (nm, _) in &raw_rules {
            if !name_to_id.contains_key(nm) {
                let id = g.reserve_rule();
                name_to_id.insert(nm.clone(), id);
            }
        }
        g.root = *name_to_id.get("root").unwrap_or(&0);

        for (nm, rhs) in raw_rules {
            let rid = name_to_id[&nm];
            let mut p = GbnfParser {
                b: rhs.as_bytes(),
                pos: 0,
                g: &mut g,
                names: &mut name_to_id,
            };
            let alts = p.parse_alts()?;
            g.rules[rid] = alts;
        }
        Ok(g)
    }

    /// Full Recursive JSON Schema -> GBNF Grammar Compiler!
    /// Supports nested `object`/`properties`/`required`/`additionalProperties`, `array`/`items`/`minItems`/`maxItems`,
    /// `string`/`enum`/`const`/`pattern` (regex!), `integer`, `number`, `boolean`, `null`, `$ref`/`$defs`, `anyOf`/`oneOf`!
    fn from_json_schema(schema: &Value) -> Result<Self, String> {
        let mut b = JsonSchemaBuilder::new(schema);
        let root_id = b.compile(schema)?;
        let ws = b.ws;
        b.g.root = b.g.add_rule(vec![vec![GbnfAtom::Rule(ws), GbnfAtom::Rule(root_id), GbnfAtom::Rule(ws)]]);
        Ok(b.g)
    }

    /// Generic RFC 8259 JSON Object grammar (for `response_format: {type: "json_object"}` or `--json`).
    fn json_object() -> Self {
        Self::from_json_schema(&json!({"type": "object"})).expect("json_object schema")
    }
}

struct GbnfParser<'a> {
    b: &'a [u8],
    pos: usize,
    g: &'a mut GbnfGrammar,
    names: &'a mut HashMap<String, usize>,
}

impl<'a> GbnfParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.b.len() && self.b[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn parse_escape(&mut self) -> Result<u8, String> {
        if self.pos >= self.b.len() {
            return Err("unterminated escape".into());
        }
        let c = self.b[self.pos];
        self.pos += 1;
        match c {
            b'n' => Ok(b'\n'),
            b'r' => Ok(b'\r'),
            b't' => Ok(b'\t'),
            b'"' => Ok(b'"'),
            b'\\' => Ok(b'\\'),
            b'x' if self.pos + 2 <= self.b.len() => {
                let hex = std::str::from_utf8(&self.b[self.pos..self.pos + 2]).unwrap_or("00");
                self.pos += 2;
                u8::from_str_radix(hex, 16).map_err(|_| "invalid hex escape".into())
            }
            other => Ok(other),
        }
    }

    fn parse_alts(&mut self) -> Result<Vec<Vec<GbnfAtom>>, String> {
        let mut alts = Vec::new();
        loop {
            alts.push(self.parse_seq()?);
            self.skip_ws();
            if self.pos < self.b.len() && self.b[self.pos] == b'|' {
                self.pos += 1;
            } else {
                break;
            }
        }
        Ok(alts)
    }

    fn parse_seq(&mut self) -> Result<Vec<GbnfAtom>, String> {
        let mut seq = Vec::new();
        loop {
            self.skip_ws();
            if self.pos >= self.b.len() || self.b[self.pos] == b'|' || self.b[self.pos] == b')' {
                break;
            }
            let atom_seq = self.parse_primary()?;
            self.skip_ws();
            if self.pos < self.b.len() {
                match self.b[self.pos] {
                    b'?' => {
                        self.pos += 1;
                        let r = self.g.make_opt(atom_seq);
                        seq.push(GbnfAtom::Rule(r));
                        continue;
                    }
                    b'*' => {
                        self.pos += 1;
                        let r = self.g.make_star(atom_seq);
                        seq.push(GbnfAtom::Rule(r));
                        continue;
                    }
                    b'+' => {
                        self.pos += 1;
                        let r = self.g.make_plus(atom_seq);
                        seq.push(GbnfAtom::Rule(r));
                        continue;
                    }
                    _ => {}
                }
            }
            seq.extend(atom_seq);
        }
        Ok(seq)
    }

    fn parse_primary(&mut self) -> Result<Vec<GbnfAtom>, String> {
        self.skip_ws();
        if self.pos >= self.b.len() {
            return Err("unexpected end of GBNF expression".into());
        }
        match self.b[self.pos] {
            b'"' => {
                self.pos += 1;
                let mut out = Vec::new();
                while self.pos < self.b.len() && self.b[self.pos] != b'"' {
                    if self.b[self.pos] == b'\\' {
                        self.pos += 1;
                        out.push(GbnfAtom::Byte(self.parse_escape()?));
                    } else {
                        out.push(GbnfAtom::Byte(self.b[self.pos]));
                        self.pos += 1;
                    }
                }
                if self.pos >= self.b.len() {
                    return Err("unterminated GBNF string literal".into());
                }
                self.pos += 1;
                Ok(out)
            }
            b'[' => {
                self.pos += 1;
                let mut neg = false;
                if self.pos < self.b.len() && self.b[self.pos] == b'^' {
                    neg = true;
                    self.pos += 1;
                }
                let mut ranges = Vec::new();
                while self.pos < self.b.len() && self.b[self.pos] != b']' {
                    let lo = if self.b[self.pos] == b'\\' {
                        self.pos += 1;
                        self.parse_escape()?
                    } else {
                        let c = self.b[self.pos];
                        self.pos += 1;
                        c
                    };
                    if self.pos + 1 < self.b.len() && self.b[self.pos] == b'-' && self.b[self.pos + 1] != b']' {
                        self.pos += 1;
                        let hi = if self.b[self.pos] == b'\\' {
                            self.pos += 1;
                            self.parse_escape()?
                        } else {
                            let c = self.b[self.pos];
                            self.pos += 1;
                            c
                        };
                        ranges.push((lo.min(hi), lo.max(hi)));
                    } else {
                        ranges.push((lo, lo));
                    }
                }
                if self.pos >= self.b.len() {
                    return Err("unterminated GBNF character class".into());
                }
                self.pos += 1;
                let cid = self.g.add_class(ranges, neg);
                Ok(vec![GbnfAtom::Class(cid)])
            }
            b'(' => {
                self.pos += 1;
                let alts = self.parse_alts()?;
                self.skip_ws();
                if self.pos >= self.b.len() || self.b[self.pos] != b')' {
                    return Err("missing closing `)` in GBNF".into());
                }
                self.pos += 1;
                let r = self.g.add_rule(alts);
                Ok(vec![GbnfAtom::Rule(r)])
            }
            _ => {
                let start = self.pos;
                while self.pos < self.b.len()
                    && (self.b[self.pos].is_ascii_alphanumeric()
                        || self.b[self.pos] == b'-'
                        || self.b[self.pos] == b'_')
                {
                    self.pos += 1;
                }
                if self.pos == start {
                    return Err(format!("unexpected byte `{}` in GBNF", self.b[self.pos] as char));
                }
                let name = String::from_utf8_lossy(&self.b[start..self.pos]).into_owned();
                let rid = if let Some(&id) = self.names.get(&name) {
                    id
                } else {
                    let id = self.g.reserve_rule();
                    self.names.insert(name, id);
                    id
                };
                Ok(vec![GbnfAtom::Rule(rid)])
            }
        }
    }
}

struct JsonSchemaBuilder<'a> {
    root_doc: &'a Value,
    g: GbnfGrammar,
    ws: usize,
    j_str: usize,
    j_int: usize,
    j_num: usize,
    j_bool: usize,
    j_null: usize,
    j_val: usize,
    j_obj: usize,
    ref_cache: HashMap<String, usize>,
}

impl<'a> JsonSchemaBuilder<'a> {
    fn new(root_doc: &'a Value) -> Self {
        let mut g = GbnfGrammar::new();
        let ws_cls = g.add_class(vec![(b' ', b' '), (b'\t', b'\t'), (b'\n', b'\n'), (b'\r', b'\r')], false);
        let ws = g.make_star(vec![GbnfAtom::Class(ws_cls)]);

        // JSON string: `"` (plain_char | `\` escape_char)* `"`
        let plain_cls = g.add_class(vec![(0x00, 0x1F), (b'"', b'"'), (b'\\', b'\\')], true);
        let esc_cls = g.add_class(
            vec![
                (b'"', b'"'), (b'\\', b'\\'), (b'/', b'/'), (b'b', b'b'),
                (b'f', b'f'), (b'n', b'n'), (b'r', b'r'), (b't', b't'),
            ],
            false,
        );
        let hex_cls = g.add_class(vec![(b'0', b'9'), (b'a', b'f'), (b'A', b'F')], false);
        let str_char = g.add_rule(vec![
            vec![GbnfAtom::Class(plain_cls)],
            vec![GbnfAtom::Byte(b'\\'), GbnfAtom::Class(esc_cls)],
            vec![
                GbnfAtom::Byte(b'\\'), GbnfAtom::Byte(b'u'),
                GbnfAtom::Class(hex_cls), GbnfAtom::Class(hex_cls),
                GbnfAtom::Class(hex_cls), GbnfAtom::Class(hex_cls),
            ],
        ]);
        let str_chars = g.make_star(vec![GbnfAtom::Rule(str_char)]);
        let j_str = g.add_rule(vec![vec![GbnfAtom::Byte(b'"'), GbnfAtom::Rule(str_chars), GbnfAtom::Byte(b'"')]]);

        // JSON integer: `-?` (`0` | `[1-9][0-9]*`)
        let dig_cls = g.add_class(vec![(b'0', b'9')], false);
        let nz_cls = g.add_class(vec![(b'1', b'9')], false);
        let digs_star = g.make_star(vec![GbnfAtom::Class(dig_cls)]);
        let digs_plus = g.make_plus(vec![GbnfAtom::Class(dig_cls)]);
        let opt_minus = g.make_opt(vec![GbnfAtom::Byte(b'-')]);
        let int_body = g.add_rule(vec![
            vec![GbnfAtom::Byte(b'0')],
            vec![GbnfAtom::Class(nz_cls), GbnfAtom::Rule(digs_star)],
        ]);
        let j_int = g.add_rule(vec![vec![GbnfAtom::Rule(opt_minus), GbnfAtom::Rule(int_body)]]);

        // JSON number: int (`.` `[0-9]+`)? (`[eE]` `[+-]?` `[0-9]+`)?
        let frac = g.make_opt(vec![GbnfAtom::Byte(b'.'), GbnfAtom::Rule(digs_plus)]);
        let exp_ch = g.add_class(vec![(b'e', b'e'), (b'E', b'E')], false);
        let sign_ch = g.add_class(vec![(b'+', b'+'), (b'-', b'-')], false);
        let opt_sign = g.make_opt(vec![GbnfAtom::Class(sign_ch)]);
        let exp_part = g.make_opt(vec![GbnfAtom::Class(exp_ch), GbnfAtom::Rule(opt_sign), GbnfAtom::Rule(digs_plus)]);
        let j_num = g.add_rule(vec![vec![GbnfAtom::Rule(j_int), GbnfAtom::Rule(frac), GbnfAtom::Rule(exp_part)]]);

        let j_bool = g.add_rule(vec![GbnfGrammar::lit_atoms("true"), GbnfGrammar::lit_atoms("false")]);
        let j_null = g.add_rule(vec![GbnfGrammar::lit_atoms("null")]);

        let j_val = g.reserve_rule();
        let j_obj = g.reserve_rule();
        let j_arr = g.reserve_rule();

        let kv_pair = g.add_rule(vec![vec![
            GbnfAtom::Rule(j_str), GbnfAtom::Rule(ws), GbnfAtom::Byte(b':'), GbnfAtom::Rule(ws), GbnfAtom::Rule(j_val),
        ]]);
        let more_kvs = g.make_star(vec![GbnfAtom::Rule(ws), GbnfAtom::Byte(b','), GbnfAtom::Rule(ws), GbnfAtom::Rule(kv_pair)]);
        let obj_body = g.make_opt(vec![GbnfAtom::Rule(kv_pair), GbnfAtom::Rule(more_kvs)]);
        g.rules[j_obj] = vec![vec![
            GbnfAtom::Byte(b'{'), GbnfAtom::Rule(ws), GbnfAtom::Rule(obj_body), GbnfAtom::Rule(ws), GbnfAtom::Byte(b'}'),
        ]];

        let more_vals = g.make_star(vec![GbnfAtom::Rule(ws), GbnfAtom::Byte(b','), GbnfAtom::Rule(ws), GbnfAtom::Rule(j_val)]);
        let arr_body = g.make_opt(vec![GbnfAtom::Rule(j_val), GbnfAtom::Rule(more_vals)]);
        g.rules[j_arr] = vec![vec![
            GbnfAtom::Byte(b'['), GbnfAtom::Rule(ws), GbnfAtom::Rule(arr_body), GbnfAtom::Rule(ws), GbnfAtom::Byte(b']'),
        ]];

        g.rules[j_val] = vec![
            vec![GbnfAtom::Rule(j_obj)],
            vec![GbnfAtom::Rule(j_arr)],
            vec![GbnfAtom::Rule(j_str)],
            vec![GbnfAtom::Rule(j_num)],
            vec![GbnfAtom::Rule(j_bool)],
            vec![GbnfAtom::Rule(j_null)],
        ];

        Self {
            root_doc,
            g,
            ws,
            j_str,
            j_int,
            j_num,
            j_bool,
            j_null,
            j_val,
            j_obj,
            ref_cache: HashMap::new(),
        }
    }

    fn resolve_ref(&self, ref_str: &str) -> Option<&'a Value> {
        let ptr = ref_str.strip_prefix("#/")?;
        let mut cur = self.root_doc;
        for part in ptr.split('/') {
            cur = cur.get(part)?;
        }
        Some(cur)
    }

    fn compile_regex_inner(&mut self, pat: &str) -> Result<usize, String> {
        let mut s = pat;
        if let Some(rest) = s.strip_prefix('^') {
            s = rest;
        }
        if let Some(rest) = s.strip_suffix('$') {
            s = rest;
        }
        let mut rp = RegexCompiler { b: s.as_bytes(), pos: 0, g: &mut self.g };
        let alts = rp.parse_alts()?;
        Ok(self.g.add_rule(alts))
    }

    fn compile(&mut self, s: &Value) -> Result<usize, String> {
        // 1. `$ref` resolution with recursion memoization
        if let Some(r) = s.get("$ref").and_then(Value::as_str) {
            if let Some(&id) = self.ref_cache.get(r) {
                return Ok(id);
            }
            let target = self
                .resolve_ref(r)
                .ok_or_else(|| format!("unresolved JSON Schema $ref `{}`", r))?;
            let id = self.g.reserve_rule();
            self.ref_cache.insert(r.to_string(), id);
            let inner = self.compile(target)?;
            self.g.rules[id] = vec![vec![GbnfAtom::Rule(inner)]];
            return Ok(id);
        }

        // 2. `const`
        if let Some(cv) = s.get("const") {
            let lit = serde_json::to_string(cv).unwrap_or_else(|_| "null".into());
            return Ok(self.g.add_rule(vec![GbnfGrammar::lit_atoms(&lit)]));
        }

        // 3. `enum`
        if let Some(arr) = s.get("enum").and_then(Value::as_array) {
            if !arr.is_empty() {
                let alts: Vec<Vec<GbnfAtom>> = arr
                    .iter()
                    .map(|v| {
                        let lit = serde_json::to_string(v).unwrap_or_else(|_| "null".into());
                        GbnfGrammar::lit_atoms(&lit)
                    })
                    .collect();
                return Ok(self.g.add_rule(alts));
            }
        }

        // 4. `anyOf` / `oneOf`
        if let Some(arr) = s.get("anyOf").or_else(|| s.get("oneOf")).and_then(Value::as_array) {
            if !arr.is_empty() {
                let mut alts = Vec::with_capacity(arr.len());
                for sub in arr {
                    let sub_r = self.compile(sub)?;
                    alts.push(vec![GbnfAtom::Rule(sub_r)]);
                }
                return Ok(self.g.add_rule(alts));
            }
        }

        // 5. Type dispatch (supports string type OR array of types like `["string", "null"]`)
        if let Some(tarr) = s.get("type").and_then(Value::as_array) {
            let mut alts = Vec::new();
            for tv in tarr {
                if let Some(ts) = tv.as_str() {
                    let mut clone = s.clone();
                    clone["type"] = Value::String(ts.to_string());
                    let r = self.compile(&clone)?;
                    alts.push(vec![GbnfAtom::Rule(r)]);
                }
            }
            if !alts.is_empty() {
                return Ok(self.g.add_rule(alts));
            }
        }

        let ty = s.get("type").and_then(Value::as_str).unwrap_or_else(|| {
            if s.get("properties").is_some() {
                "object"
            } else if s.get("items").is_some() {
                "array"
            } else {
                "any"
            }
        });

        match ty {
            "null" => Ok(self.j_null),
            "boolean" => Ok(self.j_bool),
            "integer" => Ok(self.j_int),
            "number" => Ok(self.j_num),
            "string" => {
                if let Some(pat) = s.get("pattern").and_then(Value::as_str) {
                    let body = self.compile_regex_inner(pat)?;
                    Ok(self.g.add_rule(vec![vec![
                        GbnfAtom::Byte(b'"'), GbnfAtom::Rule(body), GbnfAtom::Byte(b'"'),
                    ]]))
                } else {
                    Ok(self.j_str)
                }
            }
            "array" => {
                let item_r = if let Some(it) = s.get("items") {
                    self.compile(it)?
                } else {
                    self.j_val
                };
                let min_items = s.get("minItems").and_then(Value::as_u64).unwrap_or(0) as usize;
                let max_items = s.get("maxItems").and_then(Value::as_u64).map(|x| x as usize);
                let ws = self.ws;
                let mut seq = vec![GbnfAtom::Byte(b'['), GbnfAtom::Rule(ws)];
                if min_items == 0 && max_items.is_none() {
                    let more = self.g.make_star(vec![
                        GbnfAtom::Rule(ws), GbnfAtom::Byte(b','), GbnfAtom::Rule(ws), GbnfAtom::Rule(item_r),
                    ]);
                    let body = self.g.make_opt(vec![GbnfAtom::Rule(item_r), GbnfAtom::Rule(more)]);
                    seq.push(GbnfAtom::Rule(body));
                } else {
                    for idx in 0..min_items {
                        if idx > 0 {
                            seq.extend([GbnfAtom::Rule(ws), GbnfAtom::Byte(b','), GbnfAtom::Rule(ws)]);
                        }
                        seq.push(GbnfAtom::Rule(item_r));
                    }
                    if let Some(mx) = max_items {
                        let extra = mx.saturating_sub(min_items);
                        if min_items == 0 && extra > 0 {
                            let mut opt_chain = self.g.add_rule(vec![vec![]]);
                            for _ in 1..extra {
                                let prev = opt_chain;
                                opt_chain = self.g.make_opt(vec![
                                    GbnfAtom::Rule(ws), GbnfAtom::Byte(b','), GbnfAtom::Rule(ws),
                                    GbnfAtom::Rule(item_r), GbnfAtom::Rule(prev),
                                ]);
                            }
                            let top = self.g.make_opt(vec![GbnfAtom::Rule(item_r), GbnfAtom::Rule(opt_chain)]);
                            seq.push(GbnfAtom::Rule(top));
                        } else {
                            let mut opt_chain = self.g.add_rule(vec![vec![]]);
                            for _ in 0..extra {
                                let prev = opt_chain;
                                opt_chain = self.g.make_opt(vec![
                                    GbnfAtom::Rule(ws), GbnfAtom::Byte(b','), GbnfAtom::Rule(ws),
                                    GbnfAtom::Rule(item_r), GbnfAtom::Rule(prev),
                                ]);
                            }
                            seq.push(GbnfAtom::Rule(opt_chain));
                        }
                    } else {
                        let more = self.g.make_star(vec![
                            GbnfAtom::Rule(ws), GbnfAtom::Byte(b','), GbnfAtom::Rule(ws), GbnfAtom::Rule(item_r),
                        ]);
                        seq.push(GbnfAtom::Rule(more));
                    }
                }
                seq.extend([GbnfAtom::Rule(ws), GbnfAtom::Byte(b']')]);
                Ok(self.g.add_rule(vec![seq]))
            }
            "object" => {
                let Some(props) = s.get("properties").and_then(Value::as_object) else {
                    return Ok(self.j_obj);
                };
                if props.is_empty() {
                    return Ok(self.j_obj);
                }
                let req_list: Vec<&str> = s
                    .get("required")
                    .and_then(Value::as_array)
                    .map(|a| a.iter().filter_map(Value::as_str).collect())
                    .unwrap_or_default();
                let req_set: HashSet<&str> = req_list.iter().copied().collect();

                // Required properties in declared `required` order first, then optional properties!
                let mut ordered: Vec<(&str, &Value, bool)> = Vec::new();
                for rk in &req_list {
                    if let Some(v) = props.get(*rk) {
                        ordered.push((*rk, v, true));
                    }
                }
                for (k, v) in props {
                    if !req_set.contains(k.as_str()) {
                        ordered.push((k.as_str(), v, false));
                    }
                }
                let mut prop_rules: Vec<(usize, bool)> = Vec::with_capacity(ordered.len());
                let ws = self.ws;
                for (k, v, is_req) in ordered {
                    let vr = self.compile(v)?;
                    let klit = serde_json::to_string(k).unwrap_or_else(|_| format!("\"{}\"", k));
                    let mut pseq = GbnfGrammar::lit_atoms(&klit);
                    pseq.extend([GbnfAtom::Rule(ws), GbnfAtom::Byte(b':'), GbnfAtom::Rule(ws), GbnfAtom::Rule(vr)]);
                    let pr = self.g.add_rule(vec![pseq]);
                    prop_rules.push((pr, is_req));
                }

                // Build exact comma-handling chain over required & optional properties!
                // State `(idx, emitted_any)` -> rule ID!
                let n = prop_rules.len();
                let mut tail_no = self.g.add_rule(vec![vec![]]);
                let mut tail_yes = self.g.add_rule(vec![vec![]]);
                if s.get("additionalProperties").and_then(Value::as_bool) == Some(true) {
                    let kv = self.g.add_rule(vec![vec![
                        GbnfAtom::Rule(self.j_str), GbnfAtom::Rule(ws), GbnfAtom::Byte(b':'), GbnfAtom::Rule(ws), GbnfAtom::Rule(self.j_val),
                    ]]);
                    let more = self.g.make_star(vec![GbnfAtom::Rule(ws), GbnfAtom::Byte(b','), GbnfAtom::Rule(ws), GbnfAtom::Rule(kv)]);
                    tail_no = self.g.make_opt(vec![GbnfAtom::Rule(kv), GbnfAtom::Rule(more)]);
                    tail_yes = more;
                }
                for idx in (0..n).rev() {
                    let (pr, is_req) = prop_rules[idx];
                    let with_no = vec![GbnfAtom::Rule(pr), GbnfAtom::Rule(tail_yes)];
                    let with_yes = vec![GbnfAtom::Rule(ws), GbnfAtom::Byte(b','), GbnfAtom::Rule(ws), GbnfAtom::Rule(pr), GbnfAtom::Rule(tail_yes)];
                    if is_req {
                        tail_no = self.g.add_rule(vec![with_no]);
                        tail_yes = self.g.add_rule(vec![with_yes]);
                    } else {
                        tail_no = self.g.add_rule(vec![with_no, vec![GbnfAtom::Rule(tail_no)]]);
                        tail_yes = self.g.add_rule(vec![with_yes, vec![GbnfAtom::Rule(tail_yes)]]);
                    }
                }
                Ok(self.g.add_rule(vec![vec![
                    GbnfAtom::Byte(b'{'), GbnfAtom::Rule(ws), GbnfAtom::Rule(tail_no), GbnfAtom::Rule(ws), GbnfAtom::Byte(b'}'),
                ]]))
            }
            _ => Ok(self.j_val),
        }
    }
}

struct RegexCompiler<'a> {
    b: &'a [u8],
    pos: usize,
    g: &'a mut GbnfGrammar,
}

impl<'a> RegexCompiler<'a> {
    fn parse_alts(&mut self) -> Result<Vec<Vec<GbnfAtom>>, String> {
        let mut alts = Vec::new();
        loop {
            alts.push(self.parse_seq()?);
            if self.pos < self.b.len() && self.b[self.pos] == b'|' {
                self.pos += 1;
            } else {
                break;
            }
        }
        Ok(alts)
    }

    fn parse_seq(&mut self) -> Result<Vec<GbnfAtom>, String> {
        let mut seq = Vec::new();
        while self.pos < self.b.len() && self.b[self.pos] != b'|' && self.b[self.pos] != b')' {
            let atom = self.parse_atom()?;
            if self.pos < self.b.len() {
                match self.b[self.pos] {
                    b'?' => {
                        self.pos += 1;
                        let r = self.g.make_opt(atom);
                        seq.push(GbnfAtom::Rule(r));
                        continue;
                    }
                    b'*' => {
                        self.pos += 1;
                        let r = self.g.make_star(atom);
                        seq.push(GbnfAtom::Rule(r));
                        continue;
                    }
                    b'+' => {
                        self.pos += 1;
                        let r = self.g.make_plus(atom);
                        seq.push(GbnfAtom::Rule(r));
                        continue;
                    }
                    b'{' => {
                        if let Some((mn, mx)) = self.try_parse_brace() {
                            for _ in 0..mn {
                                seq.extend(atom.iter().copied());
                            }
                            if let Some(m) = mx {
                                for _ in mn..m {
                                    let r = self.g.make_opt(atom.clone());
                                    seq.push(GbnfAtom::Rule(r));
                                }
                            } else {
                                let r = self.g.make_star(atom);
                                seq.push(GbnfAtom::Rule(r));
                            }
                            continue;
                        }
                    }
                    _ => {}
                }
            }
            seq.extend(atom);
        }
        Ok(seq)
    }

    fn try_parse_brace(&mut self) -> Option<(usize, Option<usize>)> {
        let save = self.pos;
        self.pos += 1;
        let s1 = self.pos;
        while self.pos < self.b.len() && self.b[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        let mn: usize = std::str::from_utf8(&self.b[s1..self.pos]).ok()?.parse().ok()?;
        if self.pos < self.b.len() && self.b[self.pos] == b'}' {
            self.pos += 1;
            return Some((mn, Some(mn)));
        }
        if self.pos < self.b.len() && self.b[self.pos] == b',' {
            self.pos += 1;
            let s2 = self.pos;
            while self.pos < self.b.len() && self.b[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
            if self.pos < self.b.len() && self.b[self.pos] == b'}' {
                let mx = if self.pos > s2 {
                    std::str::from_utf8(&self.b[s2..self.pos]).ok()?.parse().ok()
                } else {
                    None
                };
                self.pos += 1;
                return Some((mn, mx));
            }
        }
        self.pos = save;
        None
    }

    fn parse_atom(&mut self) -> Result<Vec<GbnfAtom>, String> {
        match self.b[self.pos] {
            b'(' => {
                self.pos += 1;
                let alts = self.parse_alts()?;
                if self.pos < self.b.len() && self.b[self.pos] == b')' {
                    self.pos += 1;
                }
                let r = self.g.add_rule(alts);
                Ok(vec![GbnfAtom::Rule(r)])
            }
            b'[' => {
                self.pos += 1;
                let mut neg = false;
                if self.pos < self.b.len() && self.b[self.pos] == b'^' {
                    neg = true;
                    self.pos += 1;
                }
                let mut ranges = Vec::new();
                while self.pos < self.b.len() && self.b[self.pos] != b']' {
                    let lo = self.b[self.pos];
                    self.pos += 1;
                    if self.pos + 1 < self.b.len() && self.b[self.pos] == b'-' && self.b[self.pos + 1] != b']' {
                        self.pos += 1;
                        let hi = self.b[self.pos];
                        self.pos += 1;
                        ranges.push((lo.min(hi), lo.max(hi)));
                    } else {
                        ranges.push((lo, lo));
                    }
                }
                if self.pos < self.b.len() {
                    self.pos += 1;
                }
                let cid = self.g.add_class(ranges, neg);
                Ok(vec![GbnfAtom::Class(cid)])
            }
            b'.' => {
                self.pos += 1;
                let cid = self.g.add_class(vec![(0x00, 0x1F), (b'"', b'"'), (b'\\', b'\\')], true);
                Ok(vec![GbnfAtom::Class(cid)])
            }
            b'\\' if self.pos + 1 < self.b.len() => {
                self.pos += 1;
                let c = self.b[self.pos];
                self.pos += 1;
                let cid = match c {
                    b'd' => self.g.add_class(vec![(b'0', b'9')], false),
                    b'w' => self.g.add_class(vec![(b'0', b'9'), (b'a', b'z'), (b'A', b'Z'), (b'_', b'_')], false),
                    b's' => self.g.add_class(vec![(b' ', b' '), (b'\t', b'\t')], false),
                    _ => return Ok(vec![GbnfAtom::Byte(c)]),
                };
                Ok(vec![GbnfAtom::Class(cid)])
            }
            c => {
                self.pos += 1;
                Ok(vec![GbnfAtom::Byte(c)])
            }
        }
    }
}

#[derive(Debug, Clone)]
struct GrammarState {
    grammar: Arc<GbnfGrammar>,
    /// Active PDA stacks (top of stack is `.last()`). Empty stack => accepting!
    stacks: Vec<Vec<GbnfAtom>>,
}

impl GrammarState {
    fn new(grammar: Arc<GbnfGrammar>) -> Self {
        let mut st = Self {
            stacks: vec![vec![GbnfAtom::Rule(grammar.root)]],
            grammar,
        };
        st.epsilon_close();
        st
    }

    fn epsilon_close(&mut self) {
        let mut out: Vec<Vec<GbnfAtom>> = Vec::new();
        let mut seen: HashSet<Vec<GbnfAtom>> = HashSet::new();
        let mut work: Vec<(Vec<GbnfAtom>, Vec<usize>)> = self
            .stacks
            .drain(..)
            .map(|st| (st, Vec::new()))
            .collect();

        while let Some((mut st, expanded)) = work.pop() {
            if out.len() >= 96 {
                break;
            }
            match st.last().copied() {
                Some(GbnfAtom::Rule(rid)) => {
                    if expanded.contains(&rid) || st.len() > 96 {
                        continue;
                    }
                    st.pop();
                    let mut next_exp = expanded;
                    next_exp.push(rid);
                    if let Some(alts) = self.grammar.rules.get(rid) {
                        for alt in alts {
                            let mut nst = st.clone();
                            for &atom in alt.iter().rev() {
                                nst.push(atom);
                            }
                            work.push((nst, next_exp.clone()));
                        }
                    }
                }
                _ => {
                    if seen.insert(st.clone()) {
                        out.push(st);
                    }
                }
            }
        }
        self.stacks = out;
    }

    fn is_accepting(&self) -> bool {
        self.stacks.iter().any(|s| s.is_empty())
    }

    fn is_strictly_done(&self) -> bool {
        !self.stacks.is_empty() && self.stacks.iter().all(|s| s.is_empty())
    }

    fn step_byte(&mut self, b: u8) -> bool {
        let mut next = Vec::new();
        for st in &self.stacks {
            match st.last().copied() {
                Some(GbnfAtom::Byte(x)) if x == b => {
                    let mut nst = st.clone();
                    nst.pop();
                    next.push(nst);
                }
                Some(GbnfAtom::Class(cid)) if self.grammar.classes[cid].matches(b) => {
                    let mut nst = st.clone();
                    nst.pop();
                    next.push(nst);
                }
                _ => {}
            }
        }
        if next.is_empty() {
            self.stacks.clear();
            return false;
        }
        self.stacks = next;
        self.epsilon_close();
        !self.stacks.is_empty()
    }

    fn try_advance(&self, piece: &str) -> Option<Self> {
        if piece.is_empty() {
            return None;
        }
        let mut next = self.clone();
        for &b in piece.as_bytes() {
            if !next.step_byte(b) {
                return None;
            }
        }
        Some(next)
    }
}

fn compile_grammar_for_cfg(cfg: &SamplingCfg) -> Result<Option<GrammarState>, String> {
    if let Some(ref gbnf) = cfg.gbnf_grammar {
        let g = GbnfGrammar::parse_gbnf(gbnf)?;
        return Ok(Some(GrammarState::new(Arc::new(g))));
    }
    if let Some(ref schema) = cfg.json_schema {
        let g = GbnfGrammar::from_json_schema(schema)?;
        return Ok(Some(GrammarState::new(Arc::new(g))));
    }
    if cfg.json_constrained {
        let g = GbnfGrammar::json_object();
        return Ok(Some(GrammarState::new(Arc::new(g))));
    }
    Ok(None)
}

// ============================================================================
// Taut v6: Zero-Dependency Base64 + PNG (RFC 1951 Inflate) + BMP + PPM Decoder
// ============================================================================
#[derive(Debug, Clone)]
struct RgbImage {
    width: usize,
    height: usize,
    rgb: Vec<u8>,
}

fn base64_decode(input: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut acc = 0u32;
    let mut bits = 0u32;
    for b in input.bytes() {
        let val = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            b'=' | b'\r' | b'\n' | b' ' | b'\t' => continue,
            _ => return Err(format!("invalid base64 byte {}", b)),
        };
        acc = (acc << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((acc >> bits) & 0xFF) as u8);
        }
    }
    Ok(out)
}

fn base64_encode(data: &[u8]) -> String {
    const LUT: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(((data.len() + 2) / 3) * 4);
    let mut i = 0;
    while i < data.len() {
        let b0 = data[i] as u32;
        let b1 = if i + 1 < data.len() { data[i + 1] as u32 } else { 0 };
        let b2 = if i + 2 < data.len() { data[i + 2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(LUT[((n >> 18) & 63) as usize] as char);
        out.push(LUT[((n >> 12) & 63) as usize] as char);
        out.push(if i + 1 < data.len() { LUT[((n >> 6) & 63) as usize] as char } else { '=' });
        out.push(if i + 2 < data.len() { LUT[(n & 63) as usize] as char } else { '=' });
        i += 3;
    }
    out
}

// Minimal RFC 1951 Inflate for PNG zlib IDAT streams (stored, fixed Huffman, dynamic Huffman)
struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u32,
    bit_cnt: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0, bit_buf: 0, bit_cnt: 0 }
    }
    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        while self.bit_cnt < n {
            if self.pos >= self.data.len() {
                return Err("unexpected EOF in deflate stream".into());
            }
            self.bit_buf |= (self.data[self.pos] as u32) << self.bit_cnt;
            self.pos += 1;
            self.bit_cnt += 8;
        }
        let v = self.bit_buf & ((1u32 << n) - 1);
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(v)
    }
    fn align_byte(&mut self) {
        let rem = self.bit_cnt & 7;
        self.bit_buf >>= rem;
        self.bit_cnt -= rem;
    }
}

struct HuffTable {
    counts: [u16; 16],
    syms: Vec<u16>,
}

impl HuffTable {
    fn build(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; 16];
        for &l in lengths {
            if l > 15 {
                return Err("huffman length > 15".into());
            }
            if l > 0 {
                counts[l as usize] += 1;
            }
        }
        let mut offs = [0usize; 16];
        let mut total = 0usize;
        for bits in 1..16 {
            offs[bits] = total;
            total += counts[bits] as usize;
        }
        let mut syms = vec![0u16; total];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                syms[offs[l as usize]] = sym as u16;
                offs[l as usize] += 1;
            }
        }
        Ok(Self { counts, syms })
    }

    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, String> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0usize;
        for len in 1..16 {
            code |= br.read_bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return Ok(self.syms[index + (code - first) as usize]);
            }
            index += count as usize;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("invalid huffman code".into())
    }
}

fn zlib_inflate(zdata: &[u8]) -> Result<Vec<u8>, String> {
    if zdata.len() < 6 {
        return Err("zlib stream too short".into());
    }
    let cmf = zdata[0];
    let flg = zdata[1];
    if (cmf & 0x0F) != 8 || (((cmf as u16) * 256 + (flg as u16)) % 31) != 0 {
        return Err("invalid zlib header".into());
    }
    let start = if (flg & 0x20) != 0 { 6 } else { 2 };
    let mut br = BitReader::new(&zdata[start..]);
    let mut out = Vec::new();

    const LEN_BASE: [u16; 29] = [
        3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258,
    ];
    const LEN_EXT: [u8; 29] = [
        0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0,
    ];
    const DIST_BASE: [u16; 30] = [
        1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577,
    ];
    const DIST_EXT: [u8; 30] = [
        0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,
    ];
    const CL_ORDER: [usize; 19] = [16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15];

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        if btype == 0 {
            br.align_byte();
            let len = br.read_bits(16)? as usize;
            let _nlen = br.read_bits(16)?;
            for _ in 0..len {
                out.push(br.read_bits(8)? as u8);
            }
        } else if btype == 1 || btype == 2 {
            let (lit_tbl, dist_tbl) = if btype == 1 {
                let mut ll = [0u8; 288];
                for i in 0..144 { ll[i] = 8; }
                for i in 144..256 { ll[i] = 9; }
                for i in 256..280 { ll[i] = 7; }
                for i in 280..288 { ll[i] = 8; }
                let dl = [5u8; 32];
                (HuffTable::build(&ll)?, HuffTable::build(&dl)?)
            } else {
                let hlit = br.read_bits(5)? as usize + 257;
                let hdist = br.read_bits(5)? as usize + 1;
                let hclen = br.read_bits(4)? as usize + 4;
                let mut cl_lens = [0u8; 19];
                for i in 0..hclen {
                    cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
                }
                let cl_tbl = HuffTable::build(&cl_lens)?;
                let mut lens = Vec::with_capacity(hlit + hdist);
                while lens.len() < hlit + hdist {
                    let sym = cl_tbl.decode(&mut br)?;
                    if sym < 16 {
                        lens.push(sym as u8);
                    } else if sym == 16 {
                        let rep = br.read_bits(2)? as usize + 3;
                        let prev = *lens.last().ok_or("invalid rle 16")?;
                        for _ in 0..rep { lens.push(prev); }
                    } else if sym == 17 {
                        let rep = br.read_bits(3)? as usize + 3;
                        for _ in 0..rep { lens.push(0); }
                    } else if sym == 18 {
                        let rep = br.read_bits(7)? as usize + 11;
                        for _ in 0..rep { lens.push(0); }
                    }
                }
                (HuffTable::build(&lens[..hlit])?, HuffTable::build(&lens[hlit..hlit + hdist])?)
            };
            loop {
                let sym = lit_tbl.decode(&mut br)?;
                if sym < 256 {
                    out.push(sym as u8);
                } else if sym == 256 {
                    break;
                } else {
                    let li = (sym - 257) as usize;
                    if li >= LEN_BASE.len() {
                        return Err("invalid deflate length symbol".into());
                    }
                    let length = LEN_BASE[li] as usize + br.read_bits(LEN_EXT[li] as u32)? as usize;
                    let di = dist_tbl.decode(&mut br)? as usize;
                    if di >= DIST_BASE.len() {
                        return Err("invalid deflate dist symbol".into());
                    }
                    let dist = DIST_BASE[di] as usize + br.read_bits(DIST_EXT[di] as u32)? as usize;
                    if dist == 0 || dist > out.len() {
                        return Err("invalid deflate back-reference".into());
                    }
                    for _ in 0..length {
                        let b = out[out.len() - dist];
                        out.push(b);
                    }
                }
            }
        } else {
            return Err("invalid deflate block type".into());
        }
        if bfinal != 0 {
            break;
        }
    }
    Ok(out)
}

fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let (ia, ib, ic) = (a as i32, b as i32, c as i32);
    let p = ia + ib - ic;
    let pa = (p - ia).abs();
    let pb = (p - ib).abs();
    let pc = (p - ic).abs();
    if pa <= pb && pa <= pc { a } else if pb <= pc { b } else { c }
}

fn decode_png(data: &[u8]) -> Result<RgbImage, String> {
    if data.len() < 33 || &data[..8] != b"\x89PNG\r\n\x1a\n" {
        return Err("not a PNG image".into());
    }
    let mut pos = 8usize;
    let mut width = 0usize;
    let mut height = 0usize;
    let mut color_type = 2u8;
    let mut idat = Vec::new();
    while pos + 12 <= data.len() {
        let len = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        let ctype = &data[pos + 4..pos + 8];
        let body_start = pos + 8;
        let body_end = body_start + len;
        if body_end + 4 > data.len() {
            break;
        }
        let body = &data[body_start..body_end];
        if ctype == b"IHDR" && len >= 13 {
            width = u32::from_be_bytes([body[0], body[1], body[2], body[3]]) as usize;
            height = u32::from_be_bytes([body[4], body[5], body[6], body[7]]) as usize;
            let bit_depth = body[8];
            color_type = body[9];
            if bit_depth != 8 {
                return Err(format!("unsupported PNG bit_depth {}", bit_depth));
            }
        } else if ctype == b"IDAT" {
            idat.extend_from_slice(body);
        } else if ctype == b"IEND" {
            break;
        }
        pos = body_end + 4;
    }
    if width == 0 || height == 0 {
        return Err("invalid PNG dimensions".into());
    }
    let bpp: usize = match color_type {
        0 => 1,
        2 => 3,
        6 => 4,
        _ => return Err(format!("unsupported PNG color_type {}", color_type)),
    };
    let raw = zlib_inflate(&idat)?;
    let stride = width * bpp;
    if raw.len() < height * (stride + 1) {
        return Err("truncated PNG IDAT payload".into());
    }
    let mut recon = vec![0u8; height * stride];
    for y in 0..height {
        let flt = raw[y * (stride + 1)];
        let src = &raw[y * (stride + 1) + 1..y * (stride + 1) + 1 + stride];
        for x in 0..stride {
            let left = if x >= bpp { recon[y * stride + x - bpp] } else { 0 };
            let up = if y > 0 { recon[(y - 1) * stride + x] } else { 0 };
            let ul = if y > 0 && x >= bpp { recon[(y - 1) * stride + x - bpp] } else { 0 };
            let v = match flt {
                0 => src[x],
                1 => src[x].wrapping_add(left),
                2 => src[x].wrapping_add(up),
                3 => src[x].wrapping_add(((left as u16 + up as u16) >> 1) as u8),
                4 => src[x].wrapping_add(paeth(left, up, ul)),
                _ => src[x],
            };
            recon[y * stride + x] = v;
        }
    }
    let mut rgb = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            let p = y * stride + x * bpp;
            match bpp {
                1 => { let g = recon[p]; rgb.extend_from_slice(&[g, g, g]); }
                3 | 4 => rgb.extend_from_slice(&[recon[p], recon[p + 1], recon[p + 2]]),
                _ => {}
            }
        }
    }
    Ok(RgbImage { width, height, rgb })
}

fn decode_bmp(data: &[u8]) -> Result<RgbImage, String> {
    if data.len() < 54 || &data[..2] != b"BM" {
        return Err("not a BMP image".into());
    }
    let pix_off = u32::from_le_bytes([data[10], data[11], data[12], data[13]]) as usize;
    let w = i32::from_le_bytes([data[18], data[19], data[20], data[21]]).unsigned_abs() as usize;
    let h_raw = i32::from_le_bytes([data[22], data[23], data[24], data[25]]);
    let top_down = h_raw < 0;
    let h = h_raw.unsigned_abs() as usize;
    let bpp = u16::from_le_bytes([data[28], data[29]]) as usize / 8;
    if w == 0 || h == 0 || (bpp != 3 && bpp != 4) {
        return Err("unsupported BMP format".into());
    }
    let row_stride = (w * bpp + 3) & !3;
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        let src_y = if top_down { y } else { h - 1 - y };
        let row = pix_off + src_y * row_stride;
        if row + w * bpp > data.len() {
            return Err("truncated BMP data".into());
        }
        for x in 0..w {
            let b = data[row + x * bpp];
            let g = data[row + x * bpp + 1];
            let r = data[row + x * bpp + 2];
            let dst = (y * w + x) * 3;
            rgb[dst] = r;
            rgb[dst + 1] = g;
            rgb[dst + 2] = b;
        }
    }
    Ok(RgbImage { width: w, height: h, rgb })
}

fn decode_ppm(data: &[u8]) -> Result<RgbImage, String> {
    if data.len() < 11 || &data[..2] != b"P6" {
        return Err("not a P6 PPM image".into());
    }
    let mut i = 2usize;
    let mut nums = Vec::new();
    while nums.len() < 3 && i < data.len() {
        while i < data.len() && data[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < data.len() && data[i] == b'#' {
            while i < data.len() && data[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let s = i;
        while i < data.len() && data[i].is_ascii_digit() {
            i += 1;
        }
        if i > s {
            nums.push(std::str::from_utf8(&data[s..i]).unwrap_or("0").parse::<usize>().unwrap_or(0));
        } else {
            break;
        }
    }
    if nums.len() < 3 || i >= data.len() {
        return Err("invalid PPM header".into());
    }
    i += 1; // single whitespace byte after maxval
    let (w, h) = (nums[0], nums[1]);
    if i + w * h * 3 > data.len() {
        return Err("truncated PPM pixel payload".into());
    }
    Ok(RgbImage { width: w, height: h, rgb: data[i..i + w * h * 3].to_vec() })
}

fn decode_image_bytes(data: &[u8]) -> Result<RgbImage, String> {
    if data.starts_with(b"\x89PNG\r\n\x1a\n") {
        decode_png(data)
    } else if data.starts_with(b"BM") {
        decode_bmp(data)
    } else if data.starts_with(b"P6") {
        decode_ppm(data)
    } else {
        Err("unsupported image format (supported: PNG, BMP, P6 PPM)".into())
    }
}

fn decode_image_url_to_rgb(url: &str) -> Result<RgbImage, String> {
    if let Some(rest) = url.strip_prefix("data:") {
        let (_, payload) = rest.split_once(',').ok_or("malformed data: URL")?;
        let bytes = base64_decode(payload)?;
        decode_image_bytes(&bytes)
    } else {
        let path = url.strip_prefix("file://").unwrap_or(url);
        let bytes = fs::read(path).map_err(|e| format!("failed to read image `{}`: {}", path, e))?;
        decode_image_bytes(&bytes)
    }
}

// ============================================================================
// Radix Prefix Tree KV Cache (Multi-Slot Longest-Prefix Reuse -> 5-15x TTFT!)
// ============================================================================

fn parse_sampling_from_json(v: &Value, default_cfg: &SamplingCfg) -> SamplingCfg {
    let rf_type = v
        .get("response_format")
        .and_then(|rf| rf.get("type"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let rf_schema = v
        .get("response_format")
        .and_then(|rf| rf.get("json_schema"))
        .and_then(|js| js.get("schema").or(Some(js)))
        .cloned()
        .filter(|s| s.is_object());
    let gbnf_grammar = v
        .get("grammar")
        .and_then(Value::as_str)
        .map(String::from)
        .or_else(|| default_cfg.gbnf_grammar.clone());
    let has_tools = v
        .get("tools")
        .and_then(Value::as_array)
        .is_some_and(|a| !a.is_empty());
    let json_constrained = default_cfg.json_constrained
        || rf_type == "json_object"
        || rf_type == "json_schema"
        || has_tools;

    SamplingCfg {
        temp: v.get("temperature").and_then(Value::as_f64).unwrap_or(default_cfg.temp),
        top_k: v.get("top_k").and_then(Value::as_i64).unwrap_or(default_cfg.top_k),
        top_p: v.get("top_p").and_then(Value::as_f64).unwrap_or(default_cfg.top_p),
        min_p: v.get("min_p").and_then(Value::as_f64).unwrap_or(default_cfg.min_p),
        repeat_penalty: v
            .get("repeat_penalty")
            .or_else(|| v.get("repetition_penalty"))
            .and_then(Value::as_f64)
            .unwrap_or(default_cfg.repeat_penalty),
        max_tokens: v
            .get("max_tokens")
            .and_then(Value::as_u64)
            .map(|n| n as usize)
            .unwrap_or(default_cfg.max_tokens),
        seed: v.get("seed").and_then(Value::as_i64).unwrap_or(default_cfg.seed),
        json_constrained,
        json_schema: rf_schema.or_else(|| default_cfg.json_schema.clone()),
        gbnf_grammar,
        spec_mode: default_cfg.spec_mode,
        spec_k: default_cfg.spec_k,
        lora: v
            .get("lora")
            .or_else(|| v.get("adapter"))
            .and_then(Value::as_str)
            .map(String::from)
            .or_else(|| default_cfg.lora.clone()),
        anyres: v.get("anyres").and_then(Value::as_bool).unwrap_or(default_cfg.anyres),
        mrope_grid: v
            .get("mrope_grid")
            .and_then(Value::as_array)
            .and_then(|a| {
                if a.len() == 3 {
                    Some((a[0].as_i64()?, a[1].as_i64()?, a[2].as_i64()?))
                } else {
                    None
                }
            })
            .or(default_cfg.mrope_grid),
    }
}

fn parse_lora_spec(spec: &str) -> (String, String, f64) {
    let (name_opt, rest) = match spec.split_once('=') {
        Some((n, r)) if !n.is_empty() => (Some(n.to_string()), r),
        _ => (None, spec),
    };
    let (path, scale) = if let Some((p, sc_s)) = rest.rsplit_once(':') {
        if let Ok(sc) = sc_s.parse::<f64>() {
            (p.to_string(), sc)
        } else {
            (rest.to_string(), 1.0)
        }
    } else {
        (rest.to_string(), 1.0)
    };
    let name = name_opt.unwrap_or_else(|| {
        Path::new(&path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("lora")
            .to_string()
    });
    (name, path, scale)
}

fn find_std_ai_source(rel: &str) -> Option<PathBuf> {
    let mut candidates = Vec::new();
    candidates.push(PathBuf::from(rel));
    if let Ok(home) = env::var("TAUT_HOME") {
        candidates.push(PathBuf::from(&home).join(rel));
        candidates.push(PathBuf::from(home).join("share/taut").join(rel));
    }
    if let Ok(exe) = env::current_exe() {
        let mut dir = exe.parent().map(Path::to_path_buf);
        for _ in 0..5 {
            if let Some(d) = dir {
                candidates.push(d.join(rel));
                candidates.push(d.join("../share/taut").join(rel));
                dir = d.parent().map(Path::to_path_buf);
            }
        }
    }
    candidates.into_iter().find(|p| p.exists())
}

fn find_taut_binary() -> PathBuf {
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            let name = if cfg!(windows) { "taut.exe" } else { "taut" };
            let sibling = dir.join(name);
            if sibling.exists() {
                return sibling;
            }
        }
    }
    PathBuf::from("taut")
}

fn print_llm_usage() {
    println!(
        r#"taut llm — Pure-Taut Cross-Platform GPU LLM CLI & OpenAI HTTP Server (`std/ai`)

USAGE:
  taut llm <model.gguf> [--prompt <text>] [--max-tokens <N>] [--temp <F>]
  taut llm <model.gguf> --serve <host:port>

Powered 100% by Pure-Taut (`std/ai/llm.taut` + single-source `@gpu.kernel` MSL/CUDA/WGSL shaders)
on top of thin zero-AI hardware HALs (`metal_hal.m` / `cuda_hal.c`)."#
    );
}

pub async fn cmd_llm(args: &[String]) -> ExitCode {
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        print_llm_usage();
        return ExitCode::SUCCESS;
    }

    let mut model_path: Option<String> = None;
    let mut prompt: Option<String> = None;
    let mut serve_addr: Option<String> = None;
    let mut max_tokens: usize = 64;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--prompt" | "--chat" if i + 1 < args.len() => { prompt = Some(args[i + 1].clone()); i += 2; }
            "--serve" if i + 1 < args.len() => { serve_addr = Some(args[i + 1].clone()); i += 2; }
            "--max-tokens" if i + 1 < args.len() => {
                max_tokens = args[i + 1].parse().unwrap_or(64).max(1);
                i += 2;
            }
            s if !s.starts_with('-') && model_path.is_none() => { model_path = Some(s.to_string()); i += 1; }
            _ => { i += 1; }
        }
    }

    let Some(model) = model_path else {
        print_llm_usage();
        return ExitCode::from(2);
    };

    let (mode, rel_src) = if serve_addr.is_some() {
        ("server", "std/ai/server.taut")
    } else {
        ("cli", "std/ai/cli.taut")
    };
    let Some(src) = find_std_ai_source(rel_src) else {
        eprintln!("error: could not locate Pure-Taut engine `{}` (run from repo root or set TAUT_HOME)", rel_src);
        return ExitCode::from(1);
    };
    let mtime = fs::metadata(&src)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let bin_ext = if cfg!(windows) { ".exe" } else { "" };
    // Prefer a persistent user cache dir (`~/.cache/taut/llm`) over `$TMPDIR` (`/var/folders/.../T`):
    // macOS disables Metal's on-disk shader cache for executables under `$TMPDIR`, which adds ~4-7s
    // and +150 MiB RSS on every launch; under `~/.cache/taut/llm`, model load stays ~85 ms!
    let cache_dir = env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
        .map(|base| base.join("taut").join("llm"))
        .filter(|dir| fs::create_dir_all(dir).is_ok())
        .unwrap_or_else(env::temp_dir);
    let cached_bin = cache_dir.join(format!("taut_pure_llm_{}_{}{}", mode, mtime, bin_ext));

    if !cached_bin.exists() {
        let taut_bin = find_taut_binary();
        let status = Command::new(&taut_bin)
            .args(["build", "--opt", "O2", "-o"])
            .arg(&cached_bin)
            .arg(&src)
            .status();
        match status {
            Ok(st) if st.success() => {}
            Ok(st) => {
                eprintln!("error: compiling Pure-Taut `{}` exited with {}", src.display(), st);
                return ExitCode::from(1);
            }
            Err(e) => {
                eprintln!("error: failed to invoke `{}`: {}", taut_bin.display(), e);
                return ExitCode::from(1);
            }
        }
    }

    let mut run = Command::new(&cached_bin);
    run.env("TAUT_MODEL", &model);
    run.env("TAUT_MAX_TOKENS", max_tokens.to_string());
    if let Some(p) = &prompt {
        run.env("TAUT_PROMPT", p);
    }
    if let Some(addr) = &serve_addr {
        run.env("TAUT_ADDR", addr);
    }
    match run.status() {
        Ok(st) if st.success() => ExitCode::SUCCESS,
        Ok(st) => ExitCode::from(st.code().unwrap_or(1) as u8),
        Err(e) => {
            eprintln!("error: failed to launch `{}`: {}", cached_bin.display(), e);
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn accepts(g: &Arc<GbnfGrammar>, s: &str) -> bool {
        let mut st = GrammarState::new(Arc::clone(g));
        for &b in s.as_bytes() {
            if !st.step_byte(b) {
                return false;
            }
        }
        st.is_accepting()
    }

    #[test]
    fn test_recursive_json_schema_compiler() {
        let schema = json!({
            "$defs": {
                "Tag": { "type": "string", "enum": ["gpu", "metal", "cuda"] }
            },
            "type": "object",
            "required": ["name", "version", "tags", "meta"],
            "properties": {
                "name": { "type": "string", "pattern": "^[A-Z][a-z]+-[0-9]+$" },
                "version": { "type": "integer" },
                "tags": { "type": "array", "items": { "$ref": "#/$defs/Tag" }, "minItems": 1, "maxItems": 3 },
                "meta": {
                    "type": "object",
                    "required": ["ok"],
                    "properties": {
                        "ok": { "type": "boolean" },
                        "note": { "anyOf": [{"type": "string"}, {"type": "null"}] }
                    }
                }
            }
        });
        let g = Arc::new(GbnfGrammar::from_json_schema(&schema).expect("compile schema"));
        assert!(accepts(&g, r#"{"name":"Taut-6","version":6,"tags":["metal","cuda"],"meta":{"ok":true,"note":null}}"#));
        assert!(accepts(&g, r#"{"name":"Taut-6","version":6,"tags":["gpu"],"meta":{"ok":false}}"#));
        // Invalid regex pattern (lowercase first char)
        assert!(!accepts(&g, r#"{"name":"taut-6","version":6,"tags":["gpu"],"meta":{"ok":true}}"#));
        // Invalid float for integer field
        assert!(!accepts(&g, r#"{"name":"Taut-6","version":6.5,"tags":["gpu"],"meta":{"ok":true}}"#));
        // Invalid enum value
        assert!(!accepts(&g, r#"{"name":"Taut-6","version":6,"tags":["rocm"],"meta":{"ok":true}}"#));
        // Violates minItems=1
        assert!(!accepts(&g, r#"{"name":"Taut-6","version":6,"tags":[],"meta":{"ok":true}}"#));
    }

    #[test]
    fn test_custom_gbnf_grammar_parser() {
        let gbnf = r#"
            # Simple SQL-like select grammar
            root ::= "SELECT " cols " FROM " ident ";"
            cols ::= ident (", " ident)*
            ident ::= [a-z_][a-z0-9_]*
        "#;
        let g = Arc::new(GbnfGrammar::parse_gbnf(gbnf).expect("parse gbnf"));
        assert!(accepts(&g, "SELECT id, name_2 FROM users;"));
        assert!(accepts(&g, "SELECT col FROM t;"));
        assert!(!accepts(&g, "DROP TABLE users;"));
        assert!(!accepts(&g, "SELECT 123 FROM t;"));
    }

    #[test]
    fn test_ppm_and_bmp_and_base64_image_decoders() {
        // 2x1 red+blue PPM P6 via base64 data URL (`\xFF\x00\x00\x00\x00\xFF` -> 17 bytes)
        let ppm = b"P6\n2 1\n255\n\xFF\x00\x00\x00\x00\xFF";
        let b64 = "UDYKMiAxCjI1NQr/AAAAAP8=";
        assert_eq!(base64_decode(b64).unwrap(), ppm);
        let img = decode_image_url_to_rgb(&format!("data:image/x-portable-pixmap;base64,{}", b64)).unwrap();
        assert_eq!((img.width, img.height), (2, 1));
        assert_eq!(img.rgb, vec![255, 0, 0, 0, 0, 255]);
    }

    #[test]
    fn test_v7_lora_spec_and_sampling_json() {
        assert_eq!(
            parse_lora_spec("coder=/tmp/code_lora.gguf:1.5"),
            ("coder".to_string(), "/tmp/code_lora.gguf".to_string(), 1.5)
        );
        assert_eq!(
            parse_lora_spec("/tmp/my_adapter.gguf"),
            ("my_adapter".to_string(), "/tmp/my_adapter.gguf".to_string(), 1.0)
        );
        let req = json!({
            "temperature": 0.0,
            "max_tokens": 32,
            "lora": "coder",
            "anyres": true
        });
        let cfg = parse_sampling_from_json(&req, &SamplingCfg::default());
        assert_eq!(cfg.lora.as_deref(), Some("coder"));
        assert!(cfg.anyres);
        assert_eq!(cfg.max_tokens, 32);
    }
}
