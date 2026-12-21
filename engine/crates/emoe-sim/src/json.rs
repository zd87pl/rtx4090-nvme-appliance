//! Minimal zero-dependency deterministic JSON serializer and strict parser.

use std::collections::BTreeMap;

pub struct JsonWriter {
    buf: String,
    needs_comma: Vec<bool>,
}

impl Default for JsonWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl JsonWriter {
    pub fn new() -> Self {
        Self {
            buf: String::with_capacity(1024),
            needs_comma: Vec::new(),
        }
    }

    pub fn begin_obj(&mut self) {
        self.comma_if_needed();
        self.buf.push('{');
        self.needs_comma.push(false);
    }

    pub fn end_obj(&mut self) {
        self.needs_comma.pop();
        self.buf.push('}');
        if let Some(top) = self.needs_comma.last_mut() {
            *top = true;
        }
    }

    pub fn begin_arr(&mut self) {
        self.comma_if_needed();
        self.buf.push('[');
        self.needs_comma.push(false);
    }

    pub fn end_arr(&mut self) {
        self.needs_comma.pop();
        self.buf.push(']');
        if let Some(top) = self.needs_comma.last_mut() {
            *top = true;
        }
    }

    pub fn key(&mut self, k: &str) {
        self.comma_if_needed();
        write_escaped(&mut self.buf, k);
        self.buf.push(':');
        if let Some(top) = self.needs_comma.last_mut() {
            *top = false;
        }
    }

    pub fn kv_str(&mut self, k: &str, v: &str) {
        self.key(k);
        write_escaped(&mut self.buf, v);
        self.mark_written();
    }

    pub fn kv_str_opt(&mut self, k: &str, v: Option<&str>) {
        self.key(k);
        match v {
            Some(s) => write_escaped(&mut self.buf, s),
            None => self.buf.push_str("null"),
        }
        self.mark_written();
    }

    pub fn kv_u64(&mut self, k: &str, v: u64) {
        self.key(k);
        self.buf.push_str(&v.to_string());
        self.mark_written();
    }

    pub fn kv_u64_opt(&mut self, k: &str, v: Option<u64>) {
        self.key(k);
        match v {
            Some(n) => self.buf.push_str(&n.to_string()),
            None => self.buf.push_str("null"),
        }
        self.mark_written();
    }

    pub fn kv_bool(&mut self, k: &str, v: bool) {
        self.key(k);
        self.buf.push_str(if v { "true" } else { "false" });
        self.mark_written();
    }

    pub fn kv_bool_opt(&mut self, k: &str, v: Option<bool>) {
        self.key(k);
        match v {
            Some(b) => self.buf.push_str(if b { "true" } else { "false" }),
            None => self.buf.push_str("null"),
        }
        self.mark_written();
    }

    pub fn kv_f64(&mut self, k: &str, v: f64) {
        self.key(k);
        if v.is_finite() {
            self.buf.push_str(&format!("{v:.6}"));
        } else {
            self.buf.push_str("0.0");
        }
        self.mark_written();
    }

    pub fn kv_f64_opt(&mut self, k: &str, v: Option<f64>) {
        self.key(k);
        match v {
            Some(n) if n.is_finite() => self.buf.push_str(&format!("{n:.6}")),
            _ => self.buf.push_str("null"),
        }
        self.mark_written();
    }

    pub fn push_str(&mut self, v: &str) {
        self.comma_if_needed();
        write_escaped(&mut self.buf, v);
        self.mark_written();
    }

    pub fn push_u64(&mut self, v: u64) {
        self.comma_if_needed();
        self.buf.push_str(&v.to_string());
        self.mark_written();
    }

    pub fn push_f64(&mut self, v: f64) {
        self.comma_if_needed();
        if v.is_finite() {
            self.buf.push_str(&format!("{v:.6}"));
        } else {
            self.buf.push_str("0.0");
        }
        self.mark_written();
    }

    pub fn finish(self) -> String {
        self.buf
    }

    fn comma_if_needed(&mut self) {
        if let Some(top) = self.needs_comma.last_mut() {
            if *top {
                self.buf.push(',');
            }
        }
    }

    fn mark_written(&mut self) {
        if let Some(top) = self.needs_comma.last_mut() {
            *top = true;
        }
    }
}

pub fn write_escaped(buf: &mut String, s: &str) {
    buf.push('"');
    for ch in s.chars() {
        match ch {
            '"' => buf.push_str("\\\""),
            '\\' => buf.push_str("\\\\"),
            '\n' => buf.push_str("\\n"),
            '\r' => buf.push_str("\\r"),
            '\t' => buf.push_str("\\t"),
            c if (c as u32) < 0x20 => buf.push_str(&format!("\\u{:04x}", c as u32)),
            c => buf.push(c),
        }
    }
    buf.push('"');
}

/// Owned JSON AST used by zero-dependency config/profile/trace parsers.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    Integer(i64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    pub fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(arr) => Some(arr),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(n) => Some(*n),
            Self::Integer(i) => Some(*i as f64),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Integer(i) if *i >= 0 => Some(*i as u64),
            _ => None,
        }
    }

    pub fn as_u32(&self) -> Option<u32> {
        self.as_u64().and_then(|v| u32::try_from(v).ok())
    }
}

/// Strictly parse a single JSON value from `input`.
pub fn parse_json(input: &str) -> Result<JsonValue, String> {
    let mut parser = Parser {
        bytes: input.as_bytes(),
        pos: 0,
    };
    parser.skip_ws();
    let val = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(format!("trailing characters at byte {}", parser.pos));
    }
    Ok(val)
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

const MAX_DEPTH: usize = 64;

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let b = self.bytes.get(self.pos).copied()?;
        self.pos += 1;
        Some(b)
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, String> {
        if depth > MAX_DEPTH {
            return Err("JSON nesting depth exceeded".into());
        }
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object(depth + 1),
            Some(b'[') => self.parse_array(depth + 1),
            Some(b'"') => self.parse_string().map(JsonValue::String),
            Some(b't') => self.expect_literal(b"true", JsonValue::Bool(true)),
            Some(b'f') => self.expect_literal(b"false", JsonValue::Bool(false)),
            Some(b'n') => self.expect_literal(b"null", JsonValue::Null),
            Some(b'-') | Some(b'0'..=b'9') => self.parse_number(),
            Some(b) => Err(format!(
                "unexpected byte '{}' (0x{b:02x}) at byte {}",
                b as char, self.pos
            )),
            None => Err("unexpected end of JSON input".into()),
        }
    }

    fn expect_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, String> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(format!("invalid literal at byte {}", self.pos))
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, String> {
        self.bump(); // '{'
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.bump();
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(format!("expected object key string at byte {}", self.pos));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.bump() != Some(b':') {
                return Err(format!("expected ':' after key at byte {}", self.pos));
            }
            let val = self.parse_value(depth)?;
            map.insert(key, val);
            self.skip_ws();
            match self.bump() {
                Some(b',') => continue,
                Some(b'}') => break,
                _ => return Err(format!("expected ',' or '}}' at byte {}", self.pos)),
            }
        }
        Ok(JsonValue::Object(map))
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, String> {
        self.bump(); // '['
        let mut arr = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.bump();
            return Ok(JsonValue::Array(arr));
        }
        loop {
            arr.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.bump() {
                Some(b',') => continue,
                Some(b']') => break,
                _ => return Err(format!("expected ',' or ']' at byte {}", self.pos)),
            }
        }
        Ok(JsonValue::Array(arr))
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.bump(); // '"'
        let mut out = String::new();
        while let Some(b) = self.bump() {
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self
                        .bump()
                        .ok_or_else(|| "unterminated escape sequence".to_string())?;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\x08'),
                        b'f' => out.push('\x0c'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            let ch = if (0xD800..=0xDBFF).contains(&code) {
                                if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                    return Err("unpaired UTF-16 high surrogate".into());
                                }
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err("invalid UTF-16 low surrogate".into());
                                }
                                let combined = 0x10000
                                    + (((u32::from(code) - 0xD800) << 10)
                                        | (u32::from(low) - 0xDC00));
                                char::from_u32(combined)
                                    .ok_or_else(|| "invalid Unicode scalar".to_string())?
                            } else {
                                char::from_u32(u32::from(code))
                                    .ok_or_else(|| "invalid Unicode escape".to_string())?
                            };
                            out.push(ch);
                        }
                        other => {
                            return Err(format!(
                                "invalid escape '\\{}' at byte {}",
                                other as char, self.pos
                            ))
                        }
                    }
                }
                b if b < 0x20 => {
                    return Err(format!("unescaped control character at byte {}", self.pos))
                }
                b if b < 0x80 => out.push(b as char),
                _ => {
                    // Decode UTF-8 sequence starting at self.pos - 1
                    let start = self.pos - 1;
                    let slice = &self.bytes[start..];
                    let rest = std::str::from_utf8(slice).map_err(|e| {
                        let valid_len = e.valid_up_to();
                        if valid_len == 0 {
                            format!("invalid UTF-8 at byte {start}")
                        } else {
                            String::new()
                        }
                    });
                    let ch = match rest {
                        Ok(s) => s.chars().next(),
                        Err(msg) if !msg.is_empty() => return Err(msg),
                        Err(_) => {
                            let end = (start + 4).min(self.bytes.len());
                            let mut found = None;
                            for len in 2..=(end - start) {
                                if let Ok(s) = std::str::from_utf8(&self.bytes[start..start + len])
                                {
                                    found = s.chars().next();
                                    break;
                                }
                            }
                            found
                        }
                    }
                    .ok_or_else(|| format!("invalid UTF-8 at byte {start}"))?;
                    self.pos = start + ch.len_utf8();
                    out.push(ch);
                }
            }
        }
        Err("unterminated JSON string".into())
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        let slice = self
            .bytes
            .get(self.pos..self.pos + 4)
            .ok_or_else(|| "truncated \\u escape".to_string())?;
        let s = std::str::from_utf8(slice).map_err(|_| "invalid \\u escape bytes".to_string())?;
        self.pos += 4;
        u16::from_str_radix(s, 16).map_err(|_| format!("invalid \\u{s} hex escape"))
    }

    fn parse_number(&mut self) -> Result<JsonValue, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(format!("invalid number at byte {start}")),
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(format!("expected digit after '.' at byte {}", self.pos));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(format!("expected exponent digit at byte {}", self.pos));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let raw = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid number UTF-8".to_string())?;
        if !is_float {
            if let Ok(i) = raw.parse::<i64>() {
                return Ok(JsonValue::Integer(i));
            }
        }
        let n = raw
            .parse::<f64>()
            .map_err(|e| format!("invalid number '{raw}': {e}"))?;
        if !n.is_finite() {
            return Err(format!("non-finite number '{raw}'"));
        }
        Ok(JsonValue::Number(n))
    }
}
