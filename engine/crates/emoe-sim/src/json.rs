//! Minimal zero-dependency deterministic JSON serializer.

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

    pub fn kv_u64(&mut self, k: &str, v: u64) {
        self.key(k);
        self.buf.push_str(&v.to_string());
        self.mark_written();
    }

    pub fn kv_bool(&mut self, k: &str, v: bool) {
        self.key(k);
        self.buf.push_str(if v { "true" } else { "false" });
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
