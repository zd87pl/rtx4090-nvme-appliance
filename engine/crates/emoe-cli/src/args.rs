//! Minimal zero-dependency CLI argument helper.

pub struct ArgCursor {
    args: Vec<String>,
    idx: usize,
}

impl ArgCursor {
    pub fn new(args: Vec<String>) -> Self {
        Self { args, idx: 0 }
    }

    pub fn next_value(&mut self, flag: &str) -> Result<String, String> {
        self.next()
            .ok_or_else(|| format!("missing value for {flag}"))
    }

    pub fn parse_value<T: std::str::FromStr>(&mut self, flag: &str) -> Result<T, String>
    where
        T::Err: std::fmt::Display,
    {
        let raw = self.next_value(flag)?;
        raw.parse::<T>()
            .map_err(|e| format!("invalid value '{raw}' for {flag}: {e}"))
    }
}

impl Iterator for ArgCursor {
    type Item = String;

    fn next(&mut self) -> Option<Self::Item> {
        let val = self.args.get(self.idx).cloned();
        if val.is_some() {
            self.idx += 1;
        }
        val
    }
}
