//! Minimal bounded JSON parser/serializer (no_std + alloc, zero deps).
//! Bounds: input size enforced by caller, nesting depth 32, string length
//! 32 KiB, container items 1024. Duplicate keys: first wins on lookup.
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

pub const MAX_DEPTH: usize = 32;
pub const MAX_STRING: usize = 32 * 1024;
pub const MAX_ITEMS: usize = 1024;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Value>),
    Obj(Vec<(String, Value)>),
}

impl Value {
    pub fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Value::Obj(pairs) => pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(b) => Some(*b),
            _ => None,
        }
    }
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Value::Num(n) => Some(*n as i64),
            _ => None,
        }
    }
}

struct P<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> P<'a> {
    fn ws(&mut self) {
        while self.pos < self.b.len() && matches!(self.b[self.pos], b' ' | b'\t' | b'\n' | b'\r') {
            self.pos += 1;
        }
    }
    fn peek(&self) -> Option<u8> {
        self.b.get(self.pos).copied()
    }
    fn expect(&mut self, pat: &str) -> Result<(), String> {
        if self.b.get(self.pos..self.pos + pat.len()) == Some(pat.as_bytes()) {
            self.pos += pat.len();
            Ok(())
        } else {
            Err(format!("expected {} at {}", pat, self.pos))
        }
    }
    fn value(&mut self, depth: usize) -> Result<Value, String> {
        if depth > MAX_DEPTH {
            return Err(String::from("nesting too deep"));
        }
        self.ws();
        match self.peek() {
            Some(b'{') => {
                self.pos += 1;
                let mut pairs = Vec::new();
                self.ws();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(Value::Obj(pairs));
                }
                loop {
                    self.ws();
                    let key = match self.value(depth + 1)? {
                        Value::Str(s) => s,
                        _ => return Err(String::from("object key must be string")),
                    };
                    self.ws();
                    self.expect(":")?;
                    let val = self.value(depth + 1)?;
                    pairs.push((key, val));
                    if pairs.len() > MAX_ITEMS {
                        return Err(String::from("too many items"));
                    }
                    self.ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            return Ok(Value::Obj(pairs));
                        }
                        _ => return Err(format!("expected , or }} at {}", self.pos)),
                    }
                }
            }
            Some(b'[') => {
                self.pos += 1;
                let mut items = Vec::new();
                self.ws();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(Value::Arr(items));
                }
                loop {
                    items.push(self.value(depth + 1)?);
                    if items.len() > MAX_ITEMS {
                        return Err(String::from("too many items"));
                    }
                    self.ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            return Ok(Value::Arr(items));
                        }
                        _ => return Err(format!("expected , or ] at {}", self.pos)),
                    }
                }
            }
            Some(b'"') => Ok(Value::Str(self.string()?)),
            Some(b't') => {
                self.expect("true")?;
                Ok(Value::Bool(true))
            }
            Some(b'f') => {
                self.expect("false")?;
                Ok(Value::Bool(false))
            }
            Some(b'n') => {
                self.expect("null")?;
                Ok(Value::Null)
            }
            Some(c) if c == b'-' || c.is_ascii_digit() => self.number(),
            _ => Err(format!("unexpected byte at {}", self.pos)),
        }
    }
    fn string(&mut self) -> Result<String, String> {
        self.expect("\"")?;
        let mut out = String::new();
        loop {
            let c = self.peek().ok_or_else(|| String::from("unterminated string"))?;
            match c {
                b'"' => {
                    self.pos += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.pos += 1;
                    let e = self.peek().ok_or_else(|| String::from("bad escape"))?;
                    self.pos += 1;
                    match e {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let cp = self.hex4()?;
                            if (0xD800..0xDC00).contains(&cp) {
                                // High surrogate: try to pair.
                                if self.b.get(self.pos..self.pos + 2) == Some(b"\\u") {
                                    self.pos += 2;
                                    let lo = self.hex4()?;
                                    if (0xDC00..0xE000).contains(&lo) {
                                        let c = 0x10000
                                            + (((cp - 0xD800) as u32) << 10)
                                            + (lo - 0xDC00) as u32;
                                        out.push(char::from_u32(c).unwrap_or('\u{fffd}'));
                                    } else {
                                        out.push('\u{fffd}');
                                    }
                                } else {
                                    out.push('\u{fffd}');
                                }
                            } else {
                                out.push(
                                    char::from_u32(cp as u32).unwrap_or('\u{fffd}'),
                                );
                            }
                        }
                        _ => return Err(String::from("bad escape")),
                    }
                }
                _ => {
                    // Copy one UTF-8 char from the source slice.
                    let rest = core::str::from_utf8(&self.b[self.pos..])
                        .map_err(|_| String::from("invalid utf-8"))?;
                    let ch = rest.chars().next().ok_or_else(|| String::from("eof"))?;
                    if (ch as u32) < 0x20 {
                        return Err(String::from("control char in string"));
                    }
                    out.push(ch);
                    self.pos += ch.len_utf8();
                }
            }
            if out.len() > MAX_STRING {
                return Err(String::from("string too long"));
            }
        }
    }
    fn hex4(&mut self) -> Result<u16, String> {
        let s = self
            .b
            .get(self.pos..self.pos + 4)
            .ok_or_else(|| String::from("bad \\u escape"))?;
        let s = core::str::from_utf8(s).map_err(|_| String::from("bad \\u escape"))?;
        let v = u16::from_str_radix(s, 16).map_err(|_| String::from("bad \\u escape"))?;
        self.pos += 4;
        Ok(v)
    }
    fn number(&mut self) -> Result<Value, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while matches!(self.peek(), Some(c) if c.is_ascii_digit() || matches!(c, b'.' | b'e' | b'E' | b'+' | b'-'))
        {
            self.pos += 1;
        }
        let s = core::str::from_utf8(&self.b[start..self.pos])
            .map_err(|_| String::from("bad number"))?;
        // Reject things f64 parser would accept but JSON forbids.
        if s.is_empty() || s == "-" || s.contains("..") {
            return Err(String::from("bad number"));
        }
        s.parse::<f64>()
            .map(Value::Num)
            .map_err(|_| String::from("bad number"))
    }
}

pub fn parse(raw: &str) -> Result<Value, String> {
    let mut p = P {
        b: raw.as_bytes(),
        pos: 0,
    };
    let v = p.value(0)?;
    p.ws();
    if p.pos != p.b.len() {
        return Err(format!("trailing data at {}", p.pos));
    }
    Ok(v)
}

pub fn quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

pub fn stringify(v: &Value) -> String {
    match v {
        Value::Null => String::from("null"),
        Value::Bool(b) => String::from(if *b { "true" } else { "false" }),
        Value::Num(n) => {
            if *n > -9.0e15 && *n < 9.0e15 && *n == (*n as i64) as f64 {
                format!("{}", *n as i64)
            } else {
                format!("{}", n)
            }
        }
        Value::Str(s) => quote(s),
        Value::Arr(items) => {
            let inner: Vec<String> = items.iter().map(stringify).collect();
            format!("[{}]", inner.join(","))
        }
        Value::Obj(pairs) => {
            let inner: Vec<String> = pairs
                .iter()
                .map(|(k, v)| format!("{}:{}", quote(k), stringify(v)))
                .collect();
            format!("{{{}}}", inner.join(","))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_bounds() {
        let raw = r#"{"id":3,"method":"click_ref","params":{"ref":"e7","nested":[1,2.5,true,null,"a\nbé😀"]}}"#;
        let v = parse(raw).expect("parse");
        assert_eq!(v.get("id").and_then(|x| x.as_i64()), Some(3));
        let again = parse(&stringify(&v)).expect("reparse");
        assert_eq!(v, again);
        assert!(parse(&"[".repeat(100)).is_err());
        assert!(parse(r#"{"a":1} trailing"#).is_err());
        assert!(parse(r#"{"a":}"#).is_err());
        assert!(parse("\"unterminated").is_err());
        assert_eq!(
            parse(r#""\ud83d\ude00""#).unwrap(),
            Value::Str(String::from("😀"))
        );
    }
}
