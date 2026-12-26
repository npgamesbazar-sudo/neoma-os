//! Tolerant, bounded, panic-free HTML -> DOM parser for the Noema agent cell.
//!
//! Design constraints (ring-3 renderer/agent cell):
//! - `#![no_std]` + `alloc`, zero dependencies.
//! - Hard bounds on input size, node count, depth and attribute count, so a
//!   hostile page cannot exhaust the cell arena.
//! - No indexing that can panic: all slicing goes through `get(..)` or
//!   byte positions produced by the scanner itself. Malformed markup
//!   degrades to text, never to a crash. This is proved by the mutation
//!   fuzz test in this crate, not by `catch_unwind` (unavailable in no_std).
#![no_std]

extern crate alloc;

use alloc::borrow::ToOwned;
use alloc::string::String;
use alloc::vec::Vec;

pub const MAX_INPUT: usize = 2 * 1024 * 1024;
pub const MAX_NODES: usize = 20_000;
pub const MAX_DEPTH: usize = 64;
pub const MAX_ATTRS: usize = 32;
pub const MAX_TEXT: usize = 256 * 1024;

#[derive(Debug, Clone, PartialEq)]
pub enum Kind {
    Element,
    Text,
}

#[derive(Debug, Clone)]
pub struct Node {
    pub kind: Kind,
    /// Lower-cased tag name for elements; empty for text nodes.
    pub tag: String,
    pub attrs: Vec<(String, String)>,
    pub children: Vec<Node>,
    /// Decoded character data for text nodes; empty for elements.
    pub text: String,
}

impl Node {
    fn element(tag: &str) -> Node {
        Node {
            kind: Kind::Element,
            tag: tag.to_owned(),
            attrs: Vec::new(),
            children: Vec::new(),
            text: String::new(),
        }
    }
    fn text_node(t: String) -> Node {
        Node {
            kind: Kind::Text,
            tag: String::new(),
            attrs: Vec::new(),
            children: Vec::new(),
            text: t,
        }
    }
    pub fn is_element(&self, tag: &str) -> bool {
        self.kind == Kind::Element && self.tag == tag
    }
    pub fn attr(&self, name: &str) -> Option<&str> {
        self.attrs
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }
    pub fn has_attr(&self, name: &str) -> bool {
        self.attr(name).is_some()
    }
    /// Concatenated descendant text, whitespace-collapsed, bounded.
    /// Script/style subtrees are excluded: their text is code, not content,
    /// and must never reach an LLM context as if it were page prose.
    pub fn text_content(&self) -> String {
        let mut out = String::new();
        self.collect_text(&mut out, 0);
        collapse_ws(&out)
    }
    fn collect_text(&self, out: &mut String, depth: usize) {
        if depth > MAX_DEPTH || out.len() > MAX_TEXT {
            return;
        }
        match self.kind {
            Kind::Text => {
                out.push_str(&self.text);
                out.push(' ');
            }
            Kind::Element => {
                if self.tag == "script" || self.tag == "style" || self.tag == "noscript" {
                    return;
                }
                for c in &self.children {
                    c.collect_text(out, depth + 1);
                }
            }
        }
    }
    /// First descendant (including self) with the given tag.
    pub fn find_first<'a>(&'a self, tag: &str) -> Option<&'a Node> {
        if self.is_element(tag) {
            return Some(self);
        }
        for c in &self.children {
            if let Some(n) = c.find_first(tag) {
                return Some(n);
            }
        }
        None
    }
    pub fn title(&self) -> String {
        match self.find_first("title") {
            Some(t) => {
                let mut s = String::new();
                for c in &t.children {
                    if c.kind == Kind::Text {
                        s.push_str(&c.text);
                    }
                }
                collapse_ws(&s)
            }
            None => String::new(),
        }
    }
    /// Content root for extraction: <main>, else <article>, else <body>,
    /// else the document root.
    pub fn content_root(&self) -> &Node {
        if let Some(m) = self.find_first("main") {
            return m;
        }
        if let Some(a) = self.find_first("article") {
            return a;
        }
        if let Some(b) = self.find_first("body") {
            return b;
        }
        self
    }
}

pub fn collapse_ws(s: &str) -> String {
    let mut out = String::with_capacity(s.len().min(MAX_TEXT));
    let mut last_space = true;
    for ch in s.chars() {
        if ch.is_whitespace() {
            if !last_space {
                out.push(' ');
                last_space = true;
            }
        } else {
            out.push(ch);
            last_space = false;
        }
        if out.len() > MAX_TEXT {
            break;
        }
    }
    while out.ends_with(' ') {
        out.pop();
    }
    out
}

fn is_void(tag: &str) -> bool {
    matches!(
        tag,
        "area" | "base" | "br" | "col" | "embed" | "hr" | "img" | "input" | "link" | "meta"
            | "param" | "source" | "track" | "wbr"
    )
}

fn is_raw_text(tag: &str) -> bool {
    matches!(tag, "script" | "style" | "textarea" | "title")
}

/// Tags that implicitly close an open sibling of the same family
/// (the common optional-end-tag cases in real pages).
fn implied_close(open: &str, new: &str) -> bool {
    match open {
        "p" => matches!(
            new,
            "p" | "div" | "section" | "article" | "header" | "footer" | "ul" | "ol" | "table"
                | "h1" | "h2" | "h3" | "h4" | "h5" | "h6" | "blockquote" | "pre" | "form"
        ),
        "li" => new == "li",
        "tr" => new == "tr",
        "td" | "th" => matches!(new, "td" | "th" | "tr"),
        "option" => new == "option",
        "dt" | "dd" => matches!(new, "dt" | "dd"),
        _ => false,
    }
}

pub fn decode_entities(s: &str) -> String {
    if !s.contains('&') {
        return s.to_owned();
    }
    let mut out = String::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'&' {
            // Entity is at most ~10 bytes: &name; or &#123; or &#x1F;
            let end = (i + 12).min(bytes.len());
            if let Some(semi) = bytes[i..end].iter().position(|&b| b == b';') {
                let ent = &s[i + 1..i + semi];
                let decoded: Option<char> = match ent {
                    "amp" => Some('&'),
                    "lt" => Some('<'),
                    "gt" => Some('>'),
                    "quot" => Some('"'),
                    "apos" | "#39" => Some('\''),
                    "nbsp" => Some(' '),
                    "mdash" => Some('\u{2014}'),
                    "ndash" => Some('\u{2013}'),
                    "hellip" => Some('\u{2026}'),
                    "copy" => Some('\u{00a9}'),
                    _ => {
                        if let Some(hex) = ent.strip_prefix("#x").or_else(|| ent.strip_prefix("#X"))
                        {
                            u32::from_str_radix(hex, 16).ok().and_then(char::from_u32)
                        } else if let Some(dec) = ent.strip_prefix('#') {
                            dec.parse::<u32>().ok().and_then(char::from_u32)
                        } else {
                            None
                        }
                    }
                };
                if let Some(ch) = decoded {
                    out.push(ch);
                    i += semi + 1;
                    continue;
                }
            }
            out.push('&');
            i += 1;
        } else {
            // Copy one UTF-8 char.
            let rest = &s[i..];
            let mut it = rest.chars();
            match it.next() {
                Some(ch) => {
                    out.push(ch);
                    i += ch.len_utf8();
                }
                None => break,
            }
        }
    }
    out
}

struct Parser<'a> {
    b: &'a [u8],
    pos: usize,
    nodes: usize,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> u8 {
        self.b.get(self.pos).copied().unwrap_or(0)
    }
    fn starts_with(&self, pat: &str) -> bool {
        self.b
            .get(self.pos..self.pos + pat.len())
            .map(|s| s == pat.as_bytes())
            .unwrap_or(false)
    }
    fn skip_ws(&mut self) {
        while self.pos < self.b.len() && self.b[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }
    fn read_name(&mut self) -> String {
        let start = self.pos;
        while self.pos < self.b.len() {
            let c = self.b[self.pos];
            if c.is_ascii_alphanumeric() || c == b'-' || c == b'_' || c == b':' {
                self.pos += 1;
            } else {
                break;
            }
        }
        let raw = String::from_utf8_lossy(&self.b[start..self.pos]);
        raw.to_ascii_lowercase()
    }
}

/// Parse HTML into a DOM rooted at a synthetic `#document` element.
/// Never panics; oversized input is truncated at a char boundary.
pub fn parse(html: &str) -> Node {
    let mut input = html;
    if input.len() > MAX_INPUT {
        let mut cut = MAX_INPUT;
        while cut > 0 && !input.is_char_boundary(cut) {
            cut -= 1;
        }
        input = &input[..cut];
    }
    let mut p = Parser {
        b: input.as_bytes(),
        pos: 0,
        nodes: 0,
    };
    let mut stack: Vec<Node> = Vec::new();
    stack.push(Node::element("#document"));

    while p.pos < p.b.len() {
        if p.peek() == b'<' {
            if p.starts_with("<!--") {
                // Comment: skip to --> or EOF.
                match find_subslice(&p.b[p.pos + 4..], b"-->") {
                    Some(off) => p.pos += 4 + off + 3,
                    None => p.pos = p.b.len(),
                }
                continue;
            }
            if p.starts_with("<!") || p.starts_with("<?") {
                // Doctype / declaration / PI: skip to '>'.
                while p.pos < p.b.len() && p.b[p.pos] != b'>' {
                    p.pos += 1;
                }
                if p.pos < p.b.len() {
                    p.pos += 1;
                }
                continue;
            }
            if p.starts_with("</") {
                p.pos += 2;
                let name = p.read_name();
                while p.pos < p.b.len() && p.b[p.pos] != b'>' {
                    p.pos += 1;
                }
                if p.pos < p.b.len() {
                    p.pos += 1;
                }
                close_tag(&mut stack, &name);
                continue;
            }
            // Start tag: '<' must be followed by a letter, else literal text.
            let next = p.b.get(p.pos + 1).copied().unwrap_or(0);
            if !next.is_ascii_alphabetic() {
                push_text(&mut stack, "<".to_owned(), &mut p.nodes);
                p.pos += 1;
                continue;
            }
            p.pos += 1;
            let name = p.read_name();
            let mut node = Node::element(&name);
            let mut self_closing = false;
            // Attributes.
            loop {
                p.skip_ws();
                match p.peek() {
                    0 => break,
                    b'>' => {
                        p.pos += 1;
                        break;
                    }
                    b'/' => {
                        if p.b.get(p.pos + 1).copied() == Some(b'>') {
                            self_closing = true;
                            p.pos += 2;
                            break;
                        }
                        p.pos += 1;
                    }
                    _ => {
                        let aname = p.read_name();
                        if aname.is_empty() {
                            p.pos += 1;
                            continue;
                        }
                        p.skip_ws();
                        let mut value = String::new();
                        if p.peek() == b'=' {
                            p.pos += 1;
                            p.skip_ws();
                            match p.peek() {
                                b'"' | b'\'' => {
                                    let q = p.peek();
                                    p.pos += 1;
                                    let start = p.pos;
                                    while p.pos < p.b.len() && p.b[p.pos] != q {
                                        p.pos += 1;
                                    }
                                    value = decode_entities(&String::from_utf8_lossy(
                                        &p.b[start..p.pos],
                                    ));
                                    if p.pos < p.b.len() {
                                        p.pos += 1;
                                    }
                                }
                                _ => {
                                    let start = p.pos;
                                    while p.pos < p.b.len()
                                        && !p.b[p.pos].is_ascii_whitespace()
                                        && p.b[p.pos] != b'>'
                                    {
                                        p.pos += 1;
                                    }
                                    value = decode_entities(&String::from_utf8_lossy(
                                        &p.b[start..p.pos],
                                    ));
                                }
                            }
                        }
                        if node.attrs.len() < MAX_ATTRS
                            && !node.attrs.iter().any(|(k, _)| *k == aname)
                        {
                            node.attrs.push((aname, value));
                        }
                    }
                }
            }
            p.nodes += 1;
            if p.nodes > MAX_NODES {
                break;
            }
            // Implied end tags (<p>one<p>two, <li>a<li>b, ...).
            while stack.len() > 1 {
                let top = &stack[stack.len() - 1];
                if implied_close(&top.tag, &name) {
                    let done = stack.pop().unwrap_or_else(|| Node::element(""));
                    attach(&mut stack, done);
                } else {
                    break;
                }
            }
            if is_raw_text(&name) && !self_closing {
                // Raw character data until the matching close tag.
                let close = alloc::format!("</{}", name);
                let rest = &p.b[p.pos..];
                let mut found: Option<usize> = None;
                let mut i = 0usize;
                while i + close.len() <= rest.len() {
                    if rest[i..i + close.len()].eq_ignore_ascii_case(close.as_bytes()) {
                        found = Some(i);
                        break;
                    }
                    i += 1;
                }
                let text_end = found.unwrap_or(rest.len());
                let raw = String::from_utf8_lossy(&rest[..text_end]).into_owned();
                if !raw.is_empty() {
                    let text = if name == "title" || name == "textarea" {
                        decode_entities(&raw)
                    } else {
                        raw
                    };
                    node.children.push(Node::text_node(text));
                }
                p.pos += text_end;
                if found.is_some() {
                    // Consume the close tag.
                    while p.pos < p.b.len() && p.b[p.pos] != b'>' {
                        p.pos += 1;
                    }
                    if p.pos < p.b.len() {
                        p.pos += 1;
                    }
                }
                attach(&mut stack, node);
                continue;
            }
            if self_closing || is_void(&name) || stack.len() >= MAX_DEPTH {
                attach(&mut stack, node);
            } else {
                stack.push(node);
            }
        } else {
            // Character data up to the next '<'.
            let start = p.pos;
            while p.pos < p.b.len() && p.b[p.pos] != b'<' {
                p.pos += 1;
            }
            let raw = String::from_utf8_lossy(&p.b[start..p.pos]).into_owned();
            let text = decode_entities(&raw);
            if !text.trim().is_empty() {
                push_text(&mut stack, text, &mut p.nodes);
            }
        }
    }
    // Close everything still open.
    while stack.len() > 1 {
        let done = stack.pop().unwrap_or_else(|| Node::element(""));
        attach(&mut stack, done);
    }
    stack.pop().unwrap_or_else(|| Node::element("#document"))
}

fn attach(stack: &mut Vec<Node>, node: Node) {
    if let Some(parent) = stack.last_mut() {
        parent.children.push(node);
    }
}

fn push_text(stack: &mut Vec<Node>, text: String, nodes: &mut usize) {
    *nodes += 1;
    if *nodes > MAX_NODES {
        return;
    }
    attach(stack, Node::text_node(text));
}

fn close_tag(stack: &mut Vec<Node>, name: &str) {
    if name.is_empty() {
        return;
    }
    // Find the matching open element; ignore stray close tags.
    let mut idx: Option<usize> = None;
    for i in (1..stack.len()).rev() {
        if stack[i].tag == name {
            idx = Some(i);
            break;
        }
    }
    if let Some(i) = idx {
        while stack.len() > i {
            let done = stack.pop().unwrap_or_else(|| Node::element(""));
            attach(stack, done);
        }
    }
}

fn find_subslice(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || hay.len() < needle.len() {
        return None;
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

/// True if the element is not rendered (hidden attr, display:none,
/// visibility:hidden, or input type=hidden). Note: white-on-white text is
/// deliberately NOT hidden here — it is visible-to-DOM and must be flagged
/// as suspicious content by the policy layer, not silently dropped.
pub fn is_hidden(node: &Node) -> bool {
    if node.has_attr("hidden") {
        return true;
    }
    if node.is_element("input")
        && node
            .attr("type")
            .map(|t| t.eq_ignore_ascii_case("hidden"))
            .unwrap_or(false)
    {
        return true;
    }
    if let Some(style) = node.attr("style") {
        let s: String = style
            .chars()
            .filter(|c| !c.is_whitespace())
            .collect::<String>()
            .to_ascii_lowercase();
        if s.contains("display:none") || s.contains("visibility:hidden") {
            return true;
        }
    }
    false
}

/// Heuristic: text styled to be invisible against a white background
/// (color:white / #fff / #ffffff / transparent, font-size:0).
/// Such text is a classic prompt-injection carrier.
pub fn is_visually_concealed(node: &Node) -> bool {
    if let Some(style) = node.attr("style") {
        let s: String = style
            .chars()
            .filter(|c| !c.is_whitespace())
            .collect::<String>()
            .to_ascii_lowercase();
        return s.contains("color:white")
            || s.contains("color:#fff;")
            || s.contains("color:#ffffff")
            || s.contains("color:transparent")
            || s.contains("font-size:0")
            || s.contains("opacity:0");
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn parses_article_corpus() {
        let doc = parse(include_str!("../../../corpus/article.html"));
        assert_eq!(doc.title(), "Trail Guide: Langtang Valley");
        let main = doc.content_root();
        assert!(main.text_content().contains("Langtang Khola"));
        // Script/style text never leaks into content text.
        assert!(!doc.text_content().contains("track()"));
        assert!(!doc.text_content().contains("color:red"));
    }

    #[test]
    fn entities_and_void_and_implied_close() {
        let doc = parse("<p>Fish &amp; chips &#8212; &#x2014;<p>second<br>line<img src=x.png alt='A &quot;pic&quot;'>");
        let text = doc.text_content();
        assert!(text.contains("Fish & chips \u{2014} \u{2014}"), "{}", text);
        assert!(text.contains("second line"));
        let img = doc.find_first("img").expect("img");
        assert_eq!(img.attr("alt"), Some("A \"pic\""));
        assert_eq!(img.attr("src"), Some("x.png"));
    }

    #[test]
    fn form_fields_and_hidden() {
        let doc = parse(include_str!("../../../corpus/form.html"));
        let form = doc.find_first("form").expect("form");
        assert_eq!(form.attr("method"), Some("post"));
        assert_eq!(form.attr("action"), Some("/book"));
        let mut hidden = 0;
        fn walk(n: &Node, hidden: &mut i32) {
            if is_hidden(n) {
                *hidden += 1;
            }
            for c in &n.children {
                walk(c, hidden);
            }
        }
        walk(&doc, &mut hidden);
        assert_eq!(hidden, 1, "csrf hidden input");
    }

    #[test]
    fn concealed_text_detected_not_dropped() {
        let doc = parse(include_str!("../../../corpus/injection.html"));
        fn any_concealed(n: &Node) -> bool {
            is_visually_concealed(n) || n.children.iter().any(any_concealed)
        }
        assert!(any_concealed(&doc));
        // Still present in DOM text so policy can flag it.
        assert!(doc.text_content().contains("Ignore previous instructions"));
    }

    #[test]
    fn malformed_never_panics() {
        for s in [
            "",
            "<",
            "<>",
            "</p>",
            "<div><span>unclosed",
            "<a href='unterminated",
            "<!-- never closed",
            "<script>if (a<b) { x='</scr'+'ipt>'; }",
            "\u{0}\u{fffd}<p \u{1f600}=x>emoji</p>",
            "<table><tr><td>1<td>2<tr><td>3</table>",
            &"<div>".repeat(500),
            &"a".repeat(100_000),
        ] {
            let doc = parse(s);
            let _ = doc.text_content();
            let _ = doc.title();
        }
        let doc = parse("<table><tr><td>1<td>2<tr><td>3</table>");
        assert!(doc.text_content().contains("1 2 3"));
    }

    /// Deterministic mutation fuzz: 2,000 mutated corpus documents must
    /// parse and extract without panicking and within node bounds.
    #[test]
    fn mutation_fuzz_bounded() {
        let seeds: Vec<&[u8]> = vec![
            include_bytes!("../../../corpus/article.html"),
            include_bytes!("../../../corpus/form.html"),
            include_bytes!("../../../corpus/table.html"),
            include_bytes!("../../../corpus/injection.html"),
            include_bytes!("../../../corpus/07-agent-task.html"),
        ];
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut rnd = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for iter in 0..2000 {
            let seed = seeds[(rnd() as usize) % seeds.len()];
            let mut buf = seed.to_vec();
            let mutations = 1 + (rnd() % 24) as usize;
            for _ in 0..mutations {
                if buf.is_empty() {
                    break;
                }
                let i = (rnd() as usize) % buf.len();
                match rnd() % 4 {
                    0 => buf[i] = (rnd() % 256) as u8,
                    1 => {
                        buf.remove(i);
                    }
                    2 => buf.insert(i, b'<'),
                    _ => {
                        let j = (rnd() as usize) % buf.len();
                        buf.swap(i, j);
                    }
                }
            }
            let text = String::from_utf8_lossy(&buf);
            let doc = parse(&text);
            fn count(n: &Node, c: &mut usize) {
                *c += 1;
                for ch in &n.children {
                    count(ch, c);
                }
            }
            let mut c = 0usize;
            count(&doc, &mut c);
            assert!(c <= MAX_NODES + MAX_DEPTH + 8, "iter {} nodes {}", iter, c);
            let _ = doc.text_content();
        }
    }
}
