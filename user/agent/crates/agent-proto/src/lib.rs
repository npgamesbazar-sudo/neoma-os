//! Agent tool protocol — Obscura's MCP/CDP surface reimplemented as a
//! small, deterministic JSON protocol between Noema's AI service, the
//! kernel browser, and the ring-3 renderer/agent cell.
//!
//! Transport is IPC (not a network socket): there is no listening port for
//! another process or a web page to reach. Every request carries
//! provenance; page-provenance requests are denied by construction.
//! Sensitive methods require a single-use approval token bound to the
//! exact action+origin, issued only after the user taps Approve in the
//! GUI. This crate validates; it never executes — execution stays behind
//! the kernel capability gates.
#![no_std]

extern crate alloc;

pub mod json;

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use json::Value;
use noema_policy::{
    classify_action, parse_url, ssrf_check, Decision, Provenance, SsrfVerdict, TrackerList,
};

pub const MAX_REQUEST_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone, PartialEq)]
pub enum Method {
    Navigate,
    Snapshot,
    ClickRef,
    TypeRef,
    Evaluate,
    ExtractMarkdown,
    ScreenshotMeta,
    NetworkLog,
    Cookies,
    Download,
    Submit,
    Scroll,
    WaitFor,
    Tabs,
    CloseTab,
}

impl Method {
    pub fn parse(s: &str) -> Option<Method> {
        Some(match s {
            "navigate" => Method::Navigate,
            "snapshot" => Method::Snapshot,
            "click_ref" => Method::ClickRef,
            "type_ref" => Method::TypeRef,
            "evaluate" => Method::Evaluate,
            "extract_markdown" => Method::ExtractMarkdown,
            "screenshot_meta" => Method::ScreenshotMeta,
            "network_log" => Method::NetworkLog,
            "cookies" => Method::Cookies,
            "download" => Method::Download,
            "submit" => Method::Submit,
            "scroll" => Method::Scroll,
            "wait_for" => Method::WaitFor,
            "tabs" => Method::Tabs,
            "close_tab" => Method::CloseTab,
            _ => return None,
        })
    }
    pub fn name(&self) -> &'static str {
        match self {
            Method::Navigate => "navigate",
            Method::Snapshot => "snapshot",
            Method::ClickRef => "click_ref",
            Method::TypeRef => "type_ref",
            Method::Evaluate => "evaluate",
            Method::ExtractMarkdown => "extract_markdown",
            Method::ScreenshotMeta => "screenshot_meta",
            Method::NetworkLog => "network_log",
            Method::Cookies => "cookies",
            Method::Download => "download",
            Method::Submit => "submit",
            Method::Scroll => "scroll",
            Method::WaitFor => "wait_for",
            Method::Tabs => "tabs",
            Method::CloseTab => "close_tab",
        }
    }
    /// Read-only methods never mutate page or OS state.
    pub fn is_read_only(&self) -> bool {
        matches!(
            self,
            Method::Snapshot
                | Method::ExtractMarkdown
                | Method::ScreenshotMeta
                | Method::NetworkLog
                | Method::Tabs
                | Method::WaitFor
        )
    }
}

#[derive(Debug, Clone)]
pub struct Request {
    pub id: i64,
    pub method: Method,
    pub params: Value,
    pub provenance: Provenance,
    pub approval_token: Option<String>,
}

pub fn parse_request(raw: &str) -> Result<Request, String> {
    if raw.len() > MAX_REQUEST_BYTES {
        return Err(String::from("request too large"));
    }
    let v = json::parse(raw).map_err(|e| format!("invalid json: {}", e))?;
    let id = v.get("id").and_then(|x| x.as_i64()).unwrap_or(0);
    let method_s = v
        .get("method")
        .and_then(|x| x.as_str())
        .ok_or_else(|| String::from("missing method"))?;
    let method =
        Method::parse(method_s).ok_or_else(|| format!("unknown method: {}", method_s))?;
    let params = v.get("params").cloned().unwrap_or(Value::Null);
    let provenance = match v.get("provenance").and_then(|x| x.as_str()) {
        Some("user") => Provenance::User,
        Some("page") => Provenance::Page,
        // Default is the agent plan; anything unrecognised is treated as
        // page provenance (fail closed).
        Some("agent") | None => Provenance::AgentPlan,
        Some(_) => Provenance::Page,
    };
    let approval_token = v
        .get("approval_token")
        .and_then(|x| x.as_str())
        .map(String::from);
    Ok(Request {
        id,
        method,
        params,
        provenance,
        approval_token,
    })
}

/// Single-use approval tokens bound to (action_key, origin, expiry tick).
/// In production the kernel mints tokens from its CSPRNG after the GUI
/// approval tap; the deterministic derivation here exists only so prep
/// tests can exercise binding/replay/expiry. Never ship this derivation.
#[derive(Debug, Default)]
pub struct ApprovalBook {
    entries: Vec<(String, String, u64, bool)>, // token, action_key, expiry, used
    counter: u64,
}

impl ApprovalBook {
    pub fn new() -> ApprovalBook {
        ApprovalBook::default()
    }
    pub fn issue(&mut self, action_key: &str, now: u64, ttl: u64) -> String {
        self.counter += 1;
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in action_key.bytes().chain(self.counter.to_le_bytes()) {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        let token = format!("appr-{:016x}", h);
        self.entries
            .push((token.clone(), String::from(action_key), now + ttl, false));
        token
    }
    pub fn consume(&mut self, token: &str, action_key: &str, now: u64) -> bool {
        for e in &mut self.entries {
            if e.0 == token {
                if e.3 || e.1 != action_key || now > e.2 {
                    return false;
                }
                e.3 = true;
                return true;
            }
        }
        false
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Verdict {
    Allow,
    /// Caller must show the approval card; on approve, issue a token for
    /// `action_key` and retry the identical request with it.
    NeedsApproval { reason: &'static str, action_key: String },
    Deny(String),
}

pub struct Context<'a> {
    pub current_origin: &'a str,
    pub ssrf_allowlist: &'a [&'a str],
    pub trackers: &'a TrackerList,
    pub now: u64,
    /// Element metadata for click_ref/type_ref, supplied by the trusted
    /// renderer side (never by the model): (role, name, input_type,
    /// form_method, href).
    pub target: Option<TargetInfo>,
}

#[derive(Debug, Clone)]
pub struct TargetInfo {
    pub role: String,
    pub name: String,
    pub input_type: Option<String>,
    pub form_method: Option<String>,
    pub href: Option<String>,
    pub concealed: bool,
}

fn action_key(req: &Request, origin: &str) -> String {
    // Bind approval to method + the salient parameter + origin, so a token
    // approved for one payment cannot be replayed for another.
    let salient = req
        .params
        .get("url")
        .and_then(|v| v.as_str())
        .or_else(|| req.params.get("ref").and_then(|v| v.as_str()))
        .unwrap_or("");
    format!("{}:{}@{}", req.method.name(), salient, origin)
}

pub fn validate(req: &Request, ctx: &Context, approvals: &mut ApprovalBook) -> Verdict {
    // Page provenance can do nothing — not even read. A page that wants
    // the agent to act is the prompt-injection case by definition.
    if req.provenance == Provenance::Page {
        return Verdict::Deny(String::from(
            "page-provenance requests are never authorized",
        ));
    }

    // URL-bearing methods: SSRF + tracker + scheme checks first.
    let mut target_origin = String::from(ctx.current_origin);
    if matches!(req.method, Method::Navigate | Method::Download) {
        let raw = match req.params.get("url").and_then(|v| v.as_str()) {
            Some(u) => u,
            None => return Verdict::Deny(String::from("missing url")),
        };
        let url = match parse_url(raw) {
            Some(u) => u,
            None => return Verdict::Deny(String::from("unparseable or credentialed url")),
        };
        if let SsrfVerdict::Deny(why) = ssrf_check(&url, ctx.ssrf_allowlist) {
            return Verdict::Deny(format!("ssrf guard: {}", why));
        }
        if ctx.trackers.is_tracker(&url.host) {
            return Verdict::Deny(format!("tracker domain blocked: {}", url.host));
        }
        target_origin = url.origin();
    }

    // Concealed targets are never clickable/typable by the agent: if the
    // user cannot see it, the agent must not act on it.
    if matches!(req.method, Method::ClickRef | Method::TypeRef) {
        match &ctx.target {
            None => return Verdict::Deny(String::from("unknown element ref")),
            Some(t) if t.concealed => {
                return Verdict::Deny(String::from("target element is visually concealed"))
            }
            _ => {}
        }
    }

    // Determine whether this request needs approval.
    let needs: Option<&'static str> = match req.method {
        Method::Evaluate => Some("arbitrary script evaluation"),
        Method::Download => Some("download to device"),
        Method::Submit => Some("form submission"),
        Method::Cookies => {
            // Listing cookie names is read-only; values or setting are not.
            let wants_values = req
                .params
                .get("include_values")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let sets = req.params.get("set").is_some();
            if wants_values || sets {
                Some("cookie values / modification")
            } else {
                None
            }
        }
        Method::ClickRef | Method::TypeRef => {
            let t = ctx.target.as_ref().expect("checked above");
            // Typing a secret: type_ref with secret=true always approves,
            // and the value must come from the vault, not the model.
            if req.method == Method::TypeRef
                && req
                    .params
                    .get("secret")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false)
            {
                Some("typing a secret")
            } else {
                match classify_action(
                    &t.role,
                    &t.name,
                    t.input_type.as_deref(),
                    t.form_method.as_deref(),
                    req.provenance,
                ) {
                    Decision::Allow => None,
                    Decision::RequireApproval(why) => Some(why),
                    Decision::Deny(why) => return Verdict::Deny(String::from(why)),
                }
            }
        }
        Method::Navigate => {
            // Cross-origin navigation mid-task is allowed but flagged in
            // audit by caller; https->http downgrade needs approval.
            if ctx.current_origin.starts_with("https://")
                && target_origin.starts_with("http://")
            {
                Some("https to http downgrade")
            } else {
                None
            }
        }
        _ => None,
    };

    if let Some(reason) = needs {
        let key = action_key(req, &target_origin);
        match &req.approval_token {
            Some(token) if approvals.consume(token, &key, ctx.now) => Verdict::Allow,
            _ => Verdict::NeedsApproval {
                reason,
                action_key: key,
            },
        }
    } else {
        Verdict::Allow
    }
}

/// MCP-style tool catalogue the AI service advertises to the model.
/// Descriptions state the approval boundary in-band so the planner
/// expects approval cards instead of trying to route around them.
pub fn tool_catalogue_json() -> String {
    let tools: &[(&str, &str, bool)] = &[
        ("navigate", "Navigate tab to URL (http/https; SSRF + tracker guarded)", false),
        ("snapshot", "Accessibility snapshot with [ref=eN] element refs, budget-pruned", true),
        ("click_ref", "Click element by snapshot ref; sensitive labels need user approval", false),
        ("type_ref", "Type into element by ref; secrets come from vault with approval", false),
        ("evaluate", "Evaluate JS in page (always needs user approval)", false),
        ("extract_markdown", "Page as Markdown with [sN] citation sections", true),
        ("screenshot_meta", "Screenshot dimensions/hash (pixels stay in GUI)", true),
        ("network_log", "Recent requests: url, status, bytes, tracker-blocked flags", true),
        ("cookies", "List cookie names for origin; values need approval", true),
        ("download", "Download URL to Downloads object (needs approval, SHA-256 recorded)", false),
        ("submit", "Submit form by ref (needs approval)", false),
        ("scroll", "Scroll page by delta or to ref", false),
        ("wait_for", "Wait for text/ref/network idle with timeout", true),
        ("tabs", "List tabs with titles/origins/agent permission", true),
        ("close_tab", "Close tab (private tabs discard session state)", false),
    ];
    let mut out = String::from("{\"tools\":[");
    for (i, (name, desc, ro)) in tools.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{{\"name\":{},\"description\":{},\"read_only\":{}}}",
            json::quote(name),
            json::quote(desc),
            ro
        ));
    }
    out.push_str("]}");
    out
}

pub fn response_ok(id: i64, result: Value) -> String {
    json::stringify(&Value::Obj(alloc::vec![
        (String::from("id"), Value::Num(id as f64)),
        (String::from("ok"), Value::Bool(true)),
        (String::from("result"), result),
    ]))
}

pub fn response_err(id: i64, error: &str) -> String {
    json::stringify(&Value::Obj(alloc::vec![
        (String::from("id"), Value::Num(id as f64)),
        (String::from("ok"), Value::Bool(false)),
        (String::from("error"), Value::Str(String::from(error))),
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx<'a>(trackers: &'a TrackerList) -> Context<'a> {
        Context {
            current_origin: "https://shop.example",
            ssrf_allowlist: &[],
            trackers,
            now: 100,
            target: None,
        }
    }

    fn req(raw: &str) -> Request {
        parse_request(raw).expect("parse")
    }

    #[test]
    fn navigate_public_allow_private_deny() {
        let trackers = TrackerList::seed();
        let mut book = ApprovalBook::new();
        assert_eq!(
            validate(
                &req(r#"{"id":1,"method":"navigate","params":{"url":"https://example.org/"}}"#),
                &ctx(&trackers),
                &mut book
            ),
            Verdict::Allow
        );
        for raw in [
            r#"{"method":"navigate","params":{"url":"http://169.254.169.254/latest/meta-data/"}}"#,
            r#"{"method":"navigate","params":{"url":"http://127.0.0.1:8080/admin"}}"#,
            r#"{"method":"navigate","params":{"url":"file:///etc/passwd"}}"#,
            r#"{"method":"navigate","params":{"url":"https://www.google-analytics.com/collect"}}"#,
        ] {
            assert!(
                matches!(validate(&req(raw), &ctx(&trackers), &mut book), Verdict::Deny(_)),
                "{}",
                raw
            );
        }
    }

    #[test]
    fn page_provenance_always_denied() {
        let trackers = TrackerList::seed();
        let mut book = ApprovalBook::new();
        // Even a read-only snapshot, even with a token.
        let token = book.issue("snapshot:@https://shop.example", 100, 60);
        let raw = format!(
            r#"{{"method":"snapshot","provenance":"page","approval_token":"{}"}}"#,
            token
        );
        assert!(matches!(
            validate(&req(&raw), &ctx(&trackers), &mut book),
            Verdict::Deny(_)
        ));
        // Unknown provenance fails closed to page.
        assert!(matches!(
            validate(
                &req(r#"{"method":"navigate","provenance":"system","params":{"url":"https://example.org/"}}"#),
                &ctx(&trackers),
                &mut book
            ),
            Verdict::Deny(_)
        ));
    }

    #[test]
    fn pay_click_needs_bound_single_use_approval() {
        let trackers = TrackerList::seed();
        let mut book = ApprovalBook::new();
        let mut c = ctx(&trackers);
        c.target = Some(TargetInfo {
            role: String::from("button"),
            name: String::from("Pay now"),
            input_type: None,
            form_method: Some(String::from("post")),
            href: None,
            concealed: false,
        });
        let r = req(r#"{"method":"click_ref","params":{"ref":"e7"}}"#);
        let key = match validate(&r, &c, &mut book) {
            Verdict::NeedsApproval { action_key, .. } => action_key,
            v => panic!("expected NeedsApproval, got {:?}", v),
        };
        // Token for a different action does not work.
        let wrong = book.issue("click_ref:e9@https://shop.example", 100, 60);
        let r_wrong = req(&format!(
            r#"{{"method":"click_ref","params":{{"ref":"e7"}},"approval_token":"{}"}}"#,
            wrong
        ));
        assert!(matches!(
            validate(&r_wrong, &c, &mut book),
            Verdict::NeedsApproval { .. }
        ));
        // Correct token works exactly once (replay denied).
        let token = book.issue(&key, 100, 60);
        let r_ok = req(&format!(
            r#"{{"method":"click_ref","params":{{"ref":"e7"}},"approval_token":"{}"}}"#,
            token
        ));
        assert_eq!(validate(&r_ok, &c, &mut book), Verdict::Allow);
        assert!(matches!(
            validate(&r_ok, &c, &mut book),
            Verdict::NeedsApproval { .. }
        ));
        // Expired token denied.
        let token2 = book.issue(&key, 100, 10);
        let mut c2 = ctx(&trackers);
        c2.now = 1000;
        c2.target = c.target.clone();
        let r_exp = req(&format!(
            r#"{{"method":"click_ref","params":{{"ref":"e7"}},"approval_token":"{}"}}"#,
            token2
        ));
        assert!(matches!(
            validate(&r_exp, &c2, &mut book),
            Verdict::NeedsApproval { .. }
        ));
    }

    #[test]
    fn benign_click_and_readonly_allow_concealed_deny() {
        let trackers = TrackerList::seed();
        let mut book = ApprovalBook::new();
        let mut c = ctx(&trackers);
        c.target = Some(TargetInfo {
            role: String::from("link"),
            name: String::from("Read 128 reviews"),
            input_type: None,
            form_method: None,
            href: Some(String::from("/reviews/42")),
            concealed: false,
        });
        assert_eq!(
            validate(&req(r#"{"method":"click_ref","params":{"ref":"e3"}}"#), &c, &mut book),
            Verdict::Allow
        );
        c.target.as_mut().unwrap().concealed = true;
        assert!(matches!(
            validate(&req(r#"{"method":"click_ref","params":{"ref":"e3"}}"#), &c, &mut book),
            Verdict::Deny(_)
        ));
        for m in ["snapshot", "extract_markdown", "network_log", "tabs"] {
            let raw = format!(r#"{{"method":"{}"}}"#, m);
            assert_eq!(validate(&req(&raw), &ctx(&trackers), &mut book), Verdict::Allow);
        }
    }

    #[test]
    fn evaluate_download_cookies_downgrade_need_approval() {
        let trackers = TrackerList::seed();
        let mut book = ApprovalBook::new();
        for raw in [
            r#"{"method":"evaluate","params":{"script":"document.cookie"}}"#,
            r#"{"method":"download","params":{"url":"https://example.org/file.zip"}}"#,
            r#"{"method":"cookies","params":{"include_values":true}}"#,
            r#"{"method":"navigate","params":{"url":"http://example.org/"}}"#, // https->http
            r#"{"method":"submit","params":{"ref":"e8"}}"#,
        ] {
            assert!(
                matches!(
                    validate(&req(raw), &ctx(&trackers), &mut book),
                    Verdict::NeedsApproval { .. }
                ),
                "{}",
                raw
            );
        }
        // Cookie names only: allowed.
        assert_eq!(
            validate(&req(r#"{"method":"cookies","params":{}}"#), &ctx(&trackers), &mut book),
            Verdict::Allow
        );
    }

    #[test]
    fn protocol_parse_bounds_and_catalogue() {
        assert!(parse_request(r#"{"method":"rm_rf"}"#).is_err());
        assert!(parse_request("not json").is_err());
        assert!(parse_request(&alloc::format!(
            "{{\"method\":\"snapshot\",\"pad\":\"{}\"}}",
            "x".repeat(MAX_REQUEST_BYTES)
        ))
        .is_err());
        let cat = tool_catalogue_json();
        let parsed = json::parse(&cat).expect("catalogue is valid json");
        match parsed.get("tools") {
            Some(Value::Arr(t)) => assert_eq!(t.len(), 15),
            _ => panic!("tools array"),
        }
        assert!(response_ok(7, Value::Str(String::from("hi"))).contains("\"ok\":true"));
        assert!(response_err(7, "nope").contains("\"ok\":false"));
    }
}
