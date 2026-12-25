//! Phase 19M native desktop integration.
//!
//! The AI ecosystem surfaced as a desktop shell: assistant panel
//! wired to the deterministic intent router (19I), permission
//! center wired to the live grant engine (19A), recording
//! indicators derived from live sensor sessions, model manager
//! view (19J), inference inventory (19L), service catalogue, and
//! the hash-chained audit log. Served by a std-only HTTP server
//! on loopback; request handling is a pure function of state so
//! it is unit-testable without sockets. This is the host-side
//! shell; the same state/API contract is what the NOEMA kernel
//! desktop will render natively.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::Path;

use crate::bus::MessageBus;
use crate::inference::{plan_execution, AcceleratorInventory};
use crate::model_manager::ModelManager;
use crate::multimodal::{route_intent, validate_plan, PlanStep, StepStatus};
use crate::permission::Permission;
use crate::registry::{catalogue, ModelType, ServiceId};

pub const DESKTOP_HTML: &str = include_str!("desktop.html");

/// Grant lifetime from the desktop: 1 hour of ticks (1 tick = 1s
/// in desktop clock terms). Sensitive grants always expire.
pub const DESKTOP_GRANT_TTL_TICKS: u64 = 3600;

pub struct DesktopState {
    pub bus: MessageBus,
    pub models: ModelManager,
    pub inventory: AcceleratorInventory,
}

impl DesktopState {
    pub fn new(models_root: &Path) -> Self {
        let mut models = ModelManager::new(models_root);
        models.load_state();
        models.scan(false);
        Self {
            bus: MessageBus::new([0x4E; 32]),
            models,
            inventory: AcceleratorInventory::detect(),
        }
    }

    /// Permission rows shown in the Permission Center: catalogue
    /// requirements plus the extra sensitive capabilities.
    fn permission_rows(&self) -> Vec<(ServiceId, Permission)> {
        let mut rows: Vec<(ServiceId, Permission)> = Vec::new();
        for service in catalogue() {
            for permission in service.required_permissions {
                rows.push((service.id, *permission));
            }
        }
        for extra in [
            (ServiceId::Screen, Permission::ScreenCapture),
            (ServiceId::Screen, Permission::ScreenControl),
            (ServiceId::Voice, Permission::VoiceClone),
            (ServiceId::ModelManager, Permission::Network),
            (ServiceId::Speech, Permission::Microphone),
        ] {
            if !rows.contains(&extra) {
                rows.push(extra);
            }
        }
        rows
    }

    pub fn state_json(&self) -> String {
        let indicators: Vec<String> = self
            .bus
            .active_indicators()
            .iter()
            .map(|p| format!("\"{}\"", p.name()))
            .collect();
        let grants: Vec<String> = self
            .bus
            .permissions
            .live_grants()
            .iter()
            .map(|g| {
                format!(
                    "{{\"service\":{},\"permission\":\"{}\"}}",
                    g.subject,
                    g.permission.name()
                )
            })
            .collect();
        let permission_rows: Vec<String> = self
            .permission_rows()
            .iter()
            .map(|(service, permission)| {
                format!(
                    "{{\"service\":{},\"service_name\":\"{}\",\"permission\":\"{}\",\"sensitive\":{}}}",
                    service.code(),
                    service.name(),
                    permission.name(),
                    permission.is_sensitive()
                )
            })
            .collect();
        let services: Vec<String> = catalogue()
            .iter()
            .map(|s| {
                let inputs: Vec<String> =
                    s.inputs.iter().map(|m| format!("{m:?}")).collect();
                let outputs: Vec<String> =
                    s.outputs.iter().map(|m| format!("{m:?}")).collect();
                let permissions: Vec<String> = s
                    .required_permissions
                    .iter()
                    .map(|p| format!("\"{}\"", p.name()))
                    .collect();
                format!(
                    "{{\"name\":\"{}\",\"phase\":\"{}\",\"offline\":{},\"inputs\":\"{}\",\"outputs\":\"{}\",\"permissions\":[{}]}}",
                    s.id.name(),
                    s.implemented_in_phase,
                    s.offline_capable,
                    inputs.join(", "),
                    outputs.join(", "),
                    permissions.join(",")
                )
            })
            .collect();
        let report = self.models.storage_report();
        let model_list: Vec<String> = self
            .models
            .states
            .iter()
            .map(|state| {
                format!(
                    "{{\"id\":\"{}\",\"version\":\"{}\",\"status\":\"{:?}\",\"bytes\":{},\"license\":\"{}\"}}",
                    json_escape(&state.package.id),
                    json_escape(&state.package.version),
                    state.status,
                    state.present_bytes,
                    json_escape(&state.package.license)
                )
            })
            .collect();
        let audit: Vec<String> = self
            .bus
            .audit
            .entries()
            .iter()
            .rev()
            .take(60)
            .rev()
            .map(|e| {
                format!(
                    "{{\"seq\":{},\"actor\":{},\"action\":\"{}\",\"detail\":\"{}\"}}",
                    e.seq,
                    e.actor,
                    json_escape(&e.action),
                    json_escape(&e.detail)
                )
            })
            .collect();
        let plan = plan_execution(ModelType::Language, &self.inventory, true, 1);
        format!(
            "{{\"indicators\":[{}],\"grants\":[{}],\"permission_rows\":[{}],\"services\":[{}],\
             \"models\":{{\"installed\":{},\"total\":{},\"quarantined\":{},\"bytes\":{},\"list\":[{}]}},\
             \"inventory\":{{\"cores\":{},\"ram_mib\":{},\"gpu\":{},\"npu\":{},\"provider\":\"{}\"}},\
             \"audit_valid\":{},\"audit\":[{}]}}",
            indicators.join(","),
            grants.join(","),
            permission_rows.join(","),
            services.join(","),
            report.installed_packages,
            self.models.states.len(),
            report.quarantined_packages,
            report.present_bytes,
            model_list.join(","),
            self.inventory.cpu_cores,
            self.inventory.ram_mib,
            self.inventory.gpu_present,
            self.inventory.npu_present,
            plan.provider.name(),
            self.bus.audit.verify_chain(),
            audit.join(",")
        )
    }

    fn intent_json(&mut self, request: &str) -> String {
        let intent = route_intent(request);
        let step = PlanStep {
            service: intent.service,
            action: intent.action.to_string(),
            required_permissions: intent.required_permissions.clone(),
            requires_approval: intent.requires_approval,
        };
        let status = validate_plan(&self.bus, &[step], false)
            .into_iter()
            .next()
            .unwrap_or(StepStatus::Ready);
        let (status_name, missing, reply) = match &status {
            StepStatus::Ready => (
                "ready",
                String::new(),
                format!(
                    "Ready. {} can run '{}' now — no missing permissions.",
                    intent.service.name(),
                    intent.action
                ),
            ),
            StepStatus::NeedsUserApproval => (
                "needs-approval",
                String::new(),
                format!(
                    "Permissions are in place, but '{}' is a sensitive action and needs your explicit approval before {} runs it.",
                    intent.action,
                    intent.service.name()
                ),
            ),
            StepStatus::BlockedMissingGrant(permission) => (
                "blocked",
                permission.name().to_string(),
                format!(
                    "I can't do that yet: {} needs the '{}' permission, which you haven't granted. Grant it in the Permission Center and ask again — I will not work around the gate.",
                    intent.service.name(),
                    permission.name()
                ),
            ),
        };
        self.bus.audit.record(
            self.bus.now(),
            intent.service.code(),
            "intent-routed",
            &format!(
                "'{}' -> {}:{} status={}",
                truncate(request, 80),
                intent.service.name(),
                intent.action,
                status_name
            ),
        );
        let permissions: Vec<String> = intent
            .required_permissions
            .iter()
            .map(|p| format!("\"{}\"", p.name()))
            .collect();
        format!(
            "{{\"ok\":true,\"reply\":\"{}\",\"status\":\"{}\",\"missing\":\"{}\",\"service\":\"{}\",\"action\":\"{}\",\"permissions\":[{}],\"rationale\":\"{}\"}}",
            json_escape(&reply),
            status_name,
            missing,
            intent.service.name(),
            intent.action,
            permissions.join(","),
            json_escape(&intent.rationale)
        )
    }

    /// Pure request handler: (method, path, body) -> (status,
    /// content_type, response_body). The socket server is a thin
    /// shell around this.
    pub fn handle(&mut self, method: &str, path: &str, body: &str) -> (u16, &'static str, String) {
        match (method, path) {
            ("GET", "/") | ("GET", "/index.html") => {
                (200, "text/html; charset=utf-8", DESKTOP_HTML.to_string())
            }
            ("GET", "/api/state") => (200, "application/json", self.state_json()),
            ("POST", "/api/intent") => (200, "application/json", self.intent_json(body)),
            ("POST", "/api/grant") => (200, "application/json", self.grant(body)),
            ("POST", "/api/revoke") => (200, "application/json", self.revoke(body)),
            ("POST", "/api/sensor") => (200, "application/json", self.sensor(body)),
            _ => (
                404,
                "application/json",
                "{\"ok\":false,\"error\":\"not found\"}".into(),
            ),
        }
    }

    fn grant(&mut self, body: &str) -> String {
        let params = parse_form(body);
        let Some(service) = params
            .get("service")
            .and_then(|s| s.parse::<u16>().ok())
            .and_then(ServiceId::from_code)
        else {
            return error_json("unknown service");
        };
        let Some(permission) = params
            .get("permission")
            .and_then(|name| permission_from_name(name))
        else {
            return error_json("unknown permission");
        };
        let confirmed = params.get("confirmed").map(|v| v == "1").unwrap_or(false);
        let consent = params.get("consent").cloned().filter(|s| !s.is_empty());
        match self.bus.grant(
            service.code(),
            permission,
            confirmed,
            consent,
            DESKTOP_GRANT_TTL_TICKS,
        ) {
            Ok(()) => format!(
                "{{\"ok\":true,\"message\":\"'{}' granted to {} for {} ticks\"}}",
                permission.name(),
                service.name(),
                DESKTOP_GRANT_TTL_TICKS
            ),
            Err(e) => error_json(&format!("{e}")),
        }
    }

    fn revoke(&mut self, body: &str) -> String {
        let params = parse_form(body);
        let Some(service) = params
            .get("service")
            .and_then(|s| s.parse::<u16>().ok())
            .and_then(ServiceId::from_code)
        else {
            return error_json("unknown service");
        };
        let Some(permission) = params
            .get("permission")
            .and_then(|name| permission_from_name(name))
        else {
            return error_json("unknown permission");
        };
        let revoked = self.bus.revoke(service.code(), permission);
        format!(
            "{{\"ok\":true,\"message\":\"revoked {revoked} grant(s); live sensor sessions ended\"}}"
        )
    }

    fn sensor(&mut self, body: &str) -> String {
        let params = parse_form(body);
        let service = match params.get("service").map(|s| s.as_str()) {
            Some("listening") => ServiceId::Listening,
            Some("speech") => ServiceId::Speech,
            Some("camera") => ServiceId::Camera,
            Some("screen") => ServiceId::Screen,
            _ => return error_json("unknown sensor service"),
        };
        let Some(permission) = params
            .get("permission")
            .and_then(|name| permission_from_name(name))
        else {
            return error_json("unknown permission");
        };
        match params.get("action").map(|s| s.as_str()) {
            Some("start") => match self.bus.start_sensor_session(service.code(), permission) {
                Ok(()) => format!(
                    "{{\"ok\":true,\"message\":\"{} session live — indicator lit\"}}",
                    permission.name()
                ),
                Err(e) => error_json(&format!(
                    "{e}. Grant '{}' to {} in the Permission Center first.",
                    permission.name(),
                    service.name()
                )),
            },
            Some("stop") => {
                self.bus.stop_sensor_session(service.code(), permission);
                format!(
                    "{{\"ok\":true,\"message\":\"{} session stopped — indicator off\"}}",
                    permission.name()
                )
            }
            _ => error_json("action must be start or stop"),
        }
    }
}

/// Serve the desktop on loopback. Blocking; run in its own
/// process/thread. Binds 127.0.0.1 only — the desktop shell is
/// never exposed to the network by default.
pub fn serve(state: &mut DesktopState, port: u16) -> std::io::Result<()> {
    let listener = TcpListener::bind(("127.0.0.1", port))?;
    println!("NOEMA desktop at http://127.0.0.1:{port}/  (loopback only, Ctrl-C to stop)");
    for stream in listener.incoming() {
        let mut stream = match stream {
            Ok(stream) => stream,
            Err(_) => continue,
        };
        let mut buffer = [0u8; 16384];
        let read = stream.read(&mut buffer).unwrap_or(0);
        let request = String::from_utf8_lossy(&buffer[..read]).to_string();
        let mut parts = request.splitn(2, "\r\n\r\n");
        let head = parts.next().unwrap_or("");
        let body = parts.next().unwrap_or("");
        let mut first_line = head.split_whitespace();
        let method = first_line.next().unwrap_or("GET");
        let path = first_line.next().unwrap_or("/");
        let path = path.split('?').next().unwrap_or("/");
        // Honor Content-Length for bodies split across reads.
        let content_length: usize = head
            .lines()
            .find_map(|line| {
                line.to_lowercase()
                    .strip_prefix("content-length:")
                    .and_then(|value| value.trim().parse().ok())
            })
            .unwrap_or(body.len());
        let mut body = body.to_string();
        while body.len() < content_length {
            let mut chunk = [0u8; 4096];
            match stream.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => body.push_str(&String::from_utf8_lossy(&chunk[..n])),
            }
        }
        let (status, content_type, response) = state.handle(method, path, &body);
        let status_text = match status {
            200 => "200 OK",
            404 => "404 Not Found",
            _ => "500 Internal Server Error",
        };
        let _ = write!(
            stream,
            "HTTP/1.1 {status_text}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{response}",
            response.len()
        );
    }
    Ok(())
}

pub fn permission_from_name(name: &str) -> Option<Permission> {
    Some(match name {
        "microphone" => Permission::Microphone,
        "camera" => Permission::Camera,
        "screen-capture" => Permission::ScreenCapture,
        "screen-window" => Permission::ScreenWindow,
        "audio-playback" => Permission::AudioPlayback,
        "file-read" => Permission::FileRead,
        "file-write" => Permission::FileWrite,
        "network" => Permission::Network,
        "model-install" => Permission::ModelInstall,
        "voice-clone" => Permission::VoiceClone,
        "screen-control" => Permission::ScreenControl,
        _ => return None,
    })
}

fn parse_form(body: &str) -> std::collections::HashMap<String, String> {
    body.split('&')
        .filter_map(|pair| pair.split_once('='))
        .map(|(key, value)| (key.to_string(), url_decode(value)))
        .collect()
}

fn url_decode(value: &str) -> String {
    let bytes = value.replace('+', " ").into_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(byte) = u8::from_str_radix(hex, 16) {
                    out.push(byte);
                    i += 3;
                    continue;
                }
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).to_string()
}

fn json_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            ch if (ch as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", ch as u32)),
            ch => out.push(ch),
        }
    }
    out
}

fn error_json(message: &str) -> String {
    format!("{{\"ok\":false,\"error\":\"{}\"}}", json_escape(message))
}

fn truncate(text: &str, max_chars: usize) -> String {
    text.chars().take(max_chars).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state() -> DesktopState {
        DesktopState::new(&crate::test_tmp_dir("desktop-models"))
    }

    #[test]
    fn desktop_serves_shell_and_state() {
        let mut state = state();
        let (status, content_type, body) = state.handle("GET", "/", "");
        assert_eq!(status, 200);
        assert!(content_type.contains("text/html"));
        assert!(body.contains("NOEMA"));
        assert!(body.contains("Permission Center"));
        let (status, _, body) = state.handle("GET", "/api/state", "");
        assert_eq!(status, 200);
        assert!(body.contains("noema-ai-core"));
        assert!(body.contains("\"audit_valid\":true"));
        assert!(body.contains("whisper-base"));
        let (status, _, _) = state.handle("GET", "/nope", "");
        assert_eq!(status, 404);
    }

    #[test]
    fn intent_blocked_then_grant_then_approval() {
        let mut state = state();
        // Click request: blocked on screen-capture first.
        let (_, _, body) = state.handle("POST", "/api/intent", "Click the Sign In button");
        assert!(body.contains("\"status\":\"blocked\""), "{body}");
        // Grant both screen permissions with confirmation.
        for permission in ["screen-capture", "screen-control"] {
            let (_, _, body) = state.handle(
                "POST",
                "/api/grant",
                &format!("service=8&permission={permission}&confirmed=1"),
            );
            assert!(body.contains("\"ok\":true"), "{body}");
        }
        // Now it needs per-action approval, not silently ready.
        let (_, _, body) = state.handle("POST", "/api/intent", "Click the Sign In button");
        assert!(body.contains("\"status\":\"needs-approval\""), "{body}");
        // Revoke: blocked again immediately.
        state.handle("POST", "/api/revoke", "service=8&permission=screen-control");
        let (_, _, body) = state.handle("POST", "/api/intent", "Click the Sign In button");
        assert!(body.contains("\"status\":\"blocked\""), "{body}");
        // Audit chain still valid after all of it.
        assert!(state.bus.audit.verify_chain());
    }

    #[test]
    fn sensitive_grant_requires_confirmation_and_consent() {
        let mut state = state();
        // Microphone without confirmation refused.
        let (_, _, body) =
            state.handle("POST", "/api/grant", "service=3&permission=microphone");
        assert!(body.contains("\"ok\":false"), "{body}");
        // Voice clone without consent subject refused even confirmed.
        let (_, _, body) = state.handle(
            "POST",
            "/api/grant",
            "service=4&permission=voice-clone&confirmed=1",
        );
        assert!(body.contains("\"ok\":false"), "{body}");
        let (_, _, body) = state.handle(
            "POST",
            "/api/grant",
            "service=4&permission=voice-clone&confirmed=1&consent=Sush",
        );
        assert!(body.contains("\"ok\":true"), "{body}");
    }

    #[test]
    fn sensor_indicator_lifecycle_via_api() {
        let mut state = state();
        // No grant: denied, no indicator.
        let (_, _, body) = state.handle(
            "POST",
            "/api/sensor",
            "service=listening&permission=microphone&action=start",
        );
        assert!(body.contains("\"ok\":false"), "{body}");
        assert!(state.bus.active_indicators().is_empty());
        state.handle(
            "POST",
            "/api/grant",
            "service=3&permission=microphone&confirmed=1",
        );
        let (_, _, body) = state.handle(
            "POST",
            "/api/sensor",
            "service=listening&permission=microphone&action=start",
        );
        assert!(body.contains("\"ok\":true"), "{body}");
        assert_eq!(state.bus.active_indicators(), vec![Permission::Microphone]);
        // Revoke kills session + indicator instantly.
        state.handle("POST", "/api/revoke", "service=3&permission=microphone");
        assert!(state.bus.active_indicators().is_empty());
        let (_, _, body) = state.handle("GET", "/api/state", "");
        assert!(body.contains("\"indicators\":[]"), "{body}");
    }
}
