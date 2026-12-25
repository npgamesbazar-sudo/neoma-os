//! Reference message bus + audit log: where the Phase 19A contracts
//! are actually enforced.
//!
//! This is an in-process reference implementation. It exists so the
//! security semantics are executable and testable today — denial,
//! revocation, recording indicators, audit chaining — before NOEMA has
//! userspace processes to host the real services. When kernel IPC
//! lands, services keep these contracts; only the transport changes.
//!
//! Enforcement on every dispatch, in order:
//! 1. Capability token signature + expiry + permission scope.
//! 2. Token subject must equal the envelope source (no impersonation).
//! 3. If the envelope needs a permission, a live user grant must exist
//!    for the source service *right now* (revocation wins instantly,
//!    even over a still-valid token).
//! 4. Destination must be registered.
//! Every denial and every sensor session is audit-logged in a
//! SHA-256 hash chain, so tampering with history is detectable.

use std::collections::HashMap;

use crate::ipc::{CapabilityToken, Envelope, TokenError};
use crate::permission::{Permission, PermissionEngine, PermissionError};
use crate::sha256::sha256;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuditEntry {
    pub seq: u64,
    pub tick: u64,
    pub actor: u16,
    pub action: String,
    pub detail: String,
    pub prev_hash: [u8; 32],
    pub hash: [u8; 32],
}

#[derive(Debug, Default)]
pub struct AuditLog {
    entries: Vec<AuditEntry>,
}

impl AuditLog {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record(&mut self, tick: u64, actor: u16, action: &str, detail: &str) {
        let seq = self.entries.len() as u64;
        let prev_hash = self.entries.last().map(|e| e.hash).unwrap_or([0u8; 32]);
        let mut material = Vec::new();
        material.extend_from_slice(&prev_hash);
        material.extend_from_slice(&seq.to_le_bytes());
        material.extend_from_slice(&tick.to_le_bytes());
        material.extend_from_slice(&actor.to_le_bytes());
        material.extend_from_slice(action.as_bytes());
        material.push(0);
        material.extend_from_slice(detail.as_bytes());
        let hash = sha256(&material);
        self.entries.push(AuditEntry {
            seq,
            tick,
            actor,
            action: action.to_string(),
            detail: detail.to_string(),
            prev_hash,
            hash,
        });
    }

    /// Recompute the whole chain. Any edited, reordered, or deleted
    /// entry breaks verification.
    pub fn verify_chain(&self) -> bool {
        let mut prev = [0u8; 32];
        for (i, e) in self.entries.iter().enumerate() {
            if e.seq != i as u64 || e.prev_hash != prev {
                return false;
            }
            let mut material = Vec::new();
            material.extend_from_slice(&e.prev_hash);
            material.extend_from_slice(&e.seq.to_le_bytes());
            material.extend_from_slice(&e.tick.to_le_bytes());
            material.extend_from_slice(&e.actor.to_le_bytes());
            material.extend_from_slice(e.action.as_bytes());
            material.push(0);
            material.extend_from_slice(e.detail.as_bytes());
            if sha256(&material) != e.hash {
                return false;
            }
            prev = e.hash;
        }
        true
    }

    pub fn entries(&self) -> &[AuditEntry] {
        &self.entries
    }

    /// Tamper hook for the Phase 19N security audit, so it can prove
    /// verify_chain catches edited history instead of merely
    /// asserting it should. Crate-internal only; no external caller
    /// can rewrite the log through the public API.
    pub(crate) fn tamper_for_audit(&mut self, seq: usize, detail: &str) {
        self.entries[seq].detail = detail.to_string();
    }

    #[cfg(test)]
    pub(crate) fn tamper_for_test(&mut self, seq: usize, detail: &str) {
        self.tamper_for_audit(seq, detail);
    }
}

pub type Handler = Box<dyn FnMut(&Envelope) -> Result<Option<Envelope>, String>>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BusError {
    Token(TokenError),
    /// Envelope source does not match the token subject.
    Impersonation { token_subject: u16, envelope_source: u16 },
    /// No live user grant for the permission this message needs.
    PermissionDenied { subject: u16, permission: Permission },
    NoSuchService(u16),
    HandlerFailed(String),
    Permission(PermissionError),
    /// Sensor session requested for a non-sensor permission.
    NotASensor(Permission),
}

impl core::fmt::Display for BusError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Token(e) => write!(f, "{e}"),
            Self::Impersonation { token_subject, envelope_source } => write!(
                f,
                "token subject {token_subject} cannot send as service {envelope_source}"
            ),
            Self::PermissionDenied { subject, permission } => write!(
                f,
                "service {subject} has no live user grant for '{}'",
                permission.name()
            ),
            Self::NoSuchService(code) => write!(f, "no service registered with code {code}"),
            Self::HandlerFailed(msg) => write!(f, "service handler failed: {msg}"),
            Self::Permission(e) => write!(f, "{e}"),
            Self::NotASensor(p) => write!(f, "'{}' is not a sensor permission", p.name()),
        }
    }
}
impl std::error::Error for BusError {}

pub struct MessageBus {
    key: [u8; 32],
    pub permissions: PermissionEngine,
    pub audit: AuditLog,
    handlers: HashMap<u16, Handler>,
    /// Active sensor sessions: (service, permission). The recording
    /// indicators are derived from this list and nothing else, so an
    /// indicator cannot be off while a sensor session is live.
    sensor_sessions: Vec<(u16, Permission)>,
    next_nonce: u64,
}

impl MessageBus {
    /// `key` is the noema-ai-security signing key. In the real OS it is
    /// generated at first boot and never leaves the security service;
    /// here the caller supplies it (tests use fixed keys).
    pub fn new(key: [u8; 32]) -> Self {
        Self {
            key,
            permissions: PermissionEngine::new(),
            audit: AuditLog::new(),
            handlers: HashMap::new(),
            sensor_sessions: Vec::new(),
            next_nonce: 1,
        }
    }

    pub fn now(&self) -> u64 {
        self.permissions.now()
    }

    pub fn advance_clock(&mut self, to_tick: u64) {
        self.permissions.advance_clock(to_tick);
        // Expired grants kill their sensor sessions too: an indicator
        // must never outlive the grant, and a session must never
        // outlive its permission.
        let now = self.now();
        let permissions = &self.permissions;
        let before = self.sensor_sessions.len();
        self.sensor_sessions
            .retain(|(subject, perm)| permissions.check(*subject, *perm));
        if self.sensor_sessions.len() != before {
            self.audit.record(
                now,
                0,
                "sensor-session-expired",
                "grant expiry ended sensor session(s)",
            );
        }
    }

    pub fn register(&mut self, service_code: u16, handler: Handler) {
        self.handlers.insert(service_code, handler);
        self.audit.record(
            self.now(),
            service_code,
            "service-registered",
            &format!("service {service_code} registered on bus"),
        );
    }

    pub fn issue_token(
        &mut self,
        subject: u16,
        permissions: &[Permission],
        ttl_ticks: u64,
    ) -> CapabilityToken {
        let nonce = self.next_nonce;
        self.next_nonce += 1;
        CapabilityToken::issue(&self.key, subject, permissions, self.now(), ttl_ticks, nonce)
    }

    /// Grant a permission (the user-confirmation rules live in the
    /// permission engine) and audit it.
    pub fn grant(
        &mut self,
        subject: u16,
        permission: Permission,
        user_confirmed: bool,
        consent_subject: Option<String>,
        ttl_ticks: u64,
    ) -> Result<(), BusError> {
        self.permissions
            .grant(subject, permission, user_confirmed, consent_subject, ttl_ticks)
            .map_err(BusError::Permission)?;
        self.audit.record(
            self.now(),
            subject,
            "permission-granted",
            &format!("'{}' granted to service {subject}", permission.name()),
        );
        Ok(())
    }

    /// Revoke and immediately end any sensor session that depended on
    /// the grant. This is the "stop the camera now" path.
    pub fn revoke(&mut self, subject: u16, permission: Permission) -> usize {
        let n = self.permissions.revoke(subject, permission);
        self.sensor_sessions
            .retain(|(s, p)| !(*s == subject && *p == permission));
        self.audit.record(
            self.now(),
            subject,
            "permission-revoked",
            &format!(
                "'{}' revoked from service {subject} ({n} grant(s)); sensor sessions ended",
                permission.name()
            ),
        );
        n
    }

    /// Start a microphone/camera/screen session. Requires a live grant
    /// (which itself required user confirmation). Lights the indicator.
    pub fn start_sensor_session(
        &mut self,
        subject: u16,
        permission: Permission,
    ) -> Result<(), BusError> {
        if !matches!(
            permission,
            Permission::Microphone
                | Permission::Camera
                | Permission::ScreenCapture
                | Permission::ScreenWindow
        ) {
            return Err(BusError::NotASensor(permission));
        }
        if !self.permissions.check(subject, permission) {
            self.audit.record(
                self.now(),
                subject,
                "sensor-session-denied",
                &format!(
                    "service {subject} tried to start '{}' without a live grant",
                    permission.name()
                ),
            );
            return Err(BusError::PermissionDenied { subject, permission });
        }
        if !self.sensor_sessions.contains(&(subject, permission)) {
            self.sensor_sessions.push((subject, permission));
        }
        self.audit.record(
            self.now(),
            subject,
            "sensor-session-started",
            &format!("'{}' active for service {subject}", permission.name()),
        );
        Ok(())
    }

    pub fn stop_sensor_session(&mut self, subject: u16, permission: Permission) {
        self.sensor_sessions
            .retain(|(s, p)| !(*s == subject && *p == permission));
        self.audit.record(
            self.now(),
            subject,
            "sensor-session-stopped",
            &format!("'{}' stopped for service {subject}", permission.name()),
        );
    }

    /// Which recording indicators must be visible right now.
    pub fn active_indicators(&self) -> Vec<Permission> {
        let mut out: Vec<Permission> = Vec::new();
        for (_, perm) in &self.sensor_sessions {
            if !out.contains(perm) {
                out.push(*perm);
            }
        }
        out
    }

    pub fn dispatch(
        &mut self,
        token: &CapabilityToken,
        envelope: &Envelope,
    ) -> Result<Option<Envelope>, BusError> {
        let now = self.now();
        if token.subject != envelope.source {
            self.audit.record(
                now,
                envelope.source,
                "dispatch-denied",
                "token subject does not match envelope source (impersonation)",
            );
            return Err(BusError::Impersonation {
                token_subject: token.subject,
                envelope_source: envelope.source,
            });
        }
        if let Err(e) = token.verify(&self.key, now, envelope.required_permission) {
            self.audit.record(
                now,
                envelope.source,
                "dispatch-denied",
                &format!("token rejected: {e}"),
            );
            return Err(BusError::Token(e));
        }
        if let Some(permission) = envelope.required_permission {
            if !self.permissions.check(envelope.source, permission) {
                self.audit.record(
                    now,
                    envelope.source,
                    "dispatch-denied",
                    &format!(
                        "no live user grant for '{}'",
                        permission.name()
                    ),
                );
                return Err(BusError::PermissionDenied {
                    subject: envelope.source,
                    permission,
                });
            }
        }
        let handler = match self.handlers.get_mut(&envelope.destination) {
            Some(h) => h,
            None => {
                self.audit.record(
                    now,
                    envelope.source,
                    "dispatch-denied",
                    &format!("destination {} not registered", envelope.destination),
                );
                return Err(BusError::NoSuchService(envelope.destination));
            }
        };
        match handler(envelope) {
            Ok(reply) => Ok(reply),
            Err(msg) => Err(BusError::HandlerFailed(msg)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ipc::{MessageKind, Payload, Priority};
    use crate::registry::ServiceId;

    fn envelope(source: ServiceId, dest: ServiceId, perm: Option<Permission>) -> Envelope {
        Envelope {
            message_id: 1,
            correlation_id: 0,
            source: source.code(),
            destination: dest.code(),
            kind: MessageKind::Request,
            priority: Priority::Normal,
            deadline_tick: 0,
            required_permission: perm,
            payload: Payload::Text("what is in front of my camera?".into()),
        }
    }

    fn bus_with_camera() -> MessageBus {
        let mut bus = MessageBus::new([3u8; 32]);
        bus.register(
            ServiceId::Camera.code(),
            Box::new(|env| {
                Ok(Some(Envelope {
                    message_id: env.message_id + 100,
                    correlation_id: env.message_id,
                    source: env.destination,
                    destination: env.source,
                    kind: MessageKind::Response,
                    priority: Priority::Normal,
                    deadline_tick: 0,
                    required_permission: None,
                    payload: Payload::Text("frame captured (simulated service)".into()),
                }))
            }),
        );
        bus
    }

    #[test]
    fn camera_request_denied_without_grant_then_allowed_with_one() {
        let mut bus = bus_with_camera();
        let token = bus.issue_token(
            ServiceId::Multimodal.code(),
            &[Permission::Camera],
            1000,
        );
        let env = envelope(
            ServiceId::Multimodal,
            ServiceId::Camera,
            Some(Permission::Camera),
        );
        // Token alone is not enough: no user grant yet.
        assert!(matches!(
            bus.dispatch(&token, &env),
            Err(BusError::PermissionDenied { .. })
        ));
        // Grant without user confirmation is refused for camera.
        assert!(bus
            .grant(ServiceId::Multimodal.code(), Permission::Camera, false, None, 1000)
            .is_err());
        // Confirmed grant -> dispatch succeeds.
        bus.grant(ServiceId::Multimodal.code(), Permission::Camera, true, None, 1000)
            .unwrap();
        let reply = bus.dispatch(&token, &env).unwrap().unwrap();
        assert_eq!(reply.kind, MessageKind::Response);
        // Revocation wins instantly, token still unexpired.
        bus.revoke(ServiceId::Multimodal.code(), Permission::Camera);
        assert!(matches!(
            bus.dispatch(&token, &env),
            Err(BusError::PermissionDenied { .. })
        ));
        assert!(bus.audit.verify_chain());
    }

    #[test]
    fn sensor_indicator_lifecycle_and_revocation_kill() {
        let mut bus = bus_with_camera();
        let cam = ServiceId::Camera.code();
        // No grant -> cannot start, no indicator.
        assert!(bus.start_sensor_session(cam, Permission::Camera).is_err());
        assert!(bus.active_indicators().is_empty());
        bus.grant(cam, Permission::Camera, true, None, 100).unwrap();
        bus.start_sensor_session(cam, Permission::Camera).unwrap();
        assert_eq!(bus.active_indicators(), vec![Permission::Camera]);
        // Revoke mid-session: session and indicator die immediately.
        bus.revoke(cam, Permission::Camera);
        assert!(bus.active_indicators().is_empty());
        // Expiry also ends sessions.
        bus.grant(cam, Permission::Camera, true, None, 10).unwrap();
        bus.start_sensor_session(cam, Permission::Camera).unwrap();
        bus.advance_clock(10);
        assert!(bus.active_indicators().is_empty());
    }

    #[test]
    fn impersonation_is_denied_and_audited() {
        let mut bus = bus_with_camera();
        let token = bus.issue_token(ServiceId::Image.code(), &[Permission::Camera], 1000);
        let env = envelope(
            ServiceId::Multimodal,
            ServiceId::Camera,
            Some(Permission::Camera),
        );
        assert!(matches!(
            bus.dispatch(&token, &env),
            Err(BusError::Impersonation { .. })
        ));
        assert!(bus
            .audit
            .entries()
            .iter()
            .any(|e| e.action == "dispatch-denied"));
    }

    #[test]
    fn audit_chain_detects_tampering() {
        let mut bus = bus_with_camera();
        bus.grant(ServiceId::Camera.code(), Permission::Camera, true, None, 100)
            .unwrap();
        assert!(bus.audit.verify_chain());
        bus.audit.tamper_for_test(1, "permission-granted (edited history)");
        assert!(!bus.audit.verify_chain());
    }
}
