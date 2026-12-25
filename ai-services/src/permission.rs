//! Permission engine: the privacy core of Phase 19.
//!
//! Rules enforced here, by construction rather than by convention:
//! * Default deny. No grant, no access — there is no "allow all" path.
//! * Sensitive permissions (microphone, camera, screen, voice cloning)
//!   can only be granted with explicit user confirmation. A service
//!   cannot grant itself anything; only the confirmation flag, which in
//!   the real OS comes from a trusted system dialog, unlocks them.
//! * Every grant expires (tick-based, so it ports to a kernel clock)
//!   and can be revoked instantly; revocation is checked on every use.
//! * Subjects are service codes (u16, see registry::ServiceId::code) so
//!   this module has no dependency on the service catalogue.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Permission {
    Microphone = 1,
    Camera = 2,
    ScreenCapture = 3,
    /// A single user-selected window, narrower than full screen capture.
    ScreenWindow = 4,
    AudioPlayback = 5,
    FileRead = 6,
    FileWrite = 7,
    Network = 8,
    ModelInstall = 9,
    /// Cloning a person's voice: requires that person's explicit consent,
    /// modelled here as a sensitive grant that additionally records whose
    /// consent it rests on (see Grant::consent_subject).
    VoiceClone = 10,
    /// Injecting input (clicks/keys) into the user's session.
    /// Sensitive: explicit confirmation + per-action approval.
    ScreenControl = 11,
}

impl Permission {
    pub fn code(self) -> u8 {
        self as u8
    }

    pub fn from_code(code: u8) -> Option<Self> {
        Some(match code {
            1 => Self::Microphone,
            2 => Self::Camera,
            3 => Self::ScreenCapture,
            4 => Self::ScreenWindow,
            5 => Self::AudioPlayback,
            6 => Self::FileRead,
            7 => Self::FileWrite,
            8 => Self::Network,
            9 => Self::ModelInstall,
            10 => Self::VoiceClone,
            11 => Self::ScreenControl,
            _ => return None,
        })
    }

    /// Sensitive = can observe the user or impersonate a person.
    /// These need explicit user confirmation and drive the recording
    /// indicators. No silent activation, ever.
    pub fn is_sensitive(self) -> bool {
        matches!(
            self,
            Self::Microphone
                | Self::Camera
                | Self::ScreenCapture
                | Self::ScreenWindow
                | Self::VoiceClone
                | Self::ScreenControl
        )
    }

    /// Bit for capability-token masks (src/ipc.rs).
    pub fn mask_bit(self) -> u32 {
        1u32 << (self.code() as u32)
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Microphone => "microphone",
            Self::Camera => "camera",
            Self::ScreenCapture => "screen-capture",
            Self::ScreenWindow => "screen-window",
            Self::AudioPlayback => "audio-playback",
            Self::FileRead => "file-read",
            Self::FileWrite => "file-write",
            Self::Network => "network",
            Self::ModelInstall => "model-install",
            Self::VoiceClone => "voice-clone",
            Self::ScreenControl => "screen-control",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Grant {
    pub subject: u16,
    pub permission: Permission,
    pub user_confirmed: bool,
    /// For VoiceClone: whose voice may be cloned. Required for that
    /// permission, ignored otherwise.
    pub consent_subject: Option<String>,
    pub granted_at_tick: u64,
    pub expires_at_tick: u64,
    pub revoked: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PermissionError {
    /// Sensitive permission requested without explicit user confirmation.
    ConfirmationRequired(Permission),
    /// Voice cloning without naming whose consent it rests on.
    ConsentSubjectRequired,
    /// Zero or past expiry: grants must be time-bounded.
    InvalidExpiry,
}

impl core::fmt::Display for PermissionError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::ConfirmationRequired(p) => write!(
                f,
                "permission '{}' is sensitive and requires explicit user confirmation",
                p.name()
            ),
            Self::ConsentSubjectRequired => {
                write!(f, "voice-clone grant must name whose consent it rests on")
            }
            Self::InvalidExpiry => write!(f, "grant expiry must be in the future"),
        }
    }
}
impl std::error::Error for PermissionError {}

#[derive(Debug, Default)]
pub struct PermissionEngine {
    grants: Vec<Grant>,
    now_tick: u64,
}

impl PermissionEngine {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn now(&self) -> u64 {
        self.now_tick
    }

    pub fn advance_clock(&mut self, to_tick: u64) {
        // Monotonic: a clock that goes backwards would resurrect
        // expired grants, so it never does.
        if to_tick > self.now_tick {
            self.now_tick = to_tick;
        }
    }

    pub fn grant(
        &mut self,
        subject: u16,
        permission: Permission,
        user_confirmed: bool,
        consent_subject: Option<String>,
        ttl_ticks: u64,
    ) -> Result<(), PermissionError> {
        if permission.is_sensitive() && !user_confirmed {
            return Err(PermissionError::ConfirmationRequired(permission));
        }
        if permission == Permission::VoiceClone && consent_subject.is_none() {
            return Err(PermissionError::ConsentSubjectRequired);
        }
        if ttl_ticks == 0 {
            return Err(PermissionError::InvalidExpiry);
        }
        self.grants.push(Grant {
            subject,
            permission,
            user_confirmed,
            consent_subject,
            granted_at_tick: self.now_tick,
            expires_at_tick: self.now_tick.saturating_add(ttl_ticks),
            revoked: false,
        });
        Ok(())
    }

    /// The only question that matters, asked on every use.
    pub fn check(&self, subject: u16, permission: Permission) -> bool {
        self.grants.iter().any(|g| {
            g.subject == subject
                && g.permission == permission
                && !g.revoked
                && self.now_tick < g.expires_at_tick
        })
    }

    /// Revoke every grant of `permission` held by `subject`.
    /// Returns how many live grants were revoked.
    pub fn revoke(&mut self, subject: u16, permission: Permission) -> usize {
        let mut n = 0;
        for g in &mut self.grants {
            if g.subject == subject && g.permission == permission && !g.revoked {
                g.revoked = true;
                n += 1;
            }
        }
        n
    }

    pub fn revoke_all(&mut self, subject: u16) -> usize {
        let mut n = 0;
        for g in &mut self.grants {
            if g.subject == subject && !g.revoked {
                g.revoked = true;
                n += 1;
            }
        }
        n
    }

    /// Live grants, for the privacy dashboard (Phase 19M renders this).
    pub fn live_grants(&self) -> Vec<&Grant> {
        self.grants
            .iter()
            .filter(|g| !g.revoked && self.now_tick < g.expires_at_tick)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_deny_and_sensitive_needs_confirmation() {
        let mut e = PermissionEngine::new();
        assert!(!e.check(7, Permission::Camera));
        // No confirmation -> refused, and nothing is recorded as granted.
        assert_eq!(
            e.grant(7, Permission::Camera, false, None, 100),
            Err(PermissionError::ConfirmationRequired(Permission::Camera))
        );
        assert!(!e.check(7, Permission::Camera));
        // With confirmation -> granted, for that subject only.
        e.grant(7, Permission::Camera, true, None, 100).unwrap();
        assert!(e.check(7, Permission::Camera));
        assert!(!e.check(8, Permission::Camera));
        assert!(!e.check(7, Permission::Microphone));
    }

    #[test]
    fn expiry_and_revocation_are_immediate() {
        let mut e = PermissionEngine::new();
        e.grant(7, Permission::Microphone, true, None, 10).unwrap();
        e.advance_clock(9);
        assert!(e.check(7, Permission::Microphone));
        e.advance_clock(10);
        assert!(!e.check(7, Permission::Microphone), "expired at boundary");
        e.grant(7, Permission::Microphone, true, None, 100).unwrap();
        assert!(e.check(7, Permission::Microphone));
        assert_eq!(e.revoke(7, Permission::Microphone), 2);
        assert!(!e.check(7, Permission::Microphone));
        // Clock never runs backwards.
        e.advance_clock(0);
        assert_eq!(e.now(), 10);
    }

    #[test]
    fn voice_clone_requires_named_consent() {
        let mut e = PermissionEngine::new();
        assert_eq!(
            e.grant(7, Permission::VoiceClone, true, None, 100),
            Err(PermissionError::ConsentSubjectRequired)
        );
        e.grant(
            7,
            Permission::VoiceClone,
            true,
            Some("Sush (self)".to_string()),
            100,
        )
        .unwrap();
        assert!(e.check(7, Permission::VoiceClone));
    }
}
