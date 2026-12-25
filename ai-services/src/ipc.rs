//! IPC contracts: the wire format every Phase 19 service speaks, and
//! the capability tokens that authorize speaking it.
//!
//! Design choices that matter:
//! * Versioned, length-capped, CRC-checked envelopes. A malformed or
//!   oversized frame is rejected, never partially parsed.
//! * Large media (camera frames, audio buffers, video) never travels
//!   inline. It moves as a `SharedBuffer` reference — handle + length +
//!   SHA-256 — so the bus can verify integrity without copying frames
//!   through the message path, and so a receiver can refuse a buffer
//!   whose digest does not match.
//! * Every envelope may declare the permission it needs. The bus
//!   (src/bus.rs) checks that against both the sender's capability
//!   token and the live user grants before routing.
//! * Capability tokens are HMAC-SHA256 signed, expiring, and scoped to
//!   one subject service. Forging or replaying past expiry fails.

use crate::permission::Permission;
use crate::sha256::{ct_eq, hmac_sha256};

pub const PROTOCOL_VERSION: u8 = 1;
pub const MAGIC: [u8; 4] = *b"NXAI";
/// Inline payload cap. Anything bigger must be a SharedBuffer.
pub const MAX_INLINE_PAYLOAD: usize = 64 * 1024;
const HEADER_LEN: usize = 4 + 1 + 1 + 1 + 1 + 8 + 8 + 2 + 2 + 8 + 1 + 4;
const CRC_LEN: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MessageKind {
    Request = 1,
    Response = 2,
    Event = 3,
    Error = 4,
    /// Streaming chunk (partial transcript, audio frames, tokens).
    StreamChunk = 5,
    StreamEnd = 6,
}

impl MessageKind {
    fn from_code(c: u8) -> Option<Self> {
        Some(match c {
            1 => Self::Request,
            2 => Self::Response,
            3 => Self::Event,
            4 => Self::Error,
            5 => Self::StreamChunk,
            6 => Self::StreamEnd,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum Priority {
    Background = 0,
    Normal = 1,
    /// Interactive voice/camera path: latency-sensitive.
    Realtime = 2,
}

impl Priority {
    fn from_code(c: u8) -> Option<Self> {
        Some(match c {
            0 => Self::Background,
            1 => Self::Normal,
            2 => Self::Realtime,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Payload {
    Empty,
    Text(String),
    /// Reference to a shared-memory buffer owned by the sender.
    /// `sha256` is the digest of the buffer contents at send time.
    SharedBuffer {
        handle: u64,
        len: u32,
        sha256: [u8; 32],
        /// MIME-ish tag, e.g. "audio/pcm16;rate=16000", "image/rgb24;w=640;h=480".
        media_type: String,
    },
    /// Reference to a stored object (document, image file, recording)
    /// resolved by the receiving service under its own permissions.
    ObjectRef(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Envelope {
    pub message_id: u64,
    /// 0 = new conversation; otherwise the request this answers/streams.
    pub correlation_id: u64,
    pub source: u16,
    pub destination: u16,
    pub kind: MessageKind,
    pub priority: Priority,
    /// Tick after which the receiver should drop this as stale.
    /// 0 = no deadline.
    pub deadline_tick: u64,
    /// Permission the sender must hold for this message to be routed.
    pub required_permission: Option<Permission>,
    pub payload: Payload,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IpcError {
    TooShort,
    BadMagic,
    UnsupportedVersion(u8),
    BadKind(u8),
    BadPriority(u8),
    BadPermission(u8),
    BadPayloadTag(u8),
    PayloadTooLarge(usize),
    Truncated,
    TrailingBytes,
    BadUtf8,
    CrcMismatch,
}

impl core::fmt::Display for IpcError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "ipc decode error: {self:?}")
    }
}
impl std::error::Error for IpcError {}

/// CRC-32 (IEEE 802.3, reflected) — frame integrity, not security.
/// Security comes from capability tokens; CRC catches corruption.
pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

impl Envelope {
    pub fn encode(&self) -> Result<Vec<u8>, IpcError> {
        let mut payload_bytes = Vec::new();
        let tag: u8 = match &self.payload {
            Payload::Empty => 0,
            Payload::Text(s) => {
                payload_bytes.extend_from_slice(s.as_bytes());
                1
            }
            Payload::SharedBuffer {
                handle,
                len,
                sha256,
                media_type,
            } => {
                payload_bytes.extend_from_slice(&handle.to_le_bytes());
                payload_bytes.extend_from_slice(&len.to_le_bytes());
                payload_bytes.extend_from_slice(sha256);
                payload_bytes.extend_from_slice(media_type.as_bytes());
                2
            }
            Payload::ObjectRef(s) => {
                payload_bytes.extend_from_slice(s.as_bytes());
                3
            }
        };
        if payload_bytes.len() > MAX_INLINE_PAYLOAD {
            return Err(IpcError::PayloadTooLarge(payload_bytes.len()));
        }

        let mut out = Vec::with_capacity(HEADER_LEN + payload_bytes.len() + CRC_LEN);
        out.extend_from_slice(&MAGIC);
        out.push(PROTOCOL_VERSION);
        out.push(self.kind as u8);
        out.push(self.priority as u8);
        out.push(self.required_permission.map(|p| p.code()).unwrap_or(0));
        out.extend_from_slice(&self.message_id.to_le_bytes());
        out.extend_from_slice(&self.correlation_id.to_le_bytes());
        out.extend_from_slice(&self.source.to_le_bytes());
        out.extend_from_slice(&self.destination.to_le_bytes());
        out.extend_from_slice(&self.deadline_tick.to_le_bytes());
        out.push(tag);
        out.extend_from_slice(&(payload_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&payload_bytes);
        let crc = crc32(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, IpcError> {
        if bytes.len() < HEADER_LEN + CRC_LEN {
            return Err(IpcError::TooShort);
        }
        if bytes[0..4] != MAGIC {
            return Err(IpcError::BadMagic);
        }
        let version = bytes[4];
        if version != PROTOCOL_VERSION {
            return Err(IpcError::UnsupportedVersion(version));
        }
        let kind = MessageKind::from_code(bytes[5]).ok_or(IpcError::BadKind(bytes[5]))?;
        let priority =
            Priority::from_code(bytes[6]).ok_or(IpcError::BadPriority(bytes[6]))?;
        let required_permission = match bytes[7] {
            0 => None,
            code => Some(
                Permission::from_code(code).ok_or(IpcError::BadPermission(code))?,
            ),
        };
        let u64_at = |off: usize| u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
        let u16_at = |off: usize| u16::from_le_bytes(bytes[off..off + 2].try_into().unwrap());
        let message_id = u64_at(8);
        let correlation_id = u64_at(16);
        let source = u16_at(24);
        let destination = u16_at(26);
        let deadline_tick = u64_at(28);
        let tag = bytes[36];
        let payload_len =
            u32::from_le_bytes(bytes[37..41].try_into().unwrap()) as usize;
        if payload_len > MAX_INLINE_PAYLOAD {
            return Err(IpcError::PayloadTooLarge(payload_len));
        }
        let payload_start = HEADER_LEN;
        let payload_end = payload_start + payload_len;
        if bytes.len() < payload_end + CRC_LEN {
            return Err(IpcError::Truncated);
        }
        if bytes.len() > payload_end + CRC_LEN {
            return Err(IpcError::TrailingBytes);
        }
        let expected_crc =
            u32::from_le_bytes(bytes[payload_end..payload_end + 4].try_into().unwrap());
        if crc32(&bytes[..payload_end]) != expected_crc {
            return Err(IpcError::CrcMismatch);
        }
        let raw = &bytes[payload_start..payload_end];
        let utf8 = |b: &[u8]| {
            core::str::from_utf8(b)
                .map(|s| s.to_string())
                .map_err(|_| IpcError::BadUtf8)
        };
        let payload = match tag {
            0 => {
                if !raw.is_empty() {
                    return Err(IpcError::TrailingBytes);
                }
                Payload::Empty
            }
            1 => Payload::Text(utf8(raw)?),
            2 => {
                if raw.len() < 8 + 4 + 32 {
                    return Err(IpcError::Truncated);
                }
                let handle = u64::from_le_bytes(raw[0..8].try_into().unwrap());
                let len = u32::from_le_bytes(raw[8..12].try_into().unwrap());
                let mut sha256 = [0u8; 32];
                sha256.copy_from_slice(&raw[12..44]);
                Payload::SharedBuffer {
                    handle,
                    len,
                    sha256,
                    media_type: utf8(&raw[44..])?,
                }
            }
            3 => Payload::ObjectRef(utf8(raw)?),
            other => return Err(IpcError::BadPayloadTag(other)),
        };
        Ok(Self {
            message_id,
            correlation_id,
            source,
            destination,
            kind,
            priority,
            deadline_tick,
            required_permission,
            payload,
        })
    }
}

// --------------------------------------------------------- capability token

/// A signed, expiring, single-subject authorization. The bus signing
/// key never leaves noema-ai-security; services only hold tokens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapabilityToken {
    pub subject: u16,
    pub permissions_mask: u32,
    pub issued_at_tick: u64,
    pub expires_at_tick: u64,
    pub nonce: u64,
    pub mac: [u8; 32],
}

impl CapabilityToken {
    fn signed_bytes(&self) -> [u8; 30] {
        let mut b = [0u8; 30];
        b[0..2].copy_from_slice(&self.subject.to_le_bytes());
        b[2..6].copy_from_slice(&self.permissions_mask.to_le_bytes());
        b[6..14].copy_from_slice(&self.issued_at_tick.to_le_bytes());
        b[14..22].copy_from_slice(&self.expires_at_tick.to_le_bytes());
        b[22..30].copy_from_slice(&self.nonce.to_le_bytes());
        b
    }

    pub fn issue(
        key: &[u8; 32],
        subject: u16,
        permissions: &[Permission],
        now_tick: u64,
        ttl_ticks: u64,
        nonce: u64,
    ) -> Self {
        let mut mask = 0u32;
        for p in permissions {
            mask |= p.mask_bit();
        }
        let mut token = Self {
            subject,
            permissions_mask: mask,
            issued_at_tick: now_tick,
            expires_at_tick: now_tick.saturating_add(ttl_ticks),
            nonce,
            mac: [0u8; 32],
        };
        token.mac = hmac_sha256(key, &token.signed_bytes());
        token
    }

    /// Verify signature, expiry, and (if given) that the token carries
    /// the permission this message needs. All three, every time.
    pub fn verify(
        &self,
        key: &[u8; 32],
        now_tick: u64,
        required: Option<Permission>,
    ) -> Result<(), TokenError> {
        let expected = hmac_sha256(key, &self.signed_bytes());
        if !ct_eq(&expected, &self.mac) {
            return Err(TokenError::BadSignature);
        }
        if now_tick >= self.expires_at_tick {
            return Err(TokenError::Expired);
        }
        if let Some(p) = required {
            if self.permissions_mask & p.mask_bit() == 0 {
                return Err(TokenError::MissingPermission(p));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenError {
    BadSignature,
    Expired,
    MissingPermission(Permission),
}

impl core::fmt::Display for TokenError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "capability token rejected: {self:?}")
    }
}
impl std::error::Error for TokenError {}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(payload: Payload) -> Envelope {
        Envelope {
            message_id: 42,
            correlation_id: 7,
            source: 11,
            destination: 7,
            kind: MessageKind::Request,
            priority: Priority::Realtime,
            deadline_tick: 1000,
            required_permission: Some(Permission::Camera),
            payload,
        }
    }

    #[test]
    fn crc32_known_vector() {
        // Standard check value for "123456789".
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn envelope_roundtrips_all_payload_kinds() {
        for payload in [
            Payload::Empty,
            Payload::Text("नमस्ते, Noema — explain this screen".into()),
            Payload::SharedBuffer {
                handle: 99,
                len: 640 * 480 * 3,
                sha256: [0xAB; 32],
                media_type: "image/rgb24;w=640;h=480".into(),
            },
            Payload::ObjectRef("object:photo-001".into()),
        ] {
            let env = sample(payload);
            let bytes = env.encode().unwrap();
            assert_eq!(Envelope::decode(&bytes).unwrap(), env);
        }
    }

    #[test]
    fn decoder_rejects_corruption_and_oversize() {
        let bytes = sample(Payload::Text("hello".into())).encode().unwrap();
        let mut flipped = bytes.clone();
        flipped[45] ^= 0xFF;
        assert_eq!(Envelope::decode(&flipped), Err(IpcError::CrcMismatch));
        assert_eq!(Envelope::decode(&bytes[..20]), Err(IpcError::TooShort));
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert_eq!(Envelope::decode(&bad_magic), Err(IpcError::BadMagic));
        // Inline cap: media must go by reference, not by copy.
        let big = sample(Payload::Text("x".repeat(MAX_INLINE_PAYLOAD + 1)));
        assert!(matches!(big.encode(), Err(IpcError::PayloadTooLarge(_))));
    }

    #[test]
    fn tokens_cannot_be_forged_expanded_or_replayed_past_expiry() {
        let key = [7u8; 32];
        let token = CapabilityToken::issue(
            &key,
            7,
            &[Permission::Camera],
            100,
            50,
            1,
        );
        token.verify(&key, 120, Some(Permission::Camera)).unwrap();
        // Permission the token does not carry.
        assert_eq!(
            token.verify(&key, 120, Some(Permission::Microphone)),
            Err(TokenError::MissingPermission(Permission::Microphone))
        );
        // Expired.
        assert_eq!(token.verify(&key, 150, None), Err(TokenError::Expired));
        // Tampered mask (privilege escalation attempt) breaks the MAC.
        let mut forged = token.clone();
        forged.permissions_mask |= Permission::Microphone.mask_bit();
        assert_eq!(
            forged.verify(&key, 120, Some(Permission::Microphone)),
            Err(TokenError::BadSignature)
        );
        // Wrong key.
        assert_eq!(
            token.verify(&[9u8; 32], 120, None),
            Err(TokenError::BadSignature)
        );
    }
}
