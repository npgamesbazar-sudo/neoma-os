//! Audio primitives for Phase 19B: mono PCM buffers, WAV I/O, resampling.
//!
//! Everything downstream (VAD, denoise, AEC, MFCC, ASR) works on
//! `PcmBuffer` at 16 kHz mono — the rate Whisper-class models expect.
//! WAV parsing supports PCM16 / PCM8 / float32, any channel count
//! (downmixed), because real recordings arrive in all of those.

#[derive(Debug, Clone, PartialEq)]
pub struct PcmBuffer {
    pub sample_rate: u32,
    /// Mono samples in [-1.0, 1.0].
    pub samples: Vec<f32>,
}

impl PcmBuffer {
    pub fn new(sample_rate: u32, samples: Vec<f32>) -> Self {
        Self { sample_rate, samples }
    }

    pub fn duration_ms(&self) -> u64 {
        if self.sample_rate == 0 {
            return 0;
        }
        (self.samples.len() as u64 * 1000) / self.sample_rate as u64
    }

    pub fn rms(&self) -> f32 {
        if self.samples.is_empty() {
            return 0.0;
        }
        let mean_sq =
            self.samples.iter().map(|s| s * s).sum::<f32>() / self.samples.len() as f32;
        mean_sq.sqrt()
    }

    pub fn slice_ms(&self, start_ms: u64, end_ms: u64) -> PcmBuffer {
        let start = ((start_ms * self.sample_rate as u64) / 1000) as usize;
        let end = ((end_ms * self.sample_rate as u64) / 1000) as usize;
        let start = start.min(self.samples.len());
        let end = end.min(self.samples.len()).max(start);
        PcmBuffer::new(self.sample_rate, self.samples[start..end].to_vec())
    }

    /// Resample with a box anti-alias pre-filter when downsampling and
    /// linear interpolation otherwise. Not studio-grade, but correct in
    /// duration and pitch, and dependency-free; ASR front-ends are
    /// robust to this class of resampler.
    pub fn resample(&self, target_rate: u32) -> PcmBuffer {
        if target_rate == self.sample_rate || self.samples.is_empty() {
            return PcmBuffer::new(target_rate, self.samples.clone());
        }
        let ratio = self.sample_rate as f64 / target_rate as f64;
        let out_len = (self.samples.len() as f64 / ratio) as usize;
        let mut out = Vec::with_capacity(out_len);
        // Anti-alias: average over the input span each output covers
        // when downsampling; plain interpolation when upsampling.
        let span = if ratio > 1.0 { ratio } else { 1.0 };
        for i in 0..out_len {
            let center = i as f64 * ratio;
            let lo = (center - span / 2.0).max(0.0) as usize;
            let hi = ((center + span / 2.0) as usize).min(self.samples.len() - 1);
            if hi <= lo {
                let idx = (center as usize).min(self.samples.len() - 1);
                out.push(self.samples[idx]);
            } else {
                let sum: f32 = self.samples[lo..=hi].iter().sum();
                out.push(sum / (hi - lo + 1) as f32);
            }
        }
        PcmBuffer::new(target_rate, out)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WavError {
    TooShort,
    NotRiff,
    MissingFmt,
    MissingData,
    UnsupportedFormat(u16),
    UnsupportedBits(u16),
    Truncated,
}

impl core::fmt::Display for WavError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "wav error: {self:?}")
    }
}
impl std::error::Error for WavError {}

pub fn read_wav(bytes: &[u8]) -> Result<PcmBuffer, WavError> {
    if bytes.len() < 44 {
        return Err(WavError::TooShort);
    }
    if &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(WavError::NotRiff);
    }
    let mut fmt: Option<(u16, u16, u32, u16)> = None; // format, channels, rate, bits
    let mut data: Option<&[u8]> = None;
    let mut pos = 12usize;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let start = pos + 8;
        let end = start.saturating_add(size).min(bytes.len());
        match id {
            b"fmt " => {
                if end - start < 16 {
                    return Err(WavError::Truncated);
                }
                let format = u16::from_le_bytes(bytes[start..start + 2].try_into().unwrap());
                let channels =
                    u16::from_le_bytes(bytes[start + 2..start + 4].try_into().unwrap());
                let rate = u32::from_le_bytes(bytes[start + 4..start + 8].try_into().unwrap());
                let bits =
                    u16::from_le_bytes(bytes[start + 14..start + 16].try_into().unwrap());
                fmt = Some((format, channels, rate, bits));
            }
            b"data" => data = Some(&bytes[start..end]),
            _ => {}
        }
        // Chunks are word-aligned.
        pos = start + size + (size % 2);
    }
    let (format, channels, rate, bits) = fmt.ok_or(WavError::MissingFmt)?;
    let data = data.ok_or(WavError::MissingData)?;
    if channels == 0 {
        return Err(WavError::UnsupportedFormat(format));
    }
    let ch = channels as usize;
    let mut mono = Vec::new();
    match (format, bits) {
        (1, 16) => {
            let frames = data.len() / (2 * ch);
            mono.reserve(frames);
            for f in 0..frames {
                let mut sum = 0.0f32;
                for c in 0..ch {
                    let off = (f * ch + c) * 2;
                    sum += i16::from_le_bytes(data[off..off + 2].try_into().unwrap()) as f32
                        / 32768.0;
                }
                mono.push(sum / ch as f32);
            }
        }
        (1, 8) => {
            let frames = data.len() / ch;
            mono.reserve(frames);
            for f in 0..frames {
                let mut sum = 0.0f32;
                for c in 0..ch {
                    sum += (data[f * ch + c] as f32 - 128.0) / 128.0;
                }
                mono.push(sum / ch as f32);
            }
        }
        (3, 32) => {
            let frames = data.len() / (4 * ch);
            mono.reserve(frames);
            for f in 0..frames {
                let mut sum = 0.0f32;
                for c in 0..ch {
                    let off = (f * ch + c) * 4;
                    sum += f32::from_le_bytes(data[off..off + 4].try_into().unwrap());
                }
                mono.push((sum / ch as f32).clamp(-1.0, 1.0));
            }
        }
        (1, b) | (3, b) => return Err(WavError::UnsupportedBits(b)),
        (f, _) => return Err(WavError::UnsupportedFormat(f)),
    }
    Ok(PcmBuffer::new(rate, mono))
}

/// 16-bit PCM mono WAV — the interchange format with the ASR sidecar.
pub fn write_wav(pcm: &PcmBuffer) -> Vec<u8> {
    let data_len = (pcm.samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&pcm.sample_rate.to_le_bytes());
    out.extend_from_slice(&(pcm.sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for s in &pcm.samples {
        let v = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(rate: u32, freq: f32, secs: f32, amp: f32) -> PcmBuffer {
        let n = (rate as f32 * secs) as usize;
        PcmBuffer::new(
            rate,
            (0..n)
                .map(|i| amp * (2.0 * core::f32::consts::PI * freq * i as f32 / rate as f32).sin())
                .collect(),
        )
    }

    #[test]
    fn wav_roundtrip_preserves_signal() {
        let pcm = sine(16000, 440.0, 0.5, 0.5);
        let back = read_wav(&write_wav(&pcm)).unwrap();
        assert_eq!(back.sample_rate, 16000);
        assert_eq!(back.samples.len(), pcm.samples.len());
        let max_err = pcm
            .samples
            .iter()
            .zip(&back.samples)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 0.001, "quantization error only: {max_err}");
        assert!(read_wav(b"not a wav file at all, honestly......").is_err());
    }

    #[test]
    fn resample_preserves_duration_and_pitch_energy() {
        let pcm = sine(48000, 440.0, 1.0, 0.5);
        let down = pcm.resample(16000);
        assert_eq!(down.samples.len(), 16000);
        assert!((down.rms() - pcm.rms()).abs() < 0.05);
        let up = down.resample(48000);
        assert_eq!(up.samples.len(), 48000);
    }
}
