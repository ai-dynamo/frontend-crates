// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded encoded audio decoding. Native mono/stereo streams preserve their
//! sample rate and interleaving. The serving image's FFmpeg covers codecs
//! unavailable through Symphonia and MP4 presentation edits.

use crate::{MmError, Result, buffers, processor::DecodedMedia};
use std::io::Cursor;
use symphonia::core::{
    codecs::{
        CodecParameters,
        audio::{AudioCodecParameters, AudioDecoderOptions, well_known as codecs},
    },
    errors::Error,
    formats::{
        FormatOptions, FormatReader, TrackType,
        probe::Hint,
        well_known::{FORMAT_ID_ADTS, FORMAT_ID_ISOMP4, FORMAT_ID_WAVE},
    },
    io::{MediaSource, MediaSourceStream, ReadOnlySource},
    meta::MetadataOptions,
};

/// Per-item caps. Hosts also enforce whole-request budgets and admission.
#[derive(Clone, Copy, Debug)]
pub struct DecodeLimits {
    pub max_bytes: usize,
    /// Source frames (one sample per channel), before any model truncation.
    pub max_frames: usize,
}

impl Default for DecodeLimits {
    fn default() -> Self {
        Self {
            max_bytes: 32 * 1024 * 1024,
            max_frames: 192_000 * 60,
        }
    }
}

fn failure(context: &str, error: Error) -> MmError {
    match error {
        Error::Unsupported(_) => MmError::unsupported(format!("audio: {context}: {error}")),
        _ => MmError::invalid_input_with_source(format!("audio: {context}"), error),
    }
}

/// PCM whose packets convert to f32 exactly as Symphonia's PCM decoder does.
#[derive(Clone, Copy)]
enum RawPcm {
    S16,
    F32,
}

impl RawPcm {
    fn of(params: &AudioCodecParameters) -> Option<(Self, usize)> {
        let decoded = params.bits_per_sample.unwrap_or(match params.codec {
            codecs::CODEC_ID_PCM_S16LE => 16,
            _ => 32,
        });
        // The decoder shifts samples coded in fewer bits than they decode to.
        if params
            .bits_per_coded_sample
            .is_some_and(|coded| coded != decoded)
        {
            return None;
        }
        match params.codec {
            codecs::CODEC_ID_PCM_S16LE => Some((Self::S16, 2)),
            codecs::CODEC_ID_PCM_F32LE => Some((Self::F32, 4)),
            _ => None,
        }
    }

    fn convert(self, data: &[u8], out: &mut [f32]) {
        match self {
            Self::S16 => {
                for (sample, bytes) in out.iter_mut().zip(data.as_chunks::<2>().0) {
                    *sample = f32::from(i16::from_le_bytes(*bytes)) / 32_768.0;
                }
            }
            Self::F32 => {
                for (sample, bytes) in out.iter_mut().zip(data.as_chunks::<4>().0) {
                    *sample = f32::from_le_bytes(*bytes);
                }
            }
        }
    }
}

fn wav_pcm_frame_bytes(params: &AudioCodecParameters) -> Result<usize> {
    // Use the stored sample width, which can differ from the valid bit count
    // in an extensible WAV (for example, 24 valid bits stored in 32 bits).
    let sample_bytes = match params.codec {
        codecs::CODEC_ID_PCM_U8 | codecs::CODEC_ID_PCM_ALAW | codecs::CODEC_ID_PCM_MULAW => 1,
        codecs::CODEC_ID_PCM_S16LE => 2,
        codecs::CODEC_ID_PCM_S24LE => 3,
        codecs::CODEC_ID_PCM_S32LE | codecs::CODEC_ID_PCM_F32LE => 4,
        codecs::CODEC_ID_PCM_F64LE => 8,
        _ => {
            return Err(MmError::unsupported(
                "audio: unsupported streamed WAV codec",
            ));
        }
    };
    let channels = params
        .channels
        .as_ref()
        .map_or(0, |channels| channels.count());
    if channels == 0 {
        return Err(MmError::invalid_input(
            "audio: streamed WAV has no channels",
        ));
    }
    Ok(sample_bytes * channels)
}

/// Decode general audio, recovering complete PCM frames at the tail of a
/// truncated RIFF WAV. Use [`decode_wav_pcm16`] for strict PCM16 ingestion.
pub fn decode(data: &[u8], limits: &DecodeLimits) -> Result<DecodedMedia> {
    buffers::limit();
    if data.len() > limits.max_bytes {
        return Err(MmError::limit_exceeded(
            "audio: encoded byte limit exceeded",
        ));
    }
    let recovered = recover_wav_tail(data);
    let input = recovered.as_deref().unwrap_or(data);
    let probed = probe(input, limits);
    // vLLM decodes the default audio track and SGLang the first one.
    if let Ok(format) = &probed
        && (format.tracks().iter())
            .filter(|t| matches!(t.codec_params, Some(CodecParameters::Audio(_))))
            .count()
            > 1
    {
        return Err(MmError::unsupported("audio: more than one audio track"));
    }
    // A leading ID3 tag or another MP4 box hides the magic that host_demuxer reads.
    let format = probed
        .as_ref()
        .ok()
        .map(|format| format.format_info().format);
    let host = if format == Some(FORMAT_ID_ADTS) {
        Some("aac")
    } else if format == Some(FORMAT_ID_ISOMP4) {
        Some("mov")
    } else {
        host_demuxer(data)
    };
    if host == Some("mov") {
        // Symphonia does not apply MP4 edit lists. Do not silently return the
        // wrong timeline when the host codec is unavailable for edited clips.
        match decode_host(data, limits, "mov") {
            // Native AAC also ignores iTunSMPB gapless data and HE-AAC SBR.
            Err(MmError::Unsupported { .. })
                if !data.windows(4).any(|w| w == b"elst")
                    && !probed.as_ref().is_ok_and(|format| is_aac(format.as_ref())) => {}
            result => return result,
        }
    }
    if host == Some("aac") {
        // Symphonia decodes HE-AAC without SBR, at half the sample rate.
        return decode_host(data, limits, "aac");
    }
    match probed.and_then(|format| decode_inner(format, input, limits, false)) {
        Err(MmError::Unsupported { .. }) if host.is_some() => {
            decode_host(input, limits, host.expect("matched host demuxer"))
        }
        // Some valid WebM streams trigger a native EOF instead of Unsupported.
        // The host still rejects malformed packets (-xerror).
        Err(MmError::InvalidInput { .. }) if host == Some("matroska") => {
            decode_host(input, limits, host.expect("matched host demuxer"))
        }
        result => result,
    }
}

fn is_aac(format: &(dyn FormatReader + '_)) -> bool {
    (format.default_track(TrackType::Audio))
        .and_then(|track| track.codec_params.as_ref()?.audio())
        .is_some_and(|params| params.codec == codecs::CODEC_ID_AAC)
}

fn host_demuxer(data: &[u8]) -> Option<&'static str> {
    if is_mp4(data) {
        Some("mov")
    } else if data.starts_with(b"OggS") {
        Some("ogg")
    } else if data.starts_with(b"\x1a\x45\xdf\xa3") {
        Some("matroska")
    } else if data.starts_with(b"RIFF") && data.get(8..12) == Some(b"WAVE") {
        Some("wav")
    } else if data.starts_with(b"\x30\x26\xb2\x75\x8e\x66\xcf\x11") {
        Some("asf")
    } else if data.starts_with(b"\x0b\x77") {
        Some("ac3")
    } else if data.starts_with(b"FORM") && matches!(data.get(8..12), Some(b"AIFF" | b"AIFC")) {
        Some("aiff")
    } else if matches!(data, [0xff, flags, ..] if flags & 0xf6 == 0xf0) {
        Some("aac")
    } else {
        None
    }
}

/// An MP4 can open with top-level padding boxes (`free`, `skip`, `wide`) before `ftyp`.
fn is_mp4(data: &[u8]) -> bool {
    let mut rest = data;
    loop {
        match rest.get(4..8) {
            Some(b"ftyp") => return true,
            Some(b"free" | b"skip" | b"wide") => {}
            _ => return false,
        }
        // Size 1 puts a 64-bit size after the type; size 0 runs to the end.
        let (size, header) = match u32::from_be_bytes(rest[..4].try_into().unwrap()) {
            1 => match rest.get(8..16) {
                Some(large) => (u64::from_be_bytes(large.try_into().unwrap()), 16),
                None => return false,
            },
            size => (u64::from(size), 8),
        };
        let next = usize::try_from(size)
            .ok()
            .filter(|&size| size >= header)
            .and_then(|size| rest.get(size..));
        let Some(next) = next else {
            return false;
        };
        rest = next;
    }
}

fn decode_host(data: &[u8], limits: &DecodeLimits, demuxer: &str) -> Result<DecodedMedia> {
    // FFmpeg writes a streamed WAV, so its own header records the native rate.
    // Keep the source channels: decode_inner refuses more than 2, and FFmpeg
    // mixes stereo to mono at 0.7071, not the 0.5 of to_mono. The WAV muxer
    // takes one stream, so "0:a" fails on a second audio track.
    let max = limits.max_frames.saturating_mul(8).saturating_add(4096);
    let wav = crate::host_codec::run(
        false,
        demuxer,
        data,
        max,
        &[
            "-map",
            "0:a",
            "-vn",
            "-sn",
            "-dn",
            "-map_metadata",
            "-1",
            "-c:a",
            "pcm_f32le",
            "-f",
            "wav",
            "pipe:1",
        ],
    )?;
    let limits = DecodeLimits {
        max_bytes: max,
        ..*limits
    };
    decode_inner(probe(&wav, &limits)?, &wav, &limits, false)
}

/// Adjust a known-length PCM data chunk down to the complete frames present.
/// This is intentionally not used by the strict transport entry point.
fn recover_wav_tail(data: &[u8]) -> Option<Vec<u8>> {
    if !data.starts_with(b"RIFF") || data.get(8..12)? != b"WAVE" {
        return None;
    }
    let mut at = 12usize;
    let mut alignment = 0;
    while let Some(header) = data.get(at..at.checked_add(8)?) {
        let size = u32::from_le_bytes(header[4..8].try_into().ok()?);
        let payload = at + 8;
        match &header[..4] {
            b"fmt " if size >= 16 => {
                let format = u16::from_le_bytes(data.get(payload..payload + 2)?.try_into().ok()?);
                if !matches!(format, 1 | 3 | 0xfffe) {
                    return None;
                }
                alignment = usize::from(u16::from_le_bytes(
                    data.get(payload + 12..payload + 14)?.try_into().ok()?,
                ));
            }
            b"data"
                if alignment != 0 && size != u32::MAX && (size as usize) > data.len() - payload =>
            {
                let present = (data.len() - payload) / alignment * alignment;
                if present == 0 {
                    return None;
                }
                let mut wav = data[..payload + present].to_vec();
                if !present.is_multiple_of(2) {
                    wav.push(0);
                }
                let riff = u32::try_from(wav.len() - 8).ok()?;
                wav[4..8].copy_from_slice(&riff.to_le_bytes());
                wav[at + 4..payload].copy_from_slice(&(present as u32).to_le_bytes());
                return Some(wav);
            }
            _ => {}
        }
        at = payload
            .checked_add(size as usize)?
            .checked_add(size as usize % 2)?;
    }
    None
}

/// Limit the same decoder to WAV carrying signed 16-bit PCM.
pub fn decode_wav_pcm16(data: &[u8], limits: &DecodeLimits) -> Result<DecodedMedia> {
    buffers::limit();
    decode_inner(probe(data, limits)?, data, limits, true)
}

fn probe<'a>(data: &'a [u8], limits: &DecodeLimits) -> Result<Box<dyn FormatReader + 'a>> {
    if data.len() > limits.max_bytes {
        return Err(MmError::limit_exceeded(
            "audio: encoded byte limit exceeded",
        ));
    }
    if data.is_empty() {
        return Err(MmError::invalid_input("audio: empty encoded input"));
    }
    // Decode sequentially. For a seekable MP3 without Xing/VBRI, Symphonia
    // estimates the frame count from the bitrate and uses it to trim output.
    // A read-only source skips that estimate but still honors gapless tags.
    let source: Box<dyn MediaSource> = if host_demuxer(data) == Some("mov") {
        Box::new(Cursor::new(data))
    } else {
        Box::new(ReadOnlySource::new(data))
    };
    let stream = MediaSourceStream::new(source, Default::default());
    symphonia::default::get_probe()
        .probe(
            &Hint::new(),
            stream,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|e| failure("cannot probe container", e))
}

fn decode_inner(
    mut format: Box<dyn FormatReader + '_>,
    data: &[u8],
    limits: &DecodeLimits,
    wav_pcm16: bool,
) -> Result<DecodedMedia> {
    let is_wav = format.format_info().format == FORMAT_ID_WAVE;
    let track = format
        .default_track(TrackType::Audio)
        .ok_or_else(|| MmError::unsupported("audio: container has no default audio track"))?;
    let track_id = track.id;
    let declared_frames = track.num_frames;
    if declared_frames.is_some_and(|n| n > limits.max_frames as u64) {
        return Err(MmError::limit_exceeded(
            "audio: declared frame limit exceeded",
        ));
    }
    let params = track
        .codec_params
        .as_ref()
        .and_then(|p| p.audio())
        .ok_or_else(|| MmError::unsupported("audio: missing codec parameters"))?;
    if wav_pcm16 && (!is_wav || params.codec != codecs::CODEC_ID_PCM_S16LE) {
        return Err(MmError::invalid_input("audio: expected PCM16 WAV"));
    }
    let streamed_wav_frame_bytes = if is_wav && declared_frames.is_none() {
        Some(wav_pcm_frame_bytes(params)?)
    } else {
        None
    };
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(params, &AudioDecoderOptions::default())
        .map_err(|e| failure("unsupported audio codec", e))?;
    let raw = RawPcm::of(params).map(|(raw, sample_bytes)| {
        let spec = decoder.last_decoded().spec().clone();
        let channels = spec.channels().count();
        (raw, sample_bytes, spec.rate(), channels)
    });
    // A kept buffer holds a previous call's samples past `filled`; packets overwrite them.
    let mut samples = Vec::<f32>::new();
    let mut filled = 0usize;
    let mut spec = None;
    loop {
        let packet = match format.next_packet() {
            Ok(Some(packet)) => packet,
            Ok(None) => break,
            // A WAV written to a pipe has no data length. The WAV reader
            // returns its last short packet before reporting EOF.
            Err(Error::IoError(e))
                if streamed_wav_frame_bytes.is_some()
                    && e.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(e) => return Err(failure("invalid packet", e)),
        };
        if packet.track_id != track_id {
            continue;
        }
        if streamed_wav_frame_bytes.is_some_and(|size| !packet.data.len().is_multiple_of(size)) {
            return Err(MmError::invalid_input(
                "audio: streamed WAV contains an incomplete PCM frame",
            ));
        }
        let fast = raw.filter(|&(_, sample_bytes, _, channels)| {
            packet.data.len().is_multiple_of(sample_bytes * channels)
        });
        let (rate, channels, count, decoded) = match fast {
            Some((_, sample_bytes, rate, channels)) => {
                (rate, channels, packet.data.len() / sample_bytes, None)
            }
            None => {
                let decoded = decoder
                    .decode(&packet)
                    .map_err(|e| failure("cannot decode packet", e))?;
                let spec = decoded.spec();
                let (rate, channels) = (spec.rate(), spec.channels().count());
                (rate, channels, decoded.samples_interleaved(), Some(decoded))
            }
        };
        if rate == 0 || channels == 0 {
            return Err(MmError::invalid_input("audio: invalid stream geometry"));
        }
        if channels > 2 {
            return Err(MmError::unsupported(
                "audio: only mono and stereo streams are supported",
            ));
        }
        if let Some(previous) = spec
            && previous != (rate, channels as u16)
        {
            return Err(MmError::unsupported(
                "audio: stream geometry changes between packets",
            ));
        }
        spec = Some((rate, channels as u16));
        let total = filled
            .checked_add(count)
            .ok_or_else(|| MmError::limit_exceeded("audio: sample count overflow"))?;
        if total / channels > limits.max_frames {
            // The error text needs heap that the samples can fill.
            drop(samples);
            return Err(MmError::limit_exceeded(
                "audio: decoded frame limit exceeded",
            ));
        }
        let start = filled;
        let additional = if start == 0 {
            // A container can overstate its duration. Cap the initial reservation
            // at one f32 per encoded byte, then grow with actual decoded packets.
            let declared = declared_frames.map_or(0, |n| (n as usize).saturating_mul(channels));
            total.max(declared.min(data.len()))
        } else {
            total - start
        };
        if additional > samples.capacity() - start {
            // Take each buffer from the pool, so that `recycle_decoded_media` can keep it.
            let grown = match samples.capacity() {
                0 => buffers::try_kept(additional).map(|kept| samples = kept),
                capacity => buffers::try_grow(&mut samples, (start + additional).max(2 * capacity)),
            };
            grown.map_err(|_| MmError::allocation_failed("audio: cannot allocate PCM"))?;
        }
        if samples.len() < total {
            samples.resize(total, 0.0);
        }
        match (decoded, fast) {
            (Some(decoded), _) => decoded.copy_to_slice_interleaved(&mut samples[start..total]),
            (None, Some((raw, ..))) => raw.convert(&packet.data, &mut samples[start..total]),
            (None, None) => unreachable!("a packet without the raw path is decoded"),
        }
        filled = total;
    }
    samples.truncate(filled);
    let (sample_rate, channels) =
        spec.ok_or_else(|| MmError::invalid_input("audio: no decoded samples"))?;
    // PCM16 decoding converts integers to finite f32. Every packet above
    // already passed rate/channel checks and yielded complete interleaved frames.
    if !wav_pcm16 || samples.is_empty() {
        super::validate_pcm(&samples, sample_rate, channels)?;
    }
    if declared_frames.is_some_and(|n| n != (samples.len() / usize::from(channels)) as u64) {
        return Err(MmError::invalid_input(
            "audio: decoded length does not match container frame count",
        ));
    }
    Ok(DecodedMedia::Audio {
        samples,
        sample_rate,
        channels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wav(data: &[u8], channels: u16, format: u16, bits: u16) -> Vec<u8> {
        let mut out = b"RIFF".to_vec();
        out.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt \x10\x00\x00\x00");
        out.extend_from_slice(&format.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&16000u32.to_le_bytes());
        let block = channels * (bits / 8);
        out.extend_from_slice(&(16000 * u32::from(block)).to_le_bytes());
        out.extend_from_slice(&block.to_le_bytes());
        out.extend_from_slice(&bits.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
        out
    }

    fn streamed_wav(data: &[u8], channels: u16, format: u16, bits: u16) -> Vec<u8> {
        let mut out = wav(data, channels, format, bits);
        out[4..8].fill(0xff);
        out[40..44].fill(0xff);
        out
    }

    #[test]
    fn streamed_wav_preserves_every_frame_and_applies_the_limit() {
        let frames = 93_680;
        let pcm = (0..frames * 2).map(|i| (i % 30063) as i16);
        let data = pcm.clone().flat_map(i16::to_le_bytes).collect::<Vec<_>>();
        let wav = streamed_wav(&data, 2, 1, 16);
        let limits = DecodeLimits {
            max_frames: frames,
            ..DecodeLimits::default()
        };
        let DecodedMedia::Audio {
            samples,
            sample_rate,
            channels,
        } = decode(&wav, &limits).unwrap()
        else {
            panic!()
        };
        assert_eq!(
            (samples.len(), sample_rate, channels),
            (frames * 2, 16000, 2)
        );
        assert!(samples.into_iter().eq(pcm.map(|v| f32::from(v) / 32768.)));
        assert!(matches!(
            decode(
                &wav,
                &DecodeLimits {
                    max_frames: frames - 1,
                    ..limits
                }
            ),
            Err(MmError::LimitExceeded { .. })
        ));
    }

    #[test]
    fn streamed_wav_rejects_incomplete_frames() {
        let limits = DecodeLimits::default();
        let pcm = streamed_wav(&[0; 12], 2, 1, 16);
        let float = streamed_wav(&[0; 12], 1, 3, 32);
        assert!(decode(&float, &limits).is_ok());
        for wav in [pcm, float] {
            assert!(matches!(
                decode(&wav[..wav.len() - 1], &limits),
                Err(MmError::InvalidInput { .. })
            ));
        }
    }

    #[test]
    fn wav_s16_and_f32_match_owned_pcm() {
        let pcm = [0i16, 16384, -16384, -32768, 32767, 0];
        let raw = pcm
            .into_iter()
            .flat_map(i16::to_le_bytes)
            .collect::<Vec<_>>();
        let DecodedMedia::Audio {
            samples,
            sample_rate,
            channels,
        } = decode(&wav(&raw, 2, 1, 16), &DecodeLimits::default()).unwrap()
        else {
            panic!()
        };
        assert_eq!(sample_rate, 16000);
        assert_eq!(channels, 2);
        let expected = pcm.map(|s| f32::from(s) / 32768.);
        assert_eq!(samples, expected);
        let floats = expected
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();
        let DecodedMedia::Audio { samples, .. } =
            decode(&wav(&floats, 2, 3, 32), &DecodeLimits::default()).unwrap()
        else {
            panic!()
        };
        assert_eq!(samples, expected);
    }

    #[test]
    fn raw_pcm_matches_the_symphonia_decoder_bit_for_bit() {
        let pcm16 = (i16::MIN..=i16::MAX)
            .flat_map(i16::to_le_bytes)
            .collect::<Vec<_>>();
        let pcm32 = [
            0,
            0x8000_0000,
            1,
            0x7f80_0000,
            0xff80_0000,
            0x7fc0_0001,
            0x3fc0_0000,
        ]
        .into_iter()
        .flat_map(|bits: u32| f32::from_bits(bits).to_le_bytes())
        .collect::<Vec<_>>();
        for wav in [wav(&pcm16, 2, 1, 16), wav(&pcm32, 1, 3, 32)] {
            let stream = MediaSourceStream::new(
                Box::new(ReadOnlySource::new(wav.as_slice())),
                Default::default(),
            );
            let mut format = symphonia::default::get_probe()
                .probe(
                    &Hint::new(),
                    stream,
                    FormatOptions::default(),
                    MetadataOptions::default(),
                )
                .unwrap();
            let params = format
                .default_track(TrackType::Audio)
                .unwrap()
                .codec_params
                .clone();
            let params = params.as_ref().and_then(|p| p.audio()).unwrap();
            let (raw, _) = RawPcm::of(params).unwrap();
            let mut decoder = symphonia::default::get_codecs()
                .make_audio_decoder(params, &AudioDecoderOptions::default())
                .unwrap();
            let mut packets = 0;
            while let Some(packet) = format.next_packet().unwrap() {
                let decoded = decoder.decode(&packet).unwrap();
                let mut expected = vec![0.0f32; decoded.samples_interleaved()];
                decoded.copy_to_slice_interleaved(&mut expected);
                let mut actual = vec![1.0f32; expected.len()];
                raw.convert(&packet.data, &mut actual);
                assert!(
                    actual
                        .iter()
                        .map(|s| s.to_bits())
                        .eq(expected.iter().map(|s| s.to_bits()))
                );
                packets += 1;
            }
            assert!(packets > 0);
        }
    }

    #[test]
    fn encoded_decode_rejects_malformed_and_oversized_input() {
        let data = wav(&[0; 200], 1, 1, 16);
        assert!(matches!(
            decode(
                &data,
                &DecodeLimits {
                    max_bytes: 10,
                    max_frames: 100
                }
            ),
            Err(MmError::LimitExceeded { .. })
        ));
        assert!(matches!(
            decode(
                &data,
                &DecodeLimits {
                    max_bytes: 1000,
                    max_frames: 99
                }
            ),
            Err(MmError::LimitExceeded { .. })
        ));
        let partial = &data[..data.len() - 1];
        let DecodedMedia::Audio { samples, .. } =
            decode(partial, &DecodeLimits::default()).unwrap()
        else {
            panic!()
        };
        assert_eq!(samples.len(), 99);
        assert!(decode_wav_pcm16(partial, &DecodeLimits::default()).is_err());
        // Keep both header sizes consistent so the decoder reads packets before
        // it encounters the truncated payload.
        let mut overstated = wav(&[0; 16_384], 1, 1, 16);
        let declared_bytes = 4_000_000_u32;
        overstated[4..8].copy_from_slice(&(36 + declared_bytes).to_le_bytes());
        overstated[40..44].copy_from_slice(&declared_bytes.to_le_bytes());
        assert!(matches!(
            decode_wav_pcm16(&overstated, &DecodeLimits::default()),
            Err(MmError::InvalidInput { message, .. }) if message == "audio: invalid packet"
        ));
        assert!(decode_wav_pcm16(&wav(&[], 1, 1, 16), &DecodeLimits::default()).is_err());
        assert!(decode(b"not audio", &DecodeLimits::default()).is_err());
        assert!(decode(&[], &DecodeLimits::default()).is_err());
        let nan = wav(&f32::NAN.to_le_bytes(), 1, 3, 32);
        assert!(decode(&nan, &DecodeLimits::default()).is_err());
    }

    #[test]
    fn mp4_is_found_after_any_padding_boxes() {
        let box_of = |size: u32, kind: &[u8]| [&size.to_be_bytes(), kind].concat();
        let ftyp = box_of(16, b"ftypM4A \0\0\0\0");
        let large_free = [
            &1u32.to_be_bytes(),
            b"free".as_slice(),
            &16u64.to_be_bytes(),
        ]
        .concat();
        for (data, expected) in [
            ([box_of(8, b"free").repeat(4), ftyp.clone()].concat(), true),
            (
                [box_of(8, b"skip"), large_free.clone(), ftyp.clone()].concat(),
                true,
            ),
            ([box_of(8, b"moov"), ftyp.clone()].concat(), false),
            ([box_of(0, b"free"), ftyp.clone()].concat(), false),
            ([box_of(4, b"free"), ftyp.clone()].concat(), false),
            (
                [&1u32.to_be_bytes(), b"free".as_slice(), &8u64.to_be_bytes()].concat(),
                false,
            ),
            (b"\xff\xff\xff\xfffree".to_vec(), false),
        ] {
            assert_eq!(is_mp4(&data), expected, "{data:?}");
        }
    }

    #[test]
    fn more_than_two_channels_stay_refused() {
        let pcm = [2500i16, 5000, 7500, 10000, 12500, 15000]
            .repeat(1600)
            .into_iter()
            .flat_map(i16::to_le_bytes)
            .collect::<Vec<_>>();
        assert!(matches!(
            decode(&wav(&pcm, 6, 1, 16), &DecodeLimits::default()),
            Err(MmError::Unsupported { .. })
        ));
    }

    #[test]
    fn host_stereo_mixes_to_mono_as_the_native_path_does() {
        if !std::path::Path::new("/usr/bin/ffmpeg").is_file()
            && std::env::var_os("DMM_REQUIRE_HOST_CODECS").is_none()
        {
            return;
        }
        let pcm = [0.5f32, 0.25]
            .repeat(1600)
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();
        let DecodedMedia::Audio {
            samples,
            sample_rate,
            channels,
        } = decode_host(&wav(&pcm, 2, 3, 32), &DecodeLimits::default(), "wav").unwrap()
        else {
            panic!()
        };
        assert_eq!((sample_rate, channels), (16000, 2));
        assert_eq!(
            super::super::to_mono(&samples, sample_rate, channels).unwrap(),
            [0.375; 1600]
        );
    }
}
