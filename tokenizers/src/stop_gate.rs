// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::VecDeque;
use std::ops::Range;

/// The first hidden byte in the original output token tape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisibleStop {
    pub token_idx: usize,
    /// Offset in this token's decoded UTF-8 contribution, before JSON escaping.
    pub byte_offset: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopGateDecision {
    Continue,
    Cut(VisibleStop),
}

/// A control cut short by a stop becomes ordinary text.
#[derive(Debug, PartialEq, Eq)]
pub enum AdmittedPiece {
    Control(u32),
    Text(String),
}

#[derive(Debug, PartialEq, Eq)]
pub struct StopGateStep {
    pub pieces: Vec<AdmittedPiece>,
    /// Newly visible cover in output_ids. A partial token ends the range at
    /// token_idx + 1. At offset zero the range ends at token_idx instead.
    pub token_range: Range<usize>,
    pub decision: StopGateDecision,
}

// KMP keeps one prefix length per stop across token and batch boundaries.
struct Stop {
    pattern: Vec<u8>,
    fallback: Vec<usize>,
    matched: usize,
}

impl Stop {
    fn new(text: String) -> anyhow::Result<Self> {
        anyhow::ensure!(!text.is_empty(), "empty stop string");
        let mut stop = Self {
            fallback: vec![0; text.len()],
            pattern: text.into_bytes(),
            matched: 0,
        };
        for i in 1..stop.pattern.len() {
            stop.advance(stop.pattern[i]);
            stop.fallback[i] = stop.matched;
        }
        stop.matched = 0;
        Ok(stop)
    }

    fn advance(&mut self, byte: u8) {
        while self.matched > 0 && self.pattern[self.matched] != byte {
            self.matched = self.fallback[self.matched - 1];
        }
        self.matched += usize::from(self.pattern[self.matched] == byte);
    }
}

/// Match stops against stable decoder contributions, including control spellings.
/// Empty contributions still occupy a token position. The first completed
/// stop wins, with the longest match breaking ties.
pub struct StopGate {
    stops: Vec<Stop>,
    pending: VecDeque<(Option<u32>, String)>,
    bytes: usize,
    start_byte: usize,
    released: usize,
    cut: Option<VisibleStop>,
}

impl StopGate {
    pub fn new(stops: impl IntoIterator<Item = impl Into<String>>) -> anyhow::Result<Self> {
        Ok(Self {
            stops: stops
                .into_iter()
                .map(|s| Stop::new(s.into()))
                .collect::<anyhow::Result<_>>()?,
            pending: VecDeque::new(),
            bytes: 0,
            start_byte: 0,
            released: 0,
            cut: None,
        })
    }

    /// Each item contains a control ID (if dedicated) and this token's stable text.
    /// Buffered bytes belong to the token that makes them visible.
    pub fn push(
        &mut self,
        tokens: impl IntoIterator<Item = (Option<u32>, String)>,
    ) -> StopGateStep {
        let start = self.released;
        let mut pieces = Vec::new();
        if self.cut.is_some() {
            return self.step(start, pieces);
        }
        for (control, text) in tokens {
            let mut hit = 0;
            for byte in text.bytes() {
                self.bytes += 1;
                for stop in &mut self.stops {
                    stop.advance(byte);
                    if stop.matched == stop.pattern.len() {
                        hit = hit.max(stop.matched);
                    }
                }
                if hit > 0 {
                    break;
                }
            }
            self.pending.push_back((control, text));
            if hit > 0 {
                let boundary = self.bytes - hit;
                self.release_through(boundary, &mut pieces);
                let offset = boundary - self.start_byte;
                self.cut = Some(VisibleStop {
                    token_idx: self.released,
                    byte_offset: offset,
                });
                if offset > 0 {
                    let (_, mut prefix) = self.pending.pop_front().unwrap();
                    prefix.truncate(offset);
                    pieces.push(AdmittedPiece::Text(prefix));
                    self.released += 1;
                }
                self.pending.clear();
                break;
            }
            let keep = self.stops.iter().map(|s| s.matched).max().unwrap_or(0);
            self.release_through(self.bytes - keep, &mut pieces);
        }
        self.step(start, pieces)
    }

    /// Release an unmatched suffix after the host has flushed its decoder.
    pub fn finish(mut self) -> StopGateStep {
        let start = self.released;
        let mut pieces = Vec::new();
        self.release_through(self.bytes, &mut pieces);
        self.step(start, pieces)
    }

    fn step(&self, start: usize, pieces: Vec<AdmittedPiece>) -> StopGateStep {
        StopGateStep {
            pieces,
            token_range: start..self.released,
            decision: self
                .cut
                .map_or(StopGateDecision::Continue, StopGateDecision::Cut),
        }
    }

    fn release_through(&mut self, boundary: usize, pieces: &mut Vec<AdmittedPiece>) {
        while let Some((_, text)) = self.pending.front() {
            if self.start_byte + text.len() > boundary {
                break;
            }
            let (control, text) = self.pending.pop_front().unwrap();
            self.start_byte += text.len();
            self.released += 1;
            if let Some(id) = control {
                pieces.push(AdmittedPiece::Control(id));
            } else if !text.is_empty() {
                pieces.push(AdmittedPiece::Text(text));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ordinary(text: &str) -> (Option<u32>, String) {
        (None, text.into())
    }

    #[test]
    fn offsets_and_holdback_follow_decoded_utf8() {
        let mut gate = StopGate::new(["世界", "界"]).unwrap();
        assert_eq!(gate.push(["é世", ""].map(ordinary)).token_range, 0..0);
        assert_eq!(
            gate.push(["界"].map(ordinary)).decision,
            StopGateDecision::Cut(VisibleStop {
                token_idx: 0,
                byte_offset: 2
            })
        );
        let mut gate = StopGate::new(["ab"]).unwrap();
        assert_eq!(gate.push(["a", "", "a"].map(ordinary)).token_range, 0..2);
        assert_eq!(gate.finish().token_range, 2..3);
        let mut gate = StopGate::new(["ab"]).unwrap();
        assert_eq!(gate.push(["x", "a", "b"].map(ordinary)).token_range, 0..1);
    }
}
