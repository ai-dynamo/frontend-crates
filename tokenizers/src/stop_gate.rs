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

#[derive(Debug, PartialEq, Eq)]
pub struct StopGateStep {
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

/// Scan stable decoder contributions before passing released IDs to a parser.
/// Empty contributions still occupy a token position. The first completed
/// stop wins, with the longest match breaking ties.
pub struct StopGate {
    stops: Vec<Stop>,
    ends: VecDeque<usize>,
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
            ends: VecDeque::new(),
            bytes: 0,
            start_byte: 0,
            released: 0,
            cut: None,
        })
    }

    pub fn push(&mut self, tokens: impl IntoIterator<Item = impl AsRef<str>>) -> StopGateStep {
        let start = self.released;
        if self.cut.is_some() {
            return self.step(start);
        }
        for token in tokens {
            let text = token.as_ref();
            self.ends.push_back(self.bytes + text.len());
            for byte in text.bytes() {
                self.bytes += 1;
                let mut hit = 0;
                for stop in &mut self.stops {
                    stop.advance(byte);
                    if stop.matched == stop.pattern.len() {
                        hit = hit.max(stop.matched);
                    }
                }
                if hit > 0 {
                    let boundary = self.bytes - hit;
                    self.release_through(boundary);
                    let offset = boundary - self.start_byte;
                    self.cut = Some(VisibleStop {
                        token_idx: self.released,
                        byte_offset: offset,
                    });
                    self.released += usize::from(offset > 0);
                    self.ends.clear();
                    return self.step(start);
                }
            }
            let keep = self.stops.iter().map(|s| s.matched).max().unwrap_or(0);
            self.release_through(self.bytes - keep);
        }
        self.step(start)
    }

    /// Release an unmatched suffix at EOF.
    pub fn finish(mut self) -> StopGateStep {
        let start = self.released;
        self.released += self.ends.len();
        self.step(start)
    }

    fn step(&self, start: usize) -> StopGateStep {
        StopGateStep {
            token_range: start..self.released,
            decision: self
                .cut
                .map_or(StopGateDecision::Continue, StopGateDecision::Cut),
        }
    }

    fn release_through(&mut self, boundary: usize) {
        while self.ends.front().is_some_and(|&end| end <= boundary) {
            self.start_byte = self.ends.pop_front().unwrap();
            self.released += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mid_token_stop_with_trailing_close() {
        let mut gate = StopGate::new(["\n\n"]).unwrap();
        assert_eq!(
            gate.push(["echo hi", "!\n"]),
            StopGateStep {
                token_range: 0..1,
                decision: StopGateDecision::Continue,
            }
        );
        assert_eq!(
            gate.push(["\nmore", "<|close|>"]),
            StopGateStep {
                token_range: 1..2,
                decision: StopGateDecision::Cut(VisibleStop {
                    token_idx: 1,
                    byte_offset: 1
                }),
            }
        );
        assert!(gate.finish().token_range.is_empty());
    }

    #[test]
    fn offsets_and_holdback_follow_decoded_utf8() {
        let mut gate = StopGate::new(["世界", "界"]).unwrap();
        assert_eq!(gate.push(["é世", ""]).token_range, 0..0);
        assert_eq!(
            gate.push(["界"]).decision,
            StopGateDecision::Cut(VisibleStop {
                token_idx: 0,
                byte_offset: 2
            })
        );
        let mut gate = StopGate::new(["ab"]).unwrap();
        assert_eq!(gate.push(["a", "", "a"]).token_range, 0..2);
        assert_eq!(gate.finish().token_range, 2..3);
        let mut gate = StopGate::new(["ab"]).unwrap();
        assert_eq!(gate.push(["x", "a", "b"]).token_range, 0..1);
    }
}
