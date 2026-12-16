// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::tool_calling::scan::{JsonBodyState, ReasoningSpec, reasoning_opener_len};

/// How the guided path locates a family's reasoning channel.
///
/// Guided decoding constrains the TOOL payload to bare JSON and leaves the
/// reasoning channel UNCONSTRAINED, so the thought still arrives in the family's
/// own grammar and has to be recognised before the remainder can be read as JSON.
/// The drain asks that grammar exactly four questions — where a thought opens,
/// where it closes, what to hold back at a chunk boundary, and which literal
/// markers compete with tool syntax for a terminator — and there are two shapes
/// that answer them.
///
/// This is ONE type rather than a [`ReasoningSpec`] threaded through every site
/// plus a second path bolted on for families that have no marker pair. A guided
/// stream that consulted the pair at three sites and a header at a fourth is the
/// same class of defect the grammar's own `control_markers` set was consolidated
/// to prevent: four uses of "the reasoning markers" that can drift apart.
#[derive(Clone, Copy)]
pub(crate) enum GuidedReasoning {
    /// A literal marker PAIR — `<think>` … `</think>`, or gemma4's
    /// `<|channel>thought\n` … `<channel|>`. The opener is a fixed string, so
    /// `str::find` locates it and the only variable part is the optional role
    /// label the tokenizer writes immediately after it.
    Pair(ReasoningSpec),
    /// A channel routed by a DYNAMIC header, where no fixed opener string exists.
    /// Muse Glimmer is the case that forced this: a thought opens with
    /// `<|start|>assistant to=self<|message|>` whose role word is optional, whose
    /// spacing varies, and which shares every literal byte except the recipient
    /// with the content and tool channels. Matching a fixed string here would miss
    /// the bare-header form the family already accepts and would read a `to=user`
    /// content header as a thought.
    Channel(GuidedChannel),
}

/// What the guided reader knows about the channel run so far.
///
/// Passed to every header hook because header resolution is not a pure function of
/// the bytes: a family may resolve an UNFRAMED header at turn start and refuse the
/// identical bytes later, once the turn has been routed and they are something the
/// model merely quoted. A stateless hook cannot tell those apart, and reading the
/// quoted form as a real channel switch split a visible answer into an answer plus a
/// thought.
#[derive(Clone, Copy)]
pub(crate) struct GuidedChannelState {
    pub(crate) scope: GuidedTurnScope,
    pub(crate) content_routed: bool,
    pub(crate) content_json: JsonBodyState,
}

/// Where the turn stands, for families whose header resolution depends on it.
///
/// A single boolean cannot carry this: "has the turn been routed" and "which channel
/// is open" are INDEPENDENT, and collapsing them broke both directions at once. With
/// one flag, a guided payload that routed the turn left it permissive, so a bare
/// header quoted after the call was promoted; and consuming the turn's opening
/// reasoning header closed it, so a real bare tool header inside the thought — the
/// missing-terminator recovery boundary the native scan honours — was demoted and its
/// recipient words leaked into the reasoning.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GuidedTurnScope {
    /// Nothing has routed the turn yet, so a header may resolve without its framing:
    /// the prompt consumed the turn's opening framing and the model continues from
    /// there.
    Unrouted,
    /// A thought is open. A bare header here ENDS it — the recovery boundary — rather
    /// than being something the model quoted.
    InReasoning,
    /// Visible content or a tool payload has already routed this turn, so bare-looking
    /// headers from here on are words.
    Routed,
    /// The prompt already opened visible response content. A guided JSON payload may
    /// still arrive, but Harmony-looking text in the response is literal prose.
    ResponsePrefill,
}

impl GuidedTurnScope {
    /// Whether a header may resolve without its framing marker in this scope.
    ///
    /// The guided reader's only translation of scope into the bool the shared
    /// [`crate::tool_calling::muse_glimmer::resolve_header_latched`] takes, so the
    /// rule itself still lives in exactly one place, beside the native path.
    pub(crate) fn allows_bare_header(self) -> bool {
        matches!(self, Self::Unrouted | Self::InReasoning)
    }
}

/// The scan hooks a header-routed reasoning channel supplies to the guided path.
#[derive(Clone, Copy)]
pub(crate) struct GuidedChannel {
    /// Earliest reasoning OPENER in the haystack: `(offset, bytes to consume)`.
    /// `flush` marks end of stream, where a still-incomplete header can no longer
    /// grow and must be resolved rather than held.
    pub(crate) find_open:
        fn(haystack: &str, flush: bool, state: GuidedChannelState) -> Option<(usize, usize)>,
    /// Earliest reasoning CLOSER: `(offset, bytes to consume)`. Takes the same
    /// `flush`/state as the header hooks so an envelope family can skip a closer that
    /// sits inside a native tool body (where it is argument data).
    pub(crate) find_close:
        fn(haystack: &str, flush: bool, state: GuidedChannelState) -> Option<(usize, usize)>,
    /// Earliest TURN-END marker, as distinct from a message closer. `None` for a family
    /// whose grammar does not separate the two.
    pub(crate) find_turn_end:
        fn(haystack: &str, flush: bool, state: GuidedChannelState) -> Option<(usize, usize)>,
    /// Earliest header that routes to VISIBLE CONTENT, which ENDS an open thought.
    ///
    /// `None` for a marker-pair family: its thought ends only at its own closer.
    pub(crate) find_transition:
        fn(haystack: &str, flush: bool, state: GuidedChannelState) -> Option<(usize, usize)>,
    /// Earliest framing run that is neither a thought nor a channel switch — under
    /// guided decoding a tool-routed header wraps a payload delivered as JSON — to
    /// be stripped WHOLE.
    ///
    /// A marker-pair family has nothing here: its framing is exactly two literals,
    /// and the grammar's own `control_markers` already strip them. A header-routed
    /// channel does: its framing spans a role word and a recipient whose lengths
    /// the grammar does not bound, so stripping only the literal markers releases
    /// the bytes between them to the user as the model's answer.
    pub(crate) find_stray:
        fn(haystack: &str, flush: bool, state: GuidedChannelState) -> Option<(usize, usize)>,
    /// Earliest run that actually ROUTES the turn, as opposed to control markup that
    /// merely gets stripped. Only this spends the turn's routing scope.
    pub(crate) find_routing:
        fn(haystack: &str, flush: bool, state: GuidedChannelState) -> Option<(usize, usize)>,
    /// Trailing bytes to retain so a header split across a chunk boundary is never
    /// flushed into the payload buffer, where it would break the JSON parse.
    pub(crate) holdback: fn(haystack: &str, state: GuidedChannelState) -> usize,
    /// Remove this family's framing from a run about to be shown to the user.
    ///
    /// A marker-pair family needs nothing here: its framing is two literals the
    /// grammar's `control_markers` already strip positionally. A header-routed
    /// channel does, because a header only PARTLY resolves — `<|start|>wrong-role
    /// to=self<|message|>` yields a valid thought whose prefix is not part of the
    /// header, and that prefix still carries a control marker. Without this the
    /// marker went to the user verbatim while the native path stripped it, so the
    /// same bytes read differently by request mode (`I3`).
    pub(crate) strip_text: fn(text: &str) -> String,
    /// Optional request-local filter for reasoning BODY text.
    ///
    /// Header and control-marker recognition above decides where reasoning starts and
    /// ends. This filter handles family-reserved syntax that may be narrated inside an
    /// otherwise valid thought. It is a factory because filtering is incremental and
    /// each request needs independent chunk-boundary state.
    pub(crate) reasoning_filter: Option<GuidedReasoningFilterFactory>,
    /// Literal marker texts that compete with tool syntax for a terminator, and
    /// whose split prefixes are held back. The dynamic parts of a header cannot
    /// compete for a terminator — only its fixed markers can.
    pub(crate) competitors: &'static [&'static str],
    /// The subset of `competitors` that CLOSES a thought.
    pub(crate) close_markers: &'static [&'static str],
    /// Channel markers that stay literal after a response prefill has routed the
    /// turn to visible content.
    pub(crate) response_literal_markers: &'static [&'static str],
    /// Whether the current suffix is an incomplete multi-token channel header
    /// that must stay intact before generic marker stripping runs.
    pub(crate) header_pending: Option<fn(haystack: &str, flush: bool) -> bool>,
    /// Whether this channel's framing is a positional-token ENVELOPE.
    ///
    /// Two consequences, both mirroring the native envelope drain. A header owns
    /// every byte from its first one until it resolves: the run `holdback` names is
    /// unresolved, and no fixed marker inside it may be consumed first (the
    /// terminator of a header that will never complete, a closer inside a tool body).
    /// And a message body is cut only by its own terminators and a framed `start`, so
    /// inside an open thought only `close_markers` are structural while every other
    /// competitor is the thought's text.
    ///
    /// `false` for the header-routed families whose narrated tool markup inside a
    /// thought IS stripped, and whose `holdback` marks a marker-aligned safe prefix
    /// (the run it names begins AT a complete marker that must still be consumed).
    pub(crate) envelope_owned: bool,
}

/// Stateful family-owned cleanup applied only to guided reasoning events.
///
/// The guided reader owns channel routing, while the family owns which byte sequences
/// are reserved inside that channel. Keeping this capability behind a hook avoids
/// embedding Muse Spark's ATEM vocabulary in the shared guided state machine.
pub(crate) trait GuidedReasoningFilter: Send {
    /// Filter one non-terminal reasoning fragment.
    fn push(&mut self, text: &str) -> String;

    /// Filter the last fragment in the current reasoning span and reset span state.
    fn finish(&mut self, text: &str) -> String;

    /// Whether this filter owns the control run beginning at `text`.
    ///
    /// Owned narrated markup remains reasoning and is filtered rather than being
    /// discarded wholesale by the generic guided control scanner.
    fn owns_control(&self, text: &str) -> bool;

    /// Reset an abandoned stream, returning any raw prefix still held by the filter.
    fn recover(&mut self) -> String;
}

pub(crate) type GuidedReasoningFilterFactory = fn() -> Box<dyn GuidedReasoningFilter>;

impl GuidedReasoning {
    pub(super) fn reasoning_filter_factory(&self) -> Option<GuidedReasoningFilterFactory> {
        match self {
            Self::Pair(_) => None,
            Self::Channel(channel) => channel.reasoning_filter,
        }
    }

    /// Earliest reasoning opener: `(offset, bytes to consume)`.
    ///
    /// The pair form returns `None` for an opener whose role label is still
    /// arriving, which is what makes the caller hold the bytes back instead of
    /// splitting the label; the channel form makes the same judgement about a
    /// half-arrived header.
    pub(super) fn find_open(
        &self,
        haystack: &str,
        flush: bool,
        state: GuidedChannelState,
    ) -> Option<(usize, usize)> {
        match self {
            Self::Pair(spec) => {
                let at = haystack.find(spec.start)?;
                let len = reasoning_opener_len(
                    spec.start,
                    spec.start_label,
                    &haystack[at + spec.start.len()..],
                    flush,
                )?;
                Some((at, len))
            }
            Self::Channel(channel) => (channel.find_open)(haystack, flush, state),
        }
    }

    /// Length of the opener that begins at `at`, or `None` if it is incomplete.
    ///
    /// Separate from [`Self::find_open`] because two drain branches already know
    /// WHERE the opener is — one found it alongside a competing closer and picked
    /// the earlier, the other is consuming a redundant opener the prompt already
    /// wrote — and re-searching from byte zero there would find a DIFFERENT opener
    /// than the one the branch decided on.
    pub(super) fn open_len_at(
        &self,
        haystack: &str,
        at: usize,
        flush: bool,
        state: GuidedChannelState,
    ) -> Option<usize> {
        match self {
            Self::Pair(spec) => {
                if !haystack[at..].starts_with(spec.start) {
                    return None;
                }
                reasoning_opener_len(
                    spec.start,
                    spec.start_label,
                    &haystack[at + spec.start.len()..],
                    flush,
                )
            }
            Self::Channel(channel) => (channel.find_open)(&haystack[at..], flush, state)
                .and_then(|(found, len)| (found == 0).then_some(len)),
        }
    }

    /// Earliest reasoning closer: `(offset, bytes to consume)`.
    pub(super) fn find_close(
        &self,
        haystack: &str,
        flush: bool,
        state: GuidedChannelState,
    ) -> Option<(usize, usize)> {
        match self {
            Self::Pair(spec) => haystack.find(spec.end).map(|at| (at, spec.end.len())),
            Self::Channel(channel) => (channel.find_close)(haystack, flush, state),
        }
    }

    /// Earliest channel framing that is neither a thought nor a switch: strip it.
    pub(super) fn find_stray(
        &self,
        haystack: &str,
        flush: bool,
        state: GuidedChannelState,
    ) -> Option<(usize, usize)> {
        match self {
            Self::Pair(_) => None,
            Self::Channel(channel) => (channel.find_stray)(haystack, flush, state),
        }
    }

    /// Earliest TURN-END marker, distinct from a message closer.
    pub(super) fn find_turn_end(
        &self,
        haystack: &str,
        flush: bool,
        state: GuidedChannelState,
    ) -> Option<(usize, usize)> {
        match self {
            Self::Pair(_) => None,
            Self::Channel(channel) => (channel.find_turn_end)(haystack, flush, state),
        }
    }

    /// Earliest run that ROUTES the turn, rather than being stripped as markup.
    pub(super) fn find_routing(
        &self,
        haystack: &str,
        flush: bool,
        state: GuidedChannelState,
    ) -> Option<(usize, usize)> {
        match self {
            Self::Pair(_) => None,
            Self::Channel(channel) => (channel.find_routing)(haystack, flush, state),
        }
    }

    /// Earliest switch to the visible-content channel, which ends an open thought.
    pub(super) fn find_transition(
        &self,
        haystack: &str,
        flush: bool,
        state: GuidedChannelState,
    ) -> Option<(usize, usize)> {
        match self {
            Self::Pair(_) => None,
            Self::Channel(channel) => (channel.find_transition)(haystack, flush, state),
        }
    }

    /// Whether a still-growing opener occupies the whole of `haystack`.
    ///
    /// The redundant-opener branch needs this to keep waiting on a prefix instead
    /// of emitting it as the first bytes of the thought.
    pub(super) fn open_pending(&self, haystack: &str, state: GuidedChannelState) -> bool {
        match self {
            Self::Pair(spec) => spec.start.starts_with(haystack),
            Self::Channel(channel) => (channel.holdback)(haystack, state) == haystack.len(),
        }
    }

    pub(super) fn header_pending(&self, haystack: &str, flush: bool) -> bool {
        matches!(self, Self::Channel(channel)
            if channel.header_pending.is_some_and(|pending| pending(haystack, flush)))
    }

    /// Every literal marker this channel contributes to terminator competition and
    /// to chunk-boundary holdback.
    pub(super) fn competitors(&self) -> Vec<&'static str> {
        match self {
            Self::Pair(spec) => vec![spec.start, spec.end],
            Self::Channel(channel) => channel.competitors.to_vec(),
        }
    }

    /// The markers that CLOSE a thought.
    ///
    /// Narrower than [`Self::competitors`] on purpose: inside an open thought only
    /// a closer bounds a stray tool header's terminator search. Letting an opener
    /// bound it too would change which marker owns a `>` for the families that
    /// already ship, and this scope has its own rule — a duplicate opener inside a
    /// thought is stray markup to strip, not a boundary.
    pub(super) fn close_markers(&self) -> Vec<&'static str> {
        match self {
            Self::Pair(spec) => vec![spec.end],
            Self::Channel(channel) => channel.close_markers.to_vec(),
        }
    }

    /// Remove this family's framing from a run about to be shown to the user.
    pub(super) fn strip_text<'a>(&self, text: &'a str) -> std::borrow::Cow<'a, str> {
        match self {
            Self::Pair(_) => std::borrow::Cow::Borrowed(text),
            Self::Channel(channel) => std::borrow::Cow::Owned((channel.strip_text)(text)),
        }
    }

    /// Trailing bytes this channel needs retained beyond the shared marker rules.
    pub(super) fn holdback(&self, haystack: &str, state: GuidedChannelState) -> usize {
        match self {
            // The pair form's label holdback is expressed through `start_label`,
            // which `guided_holdback_len` already consumes.
            Self::Pair(_) => 0,
            Self::Channel(channel) => (channel.holdback)(haystack, state),
        }
    }

    /// Whether this channel's framing is a positional-token envelope
    /// ([`GuidedChannel::envelope_owned`]).
    pub(super) fn is_envelope(&self) -> bool {
        matches!(self, Self::Channel(channel) if channel.envelope_owned)
    }

    pub(super) fn preserves_response_markers(&self) -> bool {
        matches!(self, Self::Channel(channel) if !channel.response_literal_markers.is_empty())
    }

    pub(super) fn response_literal_markers(&self) -> &'static [&'static str] {
        match self {
            Self::Pair(_) => &[],
            Self::Channel(channel) => channel.response_literal_markers,
        }
    }

    /// Control markers that are literal inside an open thought: for a positional-token
    /// envelope every competitor but the thought's own closers (see
    /// [`GuidedChannel::envelope_owned`]); nothing for the other families.
    pub(super) fn thought_literal_markers(&self) -> Vec<&'static str> {
        match self {
            Self::Channel(channel) if channel.envelope_owned => channel
                .competitors
                .iter()
                .copied()
                .filter(|m| !channel.close_markers.contains(m))
                .collect(),
            _ => Vec::new(),
        }
    }

    /// Where the envelope's unresolved ownership of the tail begins: everything from
    /// here on is a header (or a tool body) still arriving, and no fixed marker in it
    /// may be consumed before the header resolves. At EOF, and for a channel that is
    /// not an envelope, nothing is pending.
    pub(super) fn pending_from(
        &self,
        haystack: &str,
        flush: bool,
        state: GuidedChannelState,
    ) -> usize {
        match self {
            Self::Channel(channel) if channel.envelope_owned && !flush => {
                haystack.len() - self.holdback(haystack, state)
            }
            _ => haystack.len(),
        }
    }

    /// The earliest fixed framing marker that must stay attached to response prose.
    /// Pair-based reasoning markers are literal in Response; channel framing is still
    /// normalized when the later guided payload establishes the response boundary.
    pub(super) fn response_marker_at(&self, haystack: &str) -> Option<(usize, usize)> {
        match self {
            Self::Pair(_) => None,
            Self::Channel(channel) if !channel.response_literal_markers.is_empty() => None,
            Self::Channel(channel) => channel
                .competitors
                .iter()
                .filter_map(|marker| haystack.find(marker).map(|at| (at, marker.len())))
                .min_by_key(|(at, _)| *at),
        }
    }

    /// The role label written immediately after a fixed opener, if any.
    pub(super) fn start_label(&self) -> Option<(&'static str, &'static str)> {
        match self {
            Self::Pair(spec) => spec.start_label.map(|label| (spec.start, label)),
            // A dynamic header has no fixed opener for a label to follow; its own
            // `holdback` hook covers the same "still arriving" case.
            Self::Channel(_) => None,
        }
    }
}
