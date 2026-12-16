// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Frontend-hosted per-rank KV cache event ledger with bounded cursor replay
//! and exact-cut parent-first snapshots.
//!
//! Designed around Dynamo DEP #19418:
//! - Lives in the frontend server, never on the engine core's step loop.
//! - Retains token IDs per resident block so downstream consumers (e.g. Dynamo's
//!   sidecar / `LocalKvIndexer`) compute their own hashes independently.
//! - Exact cursor resume within the replay window; returns [`KvSubscribeError::OutOfRange`]
//!   outside it (never silent loss).
//! - Exact-cut snapshots: `snapshot(S)` emitted parents-first (each resident block
//!   stated once), followed seamlessly by live batches starting strictly at `S + 1`.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::pin::Pin;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use futures::Stream;
use parking_lot::RwLock;
use tokio::sync::broadcast;

use crate::engine::{KvCacheEvent, KvEventBatch, StorageMedium};

/// Default number of recent batches retained per DP rank for exact cursor replay.
pub const DEFAULT_REPLAY_WINDOW: usize = 10_000;
const LIVE_BROADCAST_CAPACITY: usize = 4096;

/// Subscription stream returned by [`KvLedger::subscribe`].
pub type KvLedgerStream =
    Pin<Box<dyn Stream<Item = Result<KvEventBatch, KvSubscribeError>> + Send>>;

/// Error returned when a subscriber requests an invalid or evicted cursor.
#[derive(Debug, Clone, thiserror::Error, PartialEq, Eq)]
pub enum KvSubscribeError {
    #[error(
        "cursor sequence {requested} for dp_rank {dp_rank} is outside replay window [{oldest}, {latest}]"
    )]
    OutOfRange {
        dp_rank: u32,
        requested: u64,
        oldest: u64,
        latest: u64,
    },
    #[error("live KV event stream lagged on dp_rank {dp_rank}; skipped {skipped} batches")]
    DataLoss { dp_rank: u32, skipped: u64 },
}

#[derive(Debug, Clone)]
struct ResidentBlock {
    block_hash: Vec<u8>,
    parent_block_hash: Option<Vec<u8>>,
    token_ids: Vec<u32>,
    block_size: u32,
    medium: StorageMedium,
    lora_id: i64,
    lora_name: Option<String>,
    ref_count: u32,
    insert_order: u64,
}

struct RankLedger {
    latest_seq: u64,
    next_insert_order: u64,
    blocks: HashMap<(StorageMedium, Vec<u8>), ResidentBlock>,
    replay: VecDeque<KvEventBatch>,
    replay_capacity: usize,
    live_tx: broadcast::Sender<KvEventBatch>,
}

impl RankLedger {
    fn new(replay_capacity: usize) -> Self {
        let (live_tx, _) = broadcast::channel(LIVE_BROADCAST_CAPACITY);
        Self {
            latest_seq: 0,
            next_insert_order: 0,
            blocks: HashMap::new(),
            replay: VecDeque::new(),
            replay_capacity: replay_capacity.max(1),
            live_tx,
        }
    }

    fn apply_batch(&mut self, mut batch: KvEventBatch) -> KvEventBatch {
        if batch.sequence_number == 0 || batch.sequence_number <= self.latest_seq {
            self.latest_seq += 1;
            batch.sequence_number = self.latest_seq;
        } else {
            self.latest_seq = batch.sequence_number;
        }
        if batch.timestamp_unix_nanos == 0 {
            batch.timestamp_unix_nanos = now_unix_nanos();
        }

        for ev in &batch.events {
            match ev {
                KvCacheEvent::BlockStored {
                    block_hashes,
                    parent_block_hash,
                    token_ids,
                    block_size,
                    medium,
                    lora_id,
                    lora_name,
                    ..
                } => {
                    let bsize = (*block_size).max(1) as usize;
                    let mut prev_parent = parent_block_hash.clone();
                    for (idx, hash) in block_hashes.iter().enumerate() {
                        let start = idx * bsize;
                        let end = ((idx + 1) * bsize).min(token_ids.len());
                        let block_tokens = if start < token_ids.len() {
                            token_ids[start..end].to_vec()
                        } else {
                            Vec::new()
                        };
                        let key = (*medium, hash.clone());
                        match self.blocks.get_mut(&key) {
                            Some(existing) => {
                                existing.ref_count = existing.ref_count.saturating_add(1);
                                if existing.token_ids.is_empty() && !block_tokens.is_empty() {
                                    existing.token_ids = block_tokens;
                                }
                            }
                            None => {
                                self.next_insert_order += 1;
                                self.blocks.insert(
                                    key,
                                    ResidentBlock {
                                        block_hash: hash.clone(),
                                        parent_block_hash: prev_parent.clone(),
                                        token_ids: block_tokens,
                                        block_size: *block_size,
                                        medium: *medium,
                                        lora_id: *lora_id,
                                        lora_name: lora_name.clone(),
                                        ref_count: 1,
                                        insert_order: self.next_insert_order,
                                    },
                                );
                            }
                        }
                        prev_parent = Some(hash.clone());
                    }
                }
                KvCacheEvent::BlockRemoved {
                    block_hashes,
                    medium,
                    ..
                } => {
                    for hash in block_hashes {
                        let key = (*medium, hash.clone());
                        let remove = match self.blocks.get_mut(&key) {
                            Some(existing) => {
                                existing.ref_count = existing.ref_count.saturating_sub(1);
                                existing.ref_count == 0
                            }
                            None => false,
                        };
                        if remove {
                            self.blocks.remove(&key);
                        }
                    }
                }
                KvCacheEvent::AllBlocksCleared => {
                    self.blocks.clear();
                }
            }
        }

        if self.replay.len() >= self.replay_capacity {
            self.replay.pop_front();
        }
        self.replay.push_back(batch.clone());
        let _ = self.live_tx.send(batch.clone());
        batch
    }

    /// Build a parents-first snapshot batch at `self.latest_seq`, stating each resident block once.
    fn build_snapshot(&self, dp_rank: u32) -> Option<KvEventBatch> {
        if self.blocks.is_empty() {
            return None;
        }
        // Order parents before children by topological depth + insertion order.
        let mut by_order: Vec<&ResidentBlock> = self.blocks.values().collect();
        by_order.sort_by_key(|b| b.insert_order);

        let present: HashMap<&[u8], usize> = by_order
            .iter()
            .enumerate()
            .map(|(idx, b)| (b.block_hash.as_slice(), idx))
            .collect();
        let mut depth_cache: Vec<Option<usize>> = vec![None; by_order.len()];
        for i in 0..by_order.len() {
            compute_depth(i, &by_order, &present, &mut depth_cache, 0);
        }

        let mut indexed: Vec<(usize, u64, &ResidentBlock)> = by_order
            .into_iter()
            .enumerate()
            .map(|(i, b)| (depth_cache[i].unwrap_or(0), b.insert_order, b))
            .collect();
        indexed.sort_by_key(|(depth, order, _)| (*depth, *order));

        let events: Vec<KvCacheEvent> = indexed
            .into_iter()
            .map(|(_, _, b)| KvCacheEvent::BlockStored {
                request_id: String::new(),
                block_hashes: vec![b.block_hash.clone()],
                parent_block_hash: b.parent_block_hash.clone(),
                token_ids: b.token_ids.clone(),
                block_size: b.block_size,
                medium: b.medium,
                lora_id: b.lora_id,
                lora_name: b.lora_name.clone(),
            })
            .collect();

        Some(KvEventBatch {
            sequence_number: self.latest_seq,
            timestamp_unix_nanos: now_unix_nanos(),
            data_parallel_rank: dp_rank,
            events,
        })
    }

    fn oldest_seq(&self) -> Option<u64> {
        self.replay.front().map(|b| b.sequence_number)
    }
}

fn compute_depth(
    idx: usize,
    blocks: &[&ResidentBlock],
    present: &HashMap<&[u8], usize>,
    cache: &mut [Option<usize>],
    guard: usize,
) -> usize {
    if let Some(d) = cache[idx] {
        return d;
    }
    if guard > blocks.len() {
        cache[idx] = Some(0);
        return 0;
    }
    let depth = match blocks[idx].parent_block_hash.as_deref() {
        Some(parent) => match present.get(parent).copied() {
            Some(parent_idx) if parent_idx != idx => {
                compute_depth(parent_idx, blocks, present, cache, guard + 1) + 1
            }
            _ => 0,
        },
        None => 0,
    };
    cache[idx] = Some(depth);
    depth
}

/// Multi-rank frontend KV cache ledger shared by OpenEngine `Control.SubscribeKvEvents`.
pub struct KvLedger {
    ranks: RwLock<BTreeMap<u32, RankLedger>>,
    replay_capacity: usize,
}

impl Default for KvLedger {
    fn default() -> Self {
        Self::new(DEFAULT_REPLAY_WINDOW)
    }
}

impl KvLedger {
    pub fn new(replay_capacity: usize) -> Self {
        Self {
            ranks: RwLock::new(BTreeMap::new()),
            replay_capacity: replay_capacity.max(1),
        }
    }

    /// Ensure a DP rank exists in the ledger (e.g., rank 0 at startup).
    pub fn ensure_rank(&self, dp_rank: u32) {
        let mut ranks = self.ranks.write();
        ranks
            .entry(dp_rank)
            .or_insert_with(|| RankLedger::new(self.replay_capacity));
    }

    /// Fold one batch into the rank's ledger, append to the replay ring, and notify live subscribers.
    pub fn ingest(&self, batch: KvEventBatch) -> KvEventBatch {
        let dp_rank = batch.data_parallel_rank;
        let mut ranks = self.ranks.write();
        let rank = ranks
            .entry(dp_rank)
            .or_insert_with(|| RankLedger::new(self.replay_capacity));
        rank.apply_batch(batch)
    }

    /// Convenience helper for engine bridges emitting raw events for a DP rank.
    pub fn ingest_events(&self, dp_rank: u32, events: Vec<KvCacheEvent>) -> Option<KvEventBatch> {
        if events.is_empty() {
            return None;
        }
        Some(self.ingest(KvEventBatch {
            sequence_number: 0,
            timestamp_unix_nanos: now_unix_nanos(),
            data_parallel_rank: dp_rank,
            events,
        }))
    }

    /// Current resident block count across all ranks (useful for metrics/tests).
    pub fn resident_block_count(&self, dp_rank: u32) -> usize {
        self.ranks
            .read()
            .get(&dp_rank)
            .map(|r| r.blocks.len())
            .unwrap_or(0)
    }

    /// Subscribe to one or more DP ranks with optional exact-cut snapshot or cursor replay.
    ///
    /// - `include_snapshot = true`: emits one parents-first snapshot batch per rank at seq `S`,
    ///   then continues seamlessly from `S + 1`.
    /// - `start_sequence_number > 0`: replays buffered batches from `start_sequence_number..=latest`
    ///   and continues live; returns [`KvSubscribeError::OutOfRange`] if outside the replay window.
    /// - Otherwise: streams live batches from now onward.
    pub fn subscribe(
        self: &Arc<Self>,
        dp_ranks: &[u32],
        include_snapshot: bool,
        start_sequence_number: u64,
    ) -> Result<KvLedgerStream, KvSubscribeError> {
        let target_ranks: Vec<u32> = if dp_ranks.is_empty() {
            let mut ranks = self.ranks.write();
            if ranks.is_empty() {
                ranks.insert(0, RankLedger::new(self.replay_capacity));
            }
            ranks.keys().copied().collect()
        } else {
            let mut ranks = self.ranks.write();
            for &r in dp_ranks {
                ranks
                    .entry(r)
                    .or_insert_with(|| RankLedger::new(self.replay_capacity));
            }
            dp_ranks.to_vec()
        };

        let mut initial_batches: Vec<KvEventBatch> = Vec::new();
        let mut live_receivers: Vec<(u32, u64, broadcast::Receiver<KvEventBatch>)> = Vec::new();

        {
            let ranks = self.ranks.read();
            for &dp_rank in &target_ranks {
                let rank = ranks.get(&dp_rank).expect("rank initialized above");
                let rx = rank.live_tx.subscribe();
                let cutoff_seq = rank.latest_seq;

                if include_snapshot {
                    if let Some(snap) = rank.build_snapshot(dp_rank) {
                        initial_batches.push(snap);
                    }
                    live_receivers.push((dp_rank, cutoff_seq, rx));
                } else if start_sequence_number > 0 {
                    if start_sequence_number == cutoff_seq + 1 {
                        live_receivers.push((dp_rank, cutoff_seq, rx));
                    } else {
                        let oldest = rank.oldest_seq().unwrap_or(cutoff_seq + 1);
                        if start_sequence_number < oldest || start_sequence_number > cutoff_seq + 1
                        {
                            return Err(KvSubscribeError::OutOfRange {
                                dp_rank,
                                requested: start_sequence_number,
                                oldest,
                                latest: cutoff_seq,
                            });
                        }
                        for batch in &rank.replay {
                            if batch.sequence_number >= start_sequence_number {
                                initial_batches.push(batch.clone());
                            }
                        }
                        live_receivers.push((dp_rank, cutoff_seq, rx));
                    }
                } else {
                    live_receivers.push((dp_rank, cutoff_seq, rx));
                }
            }
        }

        let stream = async_stream::stream! {
            for batch in initial_batches {
                yield Ok(batch);
            }

            if live_receivers.len() == 1 {
                let (dp_rank, mut last_seen, mut rx) = live_receivers.pop().unwrap();
                loop {
                    match rx.recv().await {
                        Ok(batch) => {
                            if batch.sequence_number <= last_seen {
                                continue;
                            }
                            last_seen = batch.sequence_number;
                            yield Ok(batch);
                        }
                        Err(broadcast::error::RecvError::Lagged(skipped)) => {
                            yield Err(KvSubscribeError::DataLoss { dp_rank, skipped });
                            return;
                        }
                        Err(broadcast::error::RecvError::Closed) => return,
                    }
                }
            } else {
                // Multi-rank fan-in via an mpsc relay task.
                let (tx, mut merged_rx) = tokio::sync::mpsc::channel(256);
                for (dp_rank, mut last_seen, mut rx) in live_receivers {
                    let tx = tx.clone();
                    tokio::spawn(async move {
                        loop {
                            match rx.recv().await {
                                Ok(batch) => {
                                    if batch.sequence_number <= last_seen {
                                        continue;
                                    }
                                    last_seen = batch.sequence_number;
                                    if tx.send(Ok(batch)).await.is_err() {
                                        return;
                                    }
                                }
                                Err(broadcast::error::RecvError::Lagged(skipped)) => {
                                    let _ = tx.send(Err(KvSubscribeError::DataLoss { dp_rank, skipped })).await;
                                    return;
                                }
                                Err(broadcast::error::RecvError::Closed) => return,
                            }
                        }
                    });
                }
                drop(tx);
                while let Some(item) = merged_rx.recv().await {
                    let is_err = item.is_err();
                    yield item;
                    if is_err {
                        return;
                    }
                }
            }
        };

        Ok(Box::pin(stream))
    }
}

fn now_unix_nanos() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::StreamExt;

    fn store_ev(hash: u8, parent: Option<u8>, tokens: Vec<u32>) -> KvCacheEvent {
        KvCacheEvent::BlockStored {
            request_id: "r1".into(),
            block_hashes: vec![vec![hash]],
            parent_block_hash: parent.map(|p| vec![p]),
            token_ids: tokens,
            block_size: 4,
            medium: StorageMedium::Gpu,
            lora_id: 0,
            lora_name: None,
        }
    }

    fn remove_ev(hash: u8) -> KvCacheEvent {
        KvCacheEvent::BlockRemoved {
            request_id: String::new(),
            block_hashes: vec![vec![hash]],
            medium: StorageMedium::Gpu,
        }
    }

    #[tokio::test]
    async fn snapshot_then_live_tail_is_exact_cut() {
        let ledger = Arc::new(KvLedger::new(16));
        ledger.ingest_events(0, vec![store_ev(1, None, vec![10, 11, 12, 13])]);
        ledger.ingest_events(0, vec![store_ev(2, Some(1), vec![20, 21, 22, 23])]);
        ledger.ingest_events(0, vec![remove_ev(2)]);
        ledger.ingest_events(0, vec![store_ev(3, Some(1), vec![30, 31, 32, 33])]);

        // Take exact-cut snapshot at seq 4.
        let mut stream = ledger.subscribe(&[0], true, 0).unwrap();

        // Ingest seq 5 after subscribing.
        ledger.ingest_events(0, vec![store_ev(4, Some(3), vec![40, 41, 42, 43])]);

        let snap = stream.next().await.unwrap().unwrap();
        assert_eq!(snap.sequence_number, 4);
        // Block 2 was removed, so only blocks 1 and 3 remain, parents-first.
        assert_eq!(snap.events.len(), 2);
        match (&snap.events[0], &snap.events[1]) {
            (
                KvCacheEvent::BlockStored {
                    block_hashes: h1,
                    token_ids: t1,
                    ..
                },
                KvCacheEvent::BlockStored {
                    block_hashes: h3,
                    token_ids: t3,
                    ..
                },
            ) => {
                assert_eq!(h1, &vec![vec![1]]);
                assert_eq!(t1, &vec![10, 11, 12, 13]);
                assert_eq!(h3, &vec![vec![3]]);
                assert_eq!(t3, &vec![30, 31, 32, 33]);
            }
            _ => panic!("expected BlockStored events"),
        }

        // Next item is live seq 5 (strictly S + 1).
        let live = stream.next().await.unwrap().unwrap();
        assert_eq!(live.sequence_number, 5);
        assert_eq!(live.events.len(), 1);
    }

    #[tokio::test]
    async fn cursor_resume_replays_window_and_rejects_evicted_cursor() {
        let ledger = Arc::new(KvLedger::new(2));
        ledger.ingest_events(0, vec![store_ev(1, None, vec![1, 2, 3, 4])]); // seq 1
        ledger.ingest_events(0, vec![store_ev(2, Some(1), vec![5, 6, 7, 8])]); // seq 2
        ledger.ingest_events(0, vec![store_ev(3, Some(2), vec![9, 10, 11, 12])]); // seq 3 (evicts seq 1)

        // seq 1 is outside window [2, 3] -> OutOfRange
        let err = match ledger.subscribe(&[0], false, 1) {
            Err(err) => err,
            Ok(_) => panic!("expected OutOfRange error"),
        };
        assert!(matches!(
            err,
            KvSubscribeError::OutOfRange {
                dp_rank: 0,
                requested: 1,
                oldest: 2,
                latest: 3
            }
        ));

        // seq 2 is inside window -> replays 2, 3 then live 4
        let mut stream = ledger.subscribe(&[0], false, 2).unwrap();
        ledger.ingest_events(0, vec![store_ev(4, Some(3), vec![13, 14, 15, 16])]);
        assert_eq!(stream.next().await.unwrap().unwrap().sequence_number, 2);
        assert_eq!(stream.next().await.unwrap().unwrap().sequence_number, 3);
        assert_eq!(stream.next().await.unwrap().unwrap().sequence_number, 4);
    }
}
