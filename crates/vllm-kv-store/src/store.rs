//! The content-addressed KV block store.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;

use dashmap::DashMap;
use parking_lot::{Mutex, RwLock};

use crate::error::KvError;
use crate::hash::{content_hash, BlockHash, PARALLEL_HASH_THRESHOLD};
use crate::header::{record_len, KvBlockHeader, KvBlockLayout, HEADER_LEN};
use crate::index_log::{IndexLog, LogEntry};
use crate::raw::Segment;

const INDEX_LOG_FILE: &str = "index.log";
const MANIFEST_FILE: &str = "segments.manifest";
const SEGMENT_PREFIX: &str = "seg-";
const SEGMENT_SUFFIX: &str = ".v3kv";
/// Default dead-byte floor before automatic compaction may run.
pub const DEFAULT_MIN_DEAD_BYTES: u64 = 64 << 20;

/// Tunables for [`KvBlockStore`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvStoreConfig {
    /// Capacity of each segment; records larger than this get a dedicated segment.
    pub segment_bytes: usize,
    /// Flush records and the index log to stable storage on every store.
    pub sync: bool,
    /// Re-hash every payload while recovering (detects torn payloads).
    pub verify_payload_on_open: bool,
    /// Automatic compaction also requires at least this many dead bytes.
    pub min_dead_bytes: u64,
}

impl Default for KvStoreConfig {
    fn default() -> Self {
        Self {
            segment_bytes: 1 << 30,
            sync: false,
            verify_payload_on_open: false,
            min_dead_bytes: DEFAULT_MIN_DEAD_BYTES,
        }
    }
}

/// Result of [`KvBlockStore::store`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StoreOutcome {
    /// Record bytes appended (header and padding included); `0` when deduplicated.
    pub bytes_written: u64,
    /// The payload was already stored, possibly under another key.
    pub deduplicated: bool,
}

/// Point-in-time counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvStoreStats {
    /// Keys currently resolvable.
    pub blocks: usize,
    /// Distinct payload records.
    pub records: usize,
    /// Segments allocated.
    pub segments: usize,
    /// Record bytes appended since open.
    pub bytes_written: u64,
    /// Stores satisfied by an existing record since open.
    pub dedup_hits: u64,
}

#[derive(Debug, Clone, Copy)]
struct RecordLoc {
    segment: u32,
    offset: usize,
    payload_len: usize,
    layout: KvBlockLayout,
}

/// A stored block borrowed directly from its (memory-mapped) segment.
pub struct KvBlockRef {
    segment: Arc<Segment>,
    loc: RecordLoc,
    content_hash: BlockHash,
}

impl KvBlockRef {
    /// Payload bytes; 64-byte aligned.
    pub fn bytes(&self) -> &[u8] {
        self.segment
            .read(self.loc.offset + HEADER_LEN, self.loc.payload_len)
    }

    /// Block geometry.
    pub fn layout(&self) -> KvBlockLayout {
        self.loc.layout
    }

    /// BLAKE3 digest of the payload.
    pub fn content_hash(&self) -> &BlockHash {
        &self.content_hash
    }
}

impl std::fmt::Debug for KvBlockRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KvBlockRef")
            .field("len", &self.loc.payload_len)
            .field("layout", &self.loc.layout)
            .finish_non_exhaustive()
    }
}

struct WriterState {
    active: Option<u32>,
    cursor: usize,
    log: IndexLog,
}

/// Content-addressed KV block store (see crate docs).
pub struct KvBlockStore {
    dir: Option<PathBuf>,
    config: KvStoreConfig,
    segments: RwLock<HashMap<u32, Arc<Segment>>>,
    next_segment_id: AtomicU32,
    writer: Mutex<WriterState>,
    keys: DashMap<BlockHash, BlockHash>,
    records: DashMap<BlockHash, RecordLoc>,
    associations: DashMap<BlockHash, Vec<u64>>,
    bytes_written: AtomicU64,
    dedup_hits: AtomicU64,
}

impl std::fmt::Debug for KvBlockStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KvBlockStore")
            .field("dir", &self.dir)
            .field("stats", &self.stats())
            .finish_non_exhaustive()
    }
}

fn segment_path(dir: &Path, id: u32) -> PathBuf {
    dir.join(format!("{SEGMENT_PREFIX}{id:06}{SEGMENT_SUFFIX}"))
}

fn parse_segment_id(name: &str) -> Option<u32> {
    name.strip_prefix(SEGMENT_PREFIX)
        .and_then(|rest| rest.strip_suffix(SEGMENT_SUFFIX))
        .and_then(|id| id.parse::<u32>().ok())
}

fn list_segment_files(dir: &Path) -> Result<Vec<u32>, KvError> {
    let mut ids = Vec::new();
    for entry in fs::read_dir(dir)? {
        let name = entry?.file_name();
        let Some(name) = name.to_str() else { continue };
        if let Some(id) = parse_segment_id(name) {
            ids.push(id);
        }
    }
    ids.sort_unstable();
    Ok(ids)
}

fn list_segments(dir: &Path) -> Result<Vec<u32>, KvError> {
    let ids = list_segment_files(dir)?;
    if ids.iter().enumerate().any(|(i, &id)| i as u32 != id) {
        return Err(KvError::Corrupt(format!(
            "segment files are not numbered contiguously from 0: {ids:?}"
        )));
    }
    Ok(ids)
}

struct Manifest {
    next_segment_id: u32,
    live: Vec<u32>,
}

fn read_manifest(dir: &Path) -> Result<Option<Manifest>, KvError> {
    let path = dir.join(MANIFEST_FILE);
    if !path.exists() {
        return Ok(None);
    }
    let text = fs::read_to_string(&path)?;
    let mut next_segment_id = None;
    let mut live = Vec::new();
    for line in text.lines() {
        if let Some(value) = line.strip_prefix("next_segment_id=") {
            next_segment_id = Some(value.parse().map_err(|_| {
                KvError::Corrupt(format!("bad next_segment_id in {}", path.display()))
            })?);
        } else if let Some(value) = line.strip_prefix("live=") {
            if !value.is_empty() {
                for part in value.split(',') {
                    live.push(part.parse().map_err(|_| {
                        KvError::Corrupt(format!("bad live id in {}", path.display()))
                    })?);
                }
            }
        }
    }
    let next_segment_id = next_segment_id.ok_or_else(|| {
        KvError::Corrupt(format!("missing next_segment_id in {}", path.display()))
    })?;
    live.sort_unstable();
    Ok(Some(Manifest {
        next_segment_id,
        live,
    }))
}

fn write_manifest(dir: &Path, next_segment_id: u32, live: &[u32]) -> Result<(), KvError> {
    let tmp = dir.join(format!("{MANIFEST_FILE}.tmp"));
    let final_path = dir.join(MANIFEST_FILE);
    let mut live = live.to_vec();
    live.sort_unstable();
    let body = format!(
        "next_segment_id={next_segment_id}\nlive={}\n",
        live.iter()
            .map(|id| id.to_string())
            .collect::<Vec<_>>()
            .join(",")
    );
    {
        let mut file = File::create(&tmp)?;
        file.write_all(body.as_bytes())?;
        file.sync_all()?;
    }
    fs::rename(&tmp, &final_path)?;
    #[cfg(all(unix, not(miri)))]
    File::open(dir)?.sync_all()?;
    Ok(())
}

impl KvBlockStore {
    fn empty(dir: Option<PathBuf>, config: KvStoreConfig, log: IndexLog) -> Self {
        Self {
            dir,
            config,
            segments: RwLock::new(HashMap::new()),
            next_segment_id: AtomicU32::new(0),
            writer: Mutex::new(WriterState {
                active: None,
                cursor: 0,
                log,
            }),
            keys: DashMap::new(),
            records: DashMap::new(),
            associations: DashMap::new(),
            bytes_written: AtomicU64::new(0),
            dedup_hits: AtomicU64::new(0),
        }
    }

    /// Volatile store backed by heap segments.
    pub fn in_memory(config: KvStoreConfig) -> Self {
        Self::empty(None, config, IndexLog::in_memory())
    }

    /// Opens or creates a store in `dir`, recovering every intact record and
    /// index entry. Scanning a segment stops at its first invalid record.
    pub fn open(dir: impl AsRef<Path>, config: KvStoreConfig) -> Result<Self, KvError> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)?;
        let (log, entries) = IndexLog::open(&dir.join(INDEX_LOG_FILE))?;
        let store = Self::empty(Some(dir.clone()), config, log);

        let mut tail = 0;
        let files = list_segment_files(&dir)?;
        let (ids, mut next_id) = match read_manifest(&dir)? {
            Some(manifest) => {
                let max_file = files.last().copied().map(|id| id + 1).unwrap_or(0);
                (manifest.live, manifest.next_segment_id.max(max_file))
            }
            None => {
                let ids = list_segments(&dir)?;
                let next = ids.last().copied().map(|id| id + 1).unwrap_or(0);
                (ids, next)
            }
        };
        for &id in &ids {
            let segment = Segment::open_file(&segment_path(&dir, id))?;
            tail = store.scan_segment(id, &segment);
            store.segments.write().insert(id, Arc::new(segment));
        }
        if next_id == 0 {
            next_id = ids.last().copied().map(|id| id + 1).unwrap_or(0);
        }
        store.next_segment_id.store(next_id, Ordering::Relaxed);
        {
            let mut writer = store.writer.lock();
            writer.active = ids.last().copied();
            writer.cursor = tail;
        }

        for entry in entries {
            match entry {
                LogEntry::Bind { key, content } => {
                    store.keys.insert(key, content);
                }
                LogEntry::Associate { key, hyperedge } => {
                    let mut ids = store.associations.entry(key).or_default();
                    if !ids.contains(&hyperedge) {
                        ids.push(hyperedge);
                    }
                }
                LogEntry::Remove { key } => {
                    store.keys.remove(&key);
                    store.associations.remove(&key);
                }
            }
        }
        store
            .keys
            .retain(|_, content| store.records.contains_key(content));
        store
            .associations
            .retain(|key, _| store.keys.contains_key(key));
        Ok(store)
    }

    /// Indexes the valid records of `segment`; returns the offset after the last one.
    fn scan_segment(&self, id: u32, segment: &Segment) -> usize {
        let mut offset = 0;
        while offset + HEADER_LEN <= segment.len() {
            let Some(header) = KvBlockHeader::parse(segment.read(offset, HEADER_LEN)) else {
                break;
            };
            let payload_len = header.payload_len as usize;
            let len = record_len(payload_len);
            let Ok(layout) = header.layout() else { break };
            if offset + len > segment.len() {
                break;
            }
            if self.config.verify_payload_on_open
                && content_hash(segment.read(offset + HEADER_LEN, payload_len))
                    != header.hash_digest
            {
                tracing::warn!(
                    segment = id,
                    offset,
                    "KV payload digest mismatch; truncating"
                );
                break;
            }
            self.records.insert(
                header.hash_digest,
                RecordLoc {
                    segment: id,
                    offset,
                    payload_len,
                    layout,
                },
            );
            offset += len;
        }
        offset
    }

    /// Store configuration.
    pub fn config(&self) -> &KvStoreConfig {
        &self.config
    }

    /// Storage directory, or `None` for in-memory stores.
    pub fn dir(&self) -> Option<&Path> {
        self.dir.as_deref()
    }

    /// Stores `payload` under `key` and associates it with `hyperedges`
    /// (packed `HyperedgeId`s). Identical payloads are stored once.
    pub fn store(
        &self,
        key: &BlockHash,
        payload: &[u8],
        layout: KvBlockLayout,
        hyperedges: &[u64],
    ) -> Result<StoreOutcome, KvError> {
        layout.validate(payload.len())?;
        let payload_len = u32::try_from(payload.len()).map_err(|_| {
            KvError::InvalidArgument(format!("payload of {} bytes exceeds 4 GiB", payload.len()))
        })?;
        let mut writer = self.writer.lock();
        let (segment_id, segment, offset) = self.reserve(&mut writer, record_len(payload.len()))?;
        // The payload lands past the write cursor (unpublished) while it is
        // hashed; it only becomes a record if the digest is new.
        let write_payload = || segment.write(offset + HEADER_LEN, payload);
        let content = if payload.len() >= PARALLEL_HASH_THRESHOLD {
            rayon::join(|| content_hash(payload), write_payload).0
        } else {
            write_payload();
            content_hash(payload)
        };
        let deduplicated = self.records.contains_key(&content);
        let mut bytes_written = 0;
        if !deduplicated {
            let loc = self.seal_record(
                &mut writer,
                segment_id,
                &segment,
                offset,
                &content,
                layout,
                payload_len,
            )?;
            bytes_written = record_len(payload.len()) as u64;
            self.records.insert(content, loc);
        }

        let mut entries = Vec::with_capacity(1 + hyperedges.len());
        if self.keys.get(key).map(|c| *c) != Some(content) {
            entries.push(LogEntry::Bind { key: *key, content });
        }
        let known = self
            .associations
            .get(key)
            .map(|ids| ids.clone())
            .unwrap_or_default();
        let mut fresh: Vec<u64> = Vec::new();
        for &hyperedge in hyperedges {
            if !known.contains(&hyperedge) && !fresh.contains(&hyperedge) {
                fresh.push(hyperedge);
                entries.push(LogEntry::Associate {
                    key: *key,
                    hyperedge,
                });
            }
        }
        if !entries.is_empty() {
            writer.log.append(&entries, self.config.sync)?;
        }
        self.keys.insert(*key, content);
        if !fresh.is_empty() {
            self.associations.entry(*key).or_default().extend(fresh);
        }
        drop(writer);

        if deduplicated {
            self.dedup_hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.bytes_written
                .fetch_add(bytes_written, Ordering::Relaxed);
        }
        Ok(StoreOutcome {
            bytes_written,
            deduplicated,
        })
    }

    /// Ensures the active segment has `len` free bytes at the cursor and
    /// returns `(segment id, segment, offset)` without advancing the cursor.
    fn reserve(
        &self,
        writer: &mut WriterState,
        len: usize,
    ) -> Result<(u32, Arc<Segment>, usize), KvError> {
        let fits = writer.active.is_some_and(|id| {
            writer.cursor + len
                <= self
                    .segments
                    .read()
                    .get(&id)
                    .map(|segment| segment.len())
                    .unwrap_or(0)
        });
        if !fits {
            let id = self.next_segment_id.fetch_add(1, Ordering::Relaxed);
            let size = self.config.segment_bytes.max(len);
            let segment = match &self.dir {
                Some(dir) => Segment::create_file(&segment_path(dir, id), size)?,
                None => Segment::heap(size),
            };
            self.segments.write().insert(id, Arc::new(segment));
            writer.active = Some(id);
            writer.cursor = 0;
            self.persist_manifest()?;
        }
        let id = writer.active.expect("active segment was just ensured");
        let segment = self
            .segments
            .read()
            .get(&id)
            .cloned()
            .ok_or_else(|| KvError::Corrupt(format!("missing segment {id}")))?;
        Ok((id, segment, writer.cursor))
    }

    /// Seals a payload already written at `offset + HEADER_LEN`: writes the
    /// chain terminator and finally the header, so an interrupted append
    /// never leaves a valid-looking record.
    #[allow(clippy::too_many_arguments)]
    fn seal_record(
        &self,
        writer: &mut WriterState,
        segment_id: u32,
        segment: &Segment,
        offset: usize,
        content: &BlockHash,
        layout: KvBlockLayout,
        payload_len: u32,
    ) -> Result<RecordLoc, KvError> {
        let len = record_len(payload_len as usize);
        let next = offset + len;
        if next + HEADER_LEN <= segment.len() {
            segment.write(next, &[0u8; HEADER_LEN]);
        }
        if self.config.sync {
            segment.flush(offset + HEADER_LEN, len - HEADER_LEN)?;
        }
        segment.write(
            offset,
            KvBlockHeader::new(*content, layout, payload_len).as_bytes(),
        );
        if self.config.sync {
            segment.flush(offset, HEADER_LEN)?;
        }
        writer.cursor = next;
        Ok(RecordLoc {
            segment: segment_id,
            offset,
            payload_len: payload_len as usize,
            layout,
        })
    }

    /// Borrows the block stored under `key`.
    pub fn get(&self, key: &BlockHash) -> Option<KvBlockRef> {
        let content = *self.keys.get(key)?;
        let loc = *self.records.get(&content)?;
        let segment = self.segments.read().get(&loc.segment)?.clone();
        Some(KvBlockRef {
            segment,
            loc,
            content_hash: content,
        })
    }

    /// Copies the block stored under `key` into the front of `dst`. Returns
    /// its layout, or `None` on a miss.
    pub fn load_into(
        &self,
        key: &BlockHash,
        dst: &mut [u8],
    ) -> Result<Option<KvBlockLayout>, KvError> {
        let Some(block) = self.get(key) else {
            return Ok(None);
        };
        let bytes = block.bytes();
        if dst.len() < bytes.len() {
            return Err(KvError::DestinationTooSmall {
                needed: bytes.len(),
                got: dst.len(),
            });
        }
        dst[..bytes.len()].copy_from_slice(bytes);
        Ok(Some(block.layout()))
    }

    /// Whether `key` resolves to a stored block.
    pub fn contains(&self, key: &BlockHash) -> bool {
        self.keys.contains_key(key)
    }

    /// Drops `key` and its associations. Record space is not reclaimed.
    pub fn remove(&self, key: &BlockHash) -> Result<bool, KvError> {
        let mut writer = self.writer.lock();
        if !self.keys.contains_key(key) {
            return Ok(false);
        }
        writer
            .log
            .append(&[LogEntry::Remove { key: *key }], self.config.sync)?;
        self.keys.remove(key);
        self.associations.remove(key);
        drop(writer);
        self.maybe_compact()?;
        Ok(true)
    }

    fn persist_manifest(&self) -> Result<(), KvError> {
        let Some(dir) = self.dir.as_deref() else {
            return Ok(());
        };
        let mut live: Vec<u32> = self.segments.read().keys().copied().collect();
        live.sort_unstable();
        write_manifest(dir, self.next_segment_id.load(Ordering::Relaxed), &live)
    }

    fn live_and_dead_bytes(&self) -> (u64, u64) {
        let live_hashes: HashSet<BlockHash> =
            self.keys.iter().map(|entry| *entry.value()).collect();
        let mut live = 0u64;
        let mut dead = 0u64;
        for entry in self.records.iter() {
            let bytes = record_len(entry.value().payload_len) as u64;
            if live_hashes.contains(entry.key()) {
                live += bytes;
            } else {
                dead += bytes;
            }
        }
        (live, dead)
    }

    fn maybe_compact(&self) -> Result<(), KvError> {
        let (live, dead) = self.live_and_dead_bytes();
        let total = live + dead;
        if total == 0 {
            return Ok(());
        }
        if (live as f64) / (total as f64) < 0.5 && dead >= self.config.min_dead_bytes {
            self.compact()?;
        }
        Ok(())
    }

    /// Copies live records into fresh segments and unlinks retired files.
    ///
    /// Automatic compaction uses the same path when
    /// `live_bytes / total_bytes < 0.5` and `dead_bytes >= min_dead_bytes`.
    /// `next_segment_id` is persisted monotonically so retired IDs awaiting
    /// unlink are never reused.
    pub fn compact(&self) -> Result<(), KvError> {
        let mut writer = self.writer.lock();
        let live_hashes: HashSet<BlockHash> =
            self.keys.iter().map(|entry| *entry.value()).collect();
        let mut live_records: Vec<(BlockHash, RecordLoc)> = self
            .records
            .iter()
            .filter(|entry| live_hashes.contains(entry.key()))
            .map(|entry| (*entry.key(), *entry.value()))
            .collect();
        live_records.sort_by_key(|(_, loc)| (loc.segment, loc.offset));

        let old_ids: Vec<u32> = self.segments.read().keys().copied().collect();
        let mut new_segments: HashMap<u32, Arc<Segment>> = HashMap::new();
        let mut new_records: HashMap<BlockHash, RecordLoc> = HashMap::new();
        let mut active = None;
        let mut cursor = 0usize;
        let mut current: Option<(u32, Arc<Segment>)> = None;

        for (hash, loc) in live_records {
            let old = self
                .segments
                .read()
                .get(&loc.segment)
                .cloned()
                .ok_or_else(|| KvError::Corrupt(format!("missing segment {}", loc.segment)))?;
            let payload = old.read(loc.offset + HEADER_LEN, loc.payload_len).to_vec();
            let len = record_len(loc.payload_len);
            let needs_new = current
                .as_ref()
                .map(|(_, segment)| cursor + len > segment.len())
                .unwrap_or(true);
            if needs_new {
                let id = self.next_segment_id.fetch_add(1, Ordering::Relaxed);
                let size = self.config.segment_bytes.max(len);
                let segment = match &self.dir {
                    Some(dir) => Segment::create_file(&segment_path(dir, id), size)?,
                    None => Segment::heap(size),
                };
                let segment = Arc::new(segment);
                new_segments.insert(id, segment.clone());
                current = Some((id, segment));
                active = Some(id);
                cursor = 0;
            }
            let (id, segment) = current.as_ref().expect("segment allocated");
            let offset = cursor;
            segment.write(offset + HEADER_LEN, &payload);
            let next = offset + len;
            if next + HEADER_LEN <= segment.len() {
                segment.write(next, &[0u8; HEADER_LEN]);
            }
            if self.config.sync {
                segment.flush(offset, len)?;
            }
            segment.write(
                offset,
                KvBlockHeader::new(hash, loc.layout, loc.payload_len as u32).as_bytes(),
            );
            if self.config.sync {
                segment.flush(offset, HEADER_LEN)?;
            }
            new_records.insert(
                hash,
                RecordLoc {
                    segment: *id,
                    offset,
                    payload_len: loc.payload_len,
                    layout: loc.layout,
                },
            );
            cursor = next;
        }

        for segment in new_segments.values() {
            segment.flush(0, segment.len())?;
        }

        if let Some(dir) = self.dir.as_deref() {
            let mut live: Vec<u32> = new_segments.keys().copied().collect();
            live.sort_unstable();
            write_manifest(dir, self.next_segment_id.load(Ordering::Relaxed), &live)?;
        }

        self.records.clear();
        for (hash, loc) in new_records {
            self.records.insert(hash, loc);
        }
        *self.segments.write() = new_segments;
        writer.active = active;
        writer.cursor = cursor;

        if let Some(dir) = self.dir.as_deref() {
            for id in old_ids {
                let path = segment_path(dir, id);
                if path.exists() {
                    let _ = fs::remove_file(path);
                }
            }
        }
        Ok(())
    }

    /// Hyperedges associated with `key`.
    pub fn associations(&self, key: &BlockHash) -> Vec<u64> {
        self.associations
            .get(key)
            .map(|ids| ids.clone())
            .unwrap_or_default()
    }

    /// Every key that has at least one hyperedge association.
    pub fn associated_blocks(&self) -> Vec<(BlockHash, Vec<u64>)> {
        self.associations
            .iter()
            .map(|entry| (*entry.key(), entry.value().clone()))
            .collect()
    }

    /// Current counters.
    pub fn stats(&self) -> KvStoreStats {
        KvStoreStats {
            blocks: self.keys.len(),
            records: self.records.len(),
            segments: self.segments.read().len(),
            bytes_written: self.bytes_written.load(Ordering::Relaxed),
            dedup_hits: self.dedup_hits.load(Ordering::Relaxed),
        }
    }
}
