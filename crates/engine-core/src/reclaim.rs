//! Background reclamation of retired [`BipartiteArena`] snapshots.
//!
//! Readers keep lock-free `Arc` clones. The last drop of a retired snapshot
//! must not run on a reader thread. Pending retired snapshots live in a
//! `Vec` (not a head-of-line FIFO wait): each loop scans every entry and
//! reclaims with [`Arc::try_unwrap`]. When the pending list is non-empty the
//! thread waits with `recv_timeout(1ms)` so it does not busy-spin.
//!
//! On engine shutdown the reclaimer stops waiting on `strong_count` and
//! drops its remaining `Arc` handles, so a thread that still holds a reader
//! snapshot cannot deadlock `Drop`.

use std::sync::Arc;
#[cfg(not(loom))]
use std::thread;
use std::thread::JoinHandle;
#[cfg(not(loom))]
use std::time::Duration;

use crossbeam_channel::Sender;
#[cfg(not(loom))]
use crossbeam_channel::{Receiver, RecvTimeoutError};

use crate::arena::BipartiteArena;

#[cfg(not(loom))]
const RECLAIM_WAIT: Duration = Duration::from_millis(1);
const DEFAULT_PENDING_LIMIT: usize = 64;

enum ReclaimMsg {
    #[cfg_attr(loom, allow(dead_code))]
    Retire(Arc<BipartiteArena>),
    Shutdown,
}

/// Owns the reclaimer thread and the channel used to retire snapshots.
pub(crate) struct SnapshotReclaimer {
    tx: Sender<ReclaimMsg>,
    join: Option<JoinHandle<()>>,
}

impl SnapshotReclaimer {
    /// Starts a reclaimer. Under `cfg(loom)` the thread is omitted and
    /// retired snapshots are dropped on the writer path.
    pub(crate) fn start() -> Self {
        Self::start_with_limit(DEFAULT_PENDING_LIMIT)
    }

    fn start_with_limit(pending_limit: usize) -> Self {
        let (tx, rx) = crossbeam_channel::bounded(pending_limit.max(1));
        #[cfg(loom)]
        {
            let _ = rx;
            return Self { tx, join: None };
        }
        #[cfg(not(loom))]
        {
            let join = thread::Builder::new()
                .name("thg-snapshot-reclaim".into())
                .spawn(move || reclaim_loop(rx))
                .expect("snapshot reclaimer thread");
            Self {
                tx,
                join: Some(join),
            }
        }
    }

    /// Hands a retired snapshot to the reclaimer. If the channel is full,
    /// the writer waits until the reclaimer accepts the handle.
    pub(crate) fn retire(&self, snapshot: Arc<BipartiteArena>) {
        #[cfg(loom)]
        {
            drop(snapshot);
            return;
        }
        #[cfg(not(loom))]
        {
            if self.tx.send(ReclaimMsg::Retire(snapshot)).is_err() {
                // Reclaimer already shut down; drop on this thread.
            }
        }
    }

    /// Stops the reclaimer without waiting for outstanding reader snapshots.
    pub(crate) fn shutdown(&mut self) {
        let _ = self.tx.send(ReclaimMsg::Shutdown);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

impl Drop for SnapshotReclaimer {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(not(loom))]
fn reclaim_loop(rx: Receiver<ReclaimMsg>) {
    let mut pending: Vec<Arc<BipartiteArena>> = Vec::new();
    loop {
        if pending.is_empty() {
            match rx.recv() {
                Ok(ReclaimMsg::Retire(snapshot)) => pending.push(snapshot),
                Ok(ReclaimMsg::Shutdown) | Err(_) => break,
            }
        } else {
            match rx.recv_timeout(RECLAIM_WAIT) {
                Ok(ReclaimMsg::Retire(snapshot)) => pending.push(snapshot),
                Ok(ReclaimMsg::Shutdown) => break,
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
        loop {
            match rx.try_recv() {
                Ok(ReclaimMsg::Retire(snapshot)) => pending.push(snapshot),
                Ok(ReclaimMsg::Shutdown) => {
                    pending.clear();
                    return;
                }
                Err(_) => break,
            }
        }
        scan_pending(&mut pending);
    }
    // Shutdown: drop remaining handles without waiting for unique ownership.
    pending.clear();
}

#[cfg(not(loom))]
fn scan_pending(pending: &mut Vec<Arc<BipartiteArena>>) {
    let mut i = 0;
    while i < pending.len() {
        let snapshot = pending.swap_remove(i);
        match Arc::try_unwrap(snapshot) {
            Ok(inner) => drop(inner),
            Err(snapshot) => {
                pending.push(snapshot);
                i += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::ArenaWriter;
    use std::time::Duration;

    #[test]
    fn try_unwrap_reclaims_unique_snapshots() {
        let mut reclaimer = SnapshotReclaimer::start();
        let snapshot = Arc::new(ArenaWriter::new().arena().clone());
        reclaimer.retire(snapshot);
        std::thread::sleep(Duration::from_millis(20));
        reclaimer.shutdown();
    }

    #[test]
    fn shutdown_does_not_wait_for_outstanding_readers() {
        let mut reclaimer = SnapshotReclaimer::start();
        let snapshot = Arc::new(ArenaWriter::new().arena().clone());
        let reader = snapshot.clone();
        reclaimer.retire(snapshot);
        reclaimer.shutdown();
        drop(reader);
    }
}
