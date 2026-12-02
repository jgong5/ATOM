// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! A recorded real run's early handoffs (ATOM #3773 + #3976), stamped on the
//! router.
//!
//! With `ATOM_COMPASS_ROUTER_STAMPS` naming a file, the router keeps a line
//! `<ns> <kind> <transfer id>` for each point of an early-handoff relay, on
//! this host's `CLOCK_MONOTONIC` (the clock every Compass record stamps with
//! Python's `time.monotonic_ns`), in memory, and writes them to that file once
//! its server has stopped ([`write`]); nothing is written while it serves.
//! The kinds, keyed by the `transfer_id` P's line 1 names:
//!
//! - `l1`: P's line 1, the handoff, read and parsed;
//! - `d`: decode's request, built from it, about to be sent;
//! - `l2`: the wait for P's line 2, the prefill's end, over (its body ended
//!   after it, or it failed);
//! - `drop`: P's load guard dropped, so placement no longer counts P's load.
//!
//! Unset, nothing is kept and each call returns at once. A simulated run's
//! router (`compass_router`) prices these points on its clock and never sets
//! it. `atom.compass.fit.handoff` and `compass fit host`'s relay pairing read
//! the file.

use std::{future::Future, io::Write, sync::OnceLock};

use serde_json::Value;

pub const STAMPS_ENV: &str = "ATOM_COMPASS_ROUTER_STAMPS";

/// The lines kept, and the file they go to.
pub struct Stamps {
    path: String,
    lines: parking_lot::Mutex<Vec<(u64, &'static str, String)>>,
}

impl Stamps {
    pub fn new(path: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            lines: parking_lot::Mutex::new(Vec::new()),
        }
    }

    /// Keep a line of `kind` for `key`, stamped now.
    pub fn stamp(&self, kind: &'static str, key: &str) {
        let now = monotonic_ns();
        self.lines.lock().push((now, kind, key.to_owned()));
    }

    /// Write the lines kept so far, whole, to the file, through a `.part`
    /// file renamed over it.
    pub fn write(&self) -> std::io::Result<()> {
        let lines = std::mem::take(&mut *self.lines.lock());
        let part = format!("{}.part", self.path);
        let mut file = std::io::BufWriter::new(std::fs::File::create(&part)?);
        for (ns, kind, key) in &lines {
            writeln!(file, "{ns} {kind} {key}")?;
        }
        file.flush()?;
        drop(file);
        std::fs::rename(&part, &self.path)
    }
}

static STAMPS: OnceLock<Option<Stamps>> = OnceLock::new();

fn stamps() -> Option<&'static Stamps> {
    STAMPS
        .get_or_init(|| {
            std::env::var(STAMPS_ENV)
                .ok()
                .filter(|path| !path.is_empty())
                .map(Stamps::new)
        })
        .as_ref()
}

/// This host's `CLOCK_MONOTONIC` in ns.
pub fn monotonic_ns() -> u64 {
    #[repr(C)]
    struct Timespec {
        tv_sec: i64,
        tv_nsec: i64,
    }
    extern "C" {
        fn clock_gettime(clock: i32, tp: *mut Timespec) -> i32;
    }
    const CLOCK_MONOTONIC: i32 = 1;
    let mut ts = Timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a valid `struct timespec` (64-bit Linux) for the call.
    unsafe { clock_gettime(CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

/// The key of P's answer `body` (its `kv_transfer_params.transfer_id`) when
/// the router stamps; None otherwise, and for an answer that names none.
pub fn key(body: &Value) -> Option<String> {
    stamps()?;
    let params = body.get("kv_transfer_params").unwrap_or(body);
    params
        .get("transfer_id")
        .and_then(Value::as_str)
        .map(str::to_owned)
}

/// Stamp `kind` for `key`, where the router stamps and there is a key.
pub fn stamp(kind: &'static str, key: Option<&str>) {
    if let (Some(stamps), Some(key)) = (stamps(), key) {
        stamps.stamp(kind, key);
    }
}

/// `done`, stamped `l2` for `key` when it is over.
pub async fn line_two<T>(done: impl Future<Output = T>, key: Option<String>) -> T {
    let out = done.await;
    stamp("l2", key.as_deref());
    out
}

/// P's load `guard`, stamped `drop` for `key` once it is dropped.
pub fn guard(guard: Box<dyn Send>, key: Option<String>) -> Box<dyn Send> {
    match key {
        Some(key) => Box::new(Guard {
            guard: Some(guard),
            key,
        }),
        None => guard,
    }
}

struct Guard {
    guard: Option<Box<dyn Send>>,
    key: String,
}

impl Drop for Guard {
    fn drop(&mut self) {
        drop(self.guard.take());
        stamp("drop", Some(&self.key));
    }
}

/// Write the lines kept to the file `ATOM_COMPASS_ROUTER_STAMPS` names, once
/// the server has stopped; nothing where it is unset.
pub fn write() {
    if let Some(stamps) = stamps() {
        if let Err(error) = stamps.write() {
            tracing::error!("{STAMPS_ENV}: writing {}: {error}", stamps.path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_are_written_whole_in_the_order_kept_on_the_monotonic_clock() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("router.stamps");
        let stamps = Stamps::new(path.to_str().unwrap());
        let before = monotonic_ns();
        stamps.stamp("l1", "early-a");
        stamps.stamp("d", "early-a");
        stamps.write().unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<Vec<&str>> = text.lines().map(|l| l.split(' ').collect()).collect();
        assert_eq!(lines.len(), 2);
        assert_eq!((lines[0][1], lines[0][2]), ("l1", "early-a"));
        assert_eq!((lines[1][1], lines[1][2]), ("d", "early-a"));
        let ns: Vec<u64> = lines.iter().map(|l| l[0].parse().unwrap()).collect();
        assert!(before <= ns[0] && ns[0] <= ns[1] && ns[1] <= monotonic_ns());
        assert!(!dir.path().join("router.stamps.part").exists());
    }

    #[test]
    fn the_monotonic_clock_is_the_one_python_reads() {
        // Python's `time.monotonic_ns` is CLOCK_MONOTONIC, as std's Instant is
        // on Linux: an Instant taken between two reads lies between them.
        let a = monotonic_ns();
        let instant = std::time::Instant::now();
        let b = monotonic_ns();
        let debug = format!("{instant:?}");
        let secs: u64 = debug
            .split("tv_sec: ")
            .nth(1)
            .and_then(|s| s.split(',').next())
            .and_then(|s| s.trim().parse().ok())
            .expect("Instant's Debug names tv_sec on Linux");
        assert!(a / 1_000_000_000 <= secs && secs <= b / 1_000_000_000);
    }
}
