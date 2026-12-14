//! Manga Settings > Advanced > RAM cap (`MangaTranslator._block_if_over_cap`, `_init_ram_cap`,
//! `_get_process_rss_mb`, `_trim_working_set`, `_apply_windows_job_memory_limit`).
//!
//! Before reading a page, building its mask and inpainting it, the job waits while this process uses
//! more memory than the cap allows (`cap - max(64, min(256, cap / 4))`, never below the RSS at job start
//! plus the minimum floor), trimming the working set while it waits, and goes on in low-memory mode
//! after the gate timeout. Hard mode also puts the process in a Windows Job Object with that memory
//! limit (Windows only; elsewhere it falls back to soft, as PySide6 does).

use crate::manga_settings::MangaSettings;
use std::time::{Duration, Instant};

/// This process's resident memory in MB.
pub fn process_rss_mb() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        let line = status.lines().find(|l| l.starts_with("VmRSS:"))?;
        let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
        Some(kb / 1024)
    }
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("ps")
            .args(["-o", "rss=", "-p", &std::process::id().to_string()])
            .output()
            .ok()?;
        let kb: u64 = String::from_utf8_lossy(&out.stdout).trim().parse().ok()?;
        Some(kb / 1024)
    }
    #[cfg(windows)]
    {
        win::working_set_mb()
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
    {
        None
    }
}

/// `_trim_working_set`: hand unused pages back to the OS (Windows `EmptyWorkingSet`).
pub fn trim_working_set() {
    #[cfg(windows)]
    win::empty_working_set();
}

#[cfg(windows)]
mod win {
    use std::ffi::c_void;

    #[repr(C)]
    #[derive(Default)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }

    #[repr(C)]
    #[derive(Default)]
    struct IoCounters {
        counts: [u64; 6],
    }

    #[repr(C)]
    #[derive(Default)]
    struct BasicLimitInformation {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct ExtendedLimitInformation {
        basic: BasicLimitInformation,
        io: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    const CURRENT_PROCESS: isize = -1;
    const JOB_OBJECT_LIMIT_PROCESS_MEMORY: u32 = 0x100;
    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION: i32 = 9;

    fn kernel32() -> Option<libloading::Library> {
        unsafe { libloading::Library::new("kernel32.dll").ok() }
    }

    pub fn working_set_mb() -> Option<u64> {
        let lib = kernel32()?;
        unsafe {
            let f: libloading::Symbol<unsafe extern "system" fn(isize, *mut ProcessMemoryCounters, u32) -> i32> =
                lib.get(b"K32GetProcessMemoryInfo\0").ok()?;
            let mut c = ProcessMemoryCounters { cb: std::mem::size_of::<ProcessMemoryCounters>() as u32, ..Default::default() };
            let cb = c.cb;
            (f(CURRENT_PROCESS, &mut c, cb) != 0).then(|| (c.working_set_size / (1024 * 1024)) as u64)
        }
    }

    pub fn empty_working_set() {
        let Some(lib) = kernel32() else { return };
        unsafe {
            if let Ok(f) = lib.get::<unsafe extern "system" fn(isize) -> i32>(b"K32EmptyWorkingSet\0") {
                f(CURRENT_PROCESS);
            }
        }
    }

    /// `_apply_windows_job_memory_limit`: a Job Object with a per-process memory limit, holding this process.
    pub fn apply_job_memory_limit(cap_mb: u64) -> bool {
        let Some(lib) = kernel32() else { return false };
        unsafe {
            let Ok(create) = lib.get::<unsafe extern "system" fn(*const c_void, *const u16) -> isize>(b"CreateJobObjectW\0") else {
                return false;
            };
            let Ok(set) = lib.get::<unsafe extern "system" fn(isize, i32, *const c_void, u32) -> i32>(b"SetInformationJobObject\0") else {
                return false;
            };
            let Ok(assign) = lib.get::<unsafe extern "system" fn(isize, isize) -> i32>(b"AssignProcessToJobObject\0") else {
                return false;
            };
            let job = create(std::ptr::null(), std::ptr::null());
            if job == 0 {
                return false;
            }
            let mut info = ExtendedLimitInformation::default();
            info.basic.limit_flags = JOB_OBJECT_LIMIT_PROCESS_MEMORY;
            info.process_memory_limit = (cap_mb as usize).saturating_mul(1024 * 1024);
            let ok = set(
                job,
                JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                &info as *const ExtendedLimitInformation as *const c_void,
                std::mem::size_of::<ExtendedLimitInformation>() as u32,
            );
            ok != 0 && assign(job, CURRENT_PROCESS) != 0
        }
    }
}

/// The RAM gate of one manga job.
#[derive(Debug, Clone)]
pub struct RamGate {
    pub cap_mb: u64,
    pub mode: String,
    pub timeout: Duration,
    /// RSS at job start plus the minimum floor
    pub floor_mb: u64,
}

impl RamGate {
    /// `None` unless the RAM cap is enabled with a positive cap. Measures the baseline now.
    pub fn from_settings(s: &MangaSettings) -> Option<Self> {
        if !s.ram_cap_enabled || s.ram_cap_mb == 0 {
            return None;
        }
        let baseline = process_rss_mb().unwrap_or(0);
        Some(RamGate {
            cap_mb: s.ram_cap_mb,
            mode: s.ram_cap_mode.clone(),
            timeout: Duration::from_secs_f64(s.ram_gate_timeout_sec.max(2.0)),
            floor_mb: baseline + s.ram_min_floor_over_baseline_mb,
        })
    }

    /// The RSS the gate waits for.
    pub fn target_mb(&self) -> u64 {
        let margin = (self.cap_mb / 4).min(256).max(64);
        self.cap_mb.saturating_sub(margin).max(self.floor_mb)
    }

    /// `_init_ram_cap`: hard mode on Windows applies the Job Object limit; returns the warning PySide6
    /// logs when it falls back to soft.
    pub fn init(&mut self) -> Option<String> {
        if !self.mode.starts_with("hard") {
            return None;
        }
        #[cfg(windows)]
        {
            if win::apply_job_memory_limit(self.cap_mb) {
                return None;
            }
            self.mode = "soft".into();
            Some("⚠️ Failed to apply hard RAM cap; falling back to soft mode".into())
        }
        #[cfg(not(windows))]
        {
            self.mode = "soft".into();
            Some("⚠️ Hard RAM cap only supported on Windows; using soft mode".into())
        }
    }

    /// `_block_if_over_cap`: wait (trimming memory) until RSS is at or under the target, the timeout
    /// passes or `stopped` says so. `log(level, text)` gets PySide6's messages.
    pub async fn block_if_over_cap(&self, stage: &str, stopped: impl Fn() -> bool, log: impl Fn(&str, String)) {
        self.block_with(stage, process_rss_mb, stopped, log).await
    }

    async fn block_with(&self, stage: &str, rss: impl Fn() -> Option<u64>, stopped: impl Fn() -> bool, log: impl Fn(&str, String)) {
        let target = self.target_mb();
        let start = Instant::now();
        let mut waited = false;
        let mut last_log: Option<Instant> = None;
        loop {
            let now_rss = rss();
            if matches!(now_rss, Some(r) if r <= target) {
                break;
            }
            if start.elapsed() > self.timeout {
                log(
                    "warn",
                    format!(
                        "⌛ RAM gate timeout for {stage}: RSS={} MB, target={target} MB; proceeding in low-memory mode",
                        now_rss.map(|r| r.to_string()).unwrap_or_else(|| "None".into())
                    ),
                );
                break;
            }
            waited = true;
            if let Some(r) = now_rss {
                if last_log.map_or(true, |t| t.elapsed() > Duration::from_secs(3)) {
                    log("info", format!("⏳ Waiting for RAM drop: RSS={r} MB, target={target} MB ({stage})"));
                    last_log = Some(Instant::now());
                }
            }
            trim_working_set();
            if stopped() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        if waited {
            let now = rss().map(|r| r.to_string()).unwrap_or_else(|| "None".into());
            log("info", format!("🧹 Proceeding with {stage} (RSS now {now} MB; target {target} MB)"));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::sync::Mutex;

    fn gate(cap: u64, floor: u64, timeout_ms: u64) -> RamGate {
        RamGate { cap_mb: cap, mode: "soft".into(), timeout: Duration::from_millis(timeout_ms), floor_mb: floor }
    }

    #[test]
    fn target_keeps_a_margin_under_the_cap_and_respects_the_floor() {
        assert_eq!(gate(4096, 300, 0).target_mb(), 4096 - 256);
        assert_eq!(gate(200, 0, 0).target_mb(), 200 - 64);
        assert_eq!(gate(1000, 900, 0).target_mb(), 900);
    }

    #[test]
    fn reads_this_process_memory() {
        if cfg!(any(target_os = "linux", target_os = "macos", windows)) {
            assert!(process_rss_mb().is_some_and(|m| m > 0));
        }
    }

    #[tokio::test]
    async fn waits_until_memory_drops_then_times_out_when_it_does_not() {
        let logs = Mutex::new(Vec::<String>::new());
        let reads = Cell::new(0u32);
        // 5000 MB twice, then under the target
        let rss = || {
            reads.set(reads.get() + 1);
            Some(if reads.get() <= 2 { 5000 } else { 100 })
        };
        gate(4096, 0, 10_000).block_with("inpainting", rss, || false, |_, t| logs.lock().unwrap().push(t)).await;
        let got = logs.lock().unwrap().clone();
        assert!(got[0].starts_with("⏳ Waiting for RAM drop: RSS=5000 MB, target=3840 MB (inpainting)"));
        assert!(got.last().unwrap().starts_with("🧹 Proceeding with inpainting"));

        let logs = Mutex::new(Vec::<String>::new());
        gate(4096, 0, 0).block_with("mask creation", || Some(9000), || false, |l, t| logs.lock().unwrap().push(format!("{l}:{t}"))).await;
        assert!(logs.lock().unwrap().iter().any(|t| t.starts_with("warn:⌛ RAM gate timeout for mask creation")));
    }
}
