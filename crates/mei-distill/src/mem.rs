#[derive(Debug, Clone, Copy, Default)]
pub struct RssStats {
    #[allow(dead_code)]
    pub working_set_bytes: u64,
    pub peak_working_set_bytes: u64,
}

#[cfg(windows)]
mod win {
    use super::RssStats;
    use std::ffi::c_void;
    use std::mem::size_of;
    use std::os::windows::io::AsRawHandle;
    use std::process::Child;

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

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut c_void,
            ppsmem_counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }

    fn query_handle(handle: *mut c_void) -> Option<RssStats> {
        let mut pmc = ProcessMemoryCounters {
            cb: size_of::<ProcessMemoryCounters>() as u32,
            ..Default::default()
        };
        let ok = unsafe { K32GetProcessMemoryInfo(handle, &mut pmc, pmc.cb) };
        if ok != 0 {
            Some(RssStats {
                working_set_bytes: pmc.working_set_size as u64,
                peak_working_set_bytes: pmc.peak_working_set_size as u64,
            })
        } else {
            None
        }
    }

    pub fn self_rss() -> RssStats {
        let handle = unsafe { GetCurrentProcess() };
        query_handle(handle).unwrap_or_default()
    }

    pub fn child_rss(child: &Child) -> Option<RssStats> {
        query_handle(child.as_raw_handle() as *mut c_void)
    }
}

#[cfg(not(windows))]
mod win {
    use super::RssStats;
    use std::process::Child;

    pub fn self_rss() -> RssStats {
        RssStats::default()
    }

    pub fn child_rss(_child: &Child) -> Option<RssStats> {
        None
    }
}

pub use win::{child_rss, self_rss};
