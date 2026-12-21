//! Windows process RSS (`K32GetProcessMemoryInfo`) and zero-copy read-only file mapping.

use std::io;
use std::path::Path;

#[derive(Debug, Clone, Copy, Default)]
pub struct RssStats {
    pub working_set_bytes: u64,
    pub peak_working_set_bytes: u64,
}

#[cfg(windows)]
mod win {
    use super::RssStats;
    use std::ffi::c_void;
    use std::fs::File;
    use std::io;
    use std::mem::size_of;
    use std::os::windows::io::AsRawHandle;
    use std::path::Path;
    use std::ptr;
    use std::slice;

    const PAGE_READONLY: u32 = 0x02;
    const FILE_MAP_READ: u32 = 0x0004;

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
        fn CreateFileMappingW(
            h_file: *mut c_void,
            lp_file_mapping_attributes: *mut c_void,
            fl_protect: u32,
            dw_maximum_size_high: u32,
            dw_maximum_size_low: u32,
            lp_name: *const u16,
        ) -> *mut c_void;
        fn MapViewOfFile(
            h_file_mapping_object: *mut c_void,
            dw_desired_access: u32,
            dw_file_offset_high: u32,
            dw_file_offset_low: u32,
            dw_number_of_bytes_to_map: usize,
        ) -> *mut c_void;
        fn UnmapViewOfFile(lp_base_address: *const c_void) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }

    pub fn self_rss() -> RssStats {
        let mut pmc = ProcessMemoryCounters {
            cb: size_of::<ProcessMemoryCounters>() as u32,
            ..Default::default()
        };
        let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) };
        if ok != 0 {
            RssStats {
                working_set_bytes: pmc.working_set_size as u64,
                peak_working_set_bytes: pmc.peak_working_set_size as u64,
            }
        } else {
            RssStats::default()
        }
    }

    /// Zero-copy read-only memory-mapped file on Windows.
    pub struct MmapFile {
        _file: File,
        mapping: *mut c_void,
        ptr: *const u8,
        len: usize,
    }

    unsafe impl Send for MmapFile {}
    unsafe impl Sync for MmapFile {}

    impl MmapFile {
        pub fn open(path: &Path) -> io::Result<Self> {
            let file = File::open(path)?;
            let len = file.metadata()?.len() as usize;
            if len == 0 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "empty file"));
            }
            let mapping = unsafe {
                CreateFileMappingW(
                    file.as_raw_handle() as *mut c_void,
                    ptr::null_mut(),
                    PAGE_READONLY,
                    0,
                    0,
                    ptr::null(),
                )
            };
            if mapping.is_null() {
                return Err(io::Error::last_os_error());
            }
            let ptr = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, len) };
            if ptr.is_null() {
                unsafe { CloseHandle(mapping) };
                return Err(io::Error::last_os_error());
            }
            Ok(Self {
                _file: file,
                mapping,
                ptr: ptr as *const u8,
                len,
            })
        }

        #[inline]
        pub fn as_slice(&self) -> &[u8] {
            unsafe { slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    impl Drop for MmapFile {
        fn drop(&mut self) {
            unsafe {
                if !self.ptr.is_null() {
                    UnmapViewOfFile(self.ptr as *const c_void);
                }
                if !self.mapping.is_null() {
                    CloseHandle(self.mapping);
                }
            }
        }
    }
}

#[cfg(not(windows))]
mod win {
    use super::RssStats;
    use std::fs;
    use std::io;
    use std::path::Path;

    pub fn self_rss() -> RssStats {
        RssStats::default()
    }

    pub struct MmapFile {
        data: Vec<u8>,
    }

    impl MmapFile {
        pub fn open(path: &Path) -> io::Result<Self> {
            Ok(Self {
                data: fs::read(path)?,
            })
        }

        #[inline]
        pub fn as_slice(&self) -> &[u8] {
            &self.data
        }
    }
}

pub use win::{self_rss, MmapFile};

pub fn open_mmap(path: &Path) -> io::Result<MmapFile> {
    MmapFile::open(path)
}
