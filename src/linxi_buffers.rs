//! Let macOS release large scratch buffers when an utterance finishes.
//! Small allocations, unusual alignments and other worker modes use System.
use std::{
    alloc::{GlobalAlloc, Layout, System},
    ptr,
    sync::atomic::{AtomicU8, Ordering::Relaxed},
};

const UNDECIDED: u8 = 0;
const SYSTEM: u8 = 1;
const LINXI: u8 = 2;
const THRESHOLD: usize = 128 * 1024;

struct Buffers(AtomicU8);

#[global_allocator]
static BUFFERS: Buffers = Buffers(AtomicU8::new(UNDECIDED));

pub fn enable() {
    BUFFERS.select(LINXI);
}

impl Buffers {
    // Commit once, before the first eligible allocation. If any such allocation
    // preceded Linxi startup, keep System for the lifetime of this process.
    // No pointer metadata, locks or allocations inside the allocator.
    fn select(&self, mode: u8) -> u8 {
        match self.0.compare_exchange(UNDECIDED, mode, Relaxed, Relaxed) {
            Ok(_) => mode,
            Err(old) => old,
        }
    }

    fn mapped(&self, layout: Layout) -> bool {
        layout.size() >= THRESHOLD && layout.align() <= 4096 && self.select(SYSTEM) == LINXI
    }
}

// SAFETY: A given Layout always selects the same allocator. Anonymous mappings
// start zeroed and page-aligned (at least 4 KiB on both supported macOS CPUs).
// The caller supplies the same non-zero layout on deallocation.
unsafe impl GlobalAlloc for Buffers {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if !self.mapped(layout) {
            return unsafe { System.alloc(layout) };
        }
        let p = unsafe {
            libc::mmap(
                ptr::null_mut(),
                layout.size(),
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_ANON | libc::MAP_PRIVATE,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            ptr::null_mut()
        } else {
            p.cast()
        }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if self.mapped(layout) {
            unsafe { self.alloc(layout) }
        } else {
            unsafe { System.alloc_zeroed(layout) }
        }
    }

    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        if self.mapped(layout) {
            unsafe {
                libc::munmap(p.cast(), layout.size());
            }
        } else {
            unsafe {
                System.dealloc(p, layout);
            }
        }
    }

    unsafe fn realloc(&self, p: *mut u8, old: Layout, size: usize) -> *mut u8 {
        // SAFETY: GlobalAlloc::realloc requires a valid new size for this alignment.
        let new = unsafe { Layout::from_size_align_unchecked(size, old.align()) };
        if !self.mapped(old) && !self.mapped(new) {
            return unsafe { System.realloc(p, old, size) };
        }
        let dst = unsafe { self.alloc(new) };
        if !dst.is_null() {
            // SAFETY: The old allocation is live and disjoint from dst. On
            // allocation failure it must remain valid and unchanged.
            unsafe {
                ptr::copy_nonoverlapping(p, dst, old.size().min(size));
                self.dealloc(p, old);
            }
        }
        dst
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_preexisting_large_buffer_locks_in_system_allocations() {
        let allocator = Buffers(AtomicU8::new(UNDECIDED));
        let large = Layout::from_size_align(THRESHOLD, 4).unwrap();
        assert!(!allocator.mapped(large));
        assert_eq!(allocator.select(LINXI), SYSTEM);
        assert!(!allocator.mapped(large));
    }

    #[test]
    fn crossing_the_threshold_preserves_data_in_both_directions() {
        let allocator = Buffers(AtomicU8::new(UNDECIDED));
        let small = Layout::from_size_align(128, 64).unwrap();
        let large = Layout::from_size_align(THRESHOLD + 1, 64).unwrap();
        assert!(!allocator.mapped(small));
        assert_eq!(allocator.select(LINXI), LINXI);
        assert!(allocator.mapped(large));
        assert!(!allocator.mapped(Layout::from_size_align(THRESHOLD, 8192).unwrap()));
        // SAFETY: Every successful allocation is checked for null and only
        // accessed within its layout, up to its reallocation/deallocation.
        unsafe {
            let p = allocator.alloc_zeroed(large);
            assert!(!p.is_null());
            assert_eq!(p.addr() % large.align(), 0);
            assert!(
                std::slice::from_raw_parts(p, large.size())
                    .iter()
                    .all(|&x| x == 0)
            );
            p.write_bytes(42, small.size());
            let p = allocator.realloc(p, large, small.size());
            assert!(!p.is_null());
            let p = allocator.realloc(p, small, large.size());
            assert!(!p.is_null());
            assert!(
                std::slice::from_raw_parts(p, small.size())
                    .iter()
                    .all(|&x| x == 42)
            );
            allocator.dealloc(p, large);
        }
    }
}
