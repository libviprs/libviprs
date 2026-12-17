use libviprs::{Kernel, PixelFormat, Precision, Raster};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

struct Peak;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static HIGH: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Peak {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let now = LIVE.fetch_add(layout.size(), Ordering::SeqCst) + layout.size();
        HIGH.fetch_max(now, Ordering::SeqCst);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Ordering::SeqCst);
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Peak = Peak;

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1901_integer_conv_on_u8_scratch_is_the_fixed_path_row_slots() {
    let (w, h) = (4096u32, 64u32);
    let data: Vec<u8> = (0..w * h).map(|i| (i % 251) as u8).collect();
    let image = Raster::new(w, h, PixelFormat::Gray8, data).unwrap();
    let kernel = Kernel {
        data: vec![vec![1.0; 5]; 5],
        scale: 25.0,
    };
    let output = (w * h) as usize;
    let before = LIVE.load(Ordering::SeqCst);
    HIGH.store(before, Ordering::SeqCst);
    let out = image.try_conv(&kernel, Precision::Integer).unwrap();
    let scratch = HIGH.load(Ordering::SeqCst) - before - output;
    assert_eq!(out.data().len(), output);
    assert!(
        scratch < 5 * 4096 * 2,
        "scratch above the output was {scratch} bytes, the fixed path keeps five u8 row slots"
    );
}
