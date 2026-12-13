//! Native RGB24 encoding for opaque studio previews.

use super::Framebuffer;
use std::ffi::{c_int, c_void};
use std::ptr::NonNull;

unsafe extern "C" {
    fn fjpeg_ctx_create() -> *mut c_void;
    fn fjpeg_ctx_destroy(ctx: *mut c_void);
    fn sculta_jpeg_capacity(width: c_int, height: c_int) -> usize;
    fn sculta_jpeg_encode(
        ctx: *mut c_void,
        rgb: *const u8,
        width: c_int,
        height: c_int,
        out: *mut u8,
        capacity: usize,
        length: *mut usize,
    ) -> c_int;
}

struct Encoder(NonNull<c_void>);

impl Drop for Encoder {
    fn drop(&mut self) {
        // SAFETY: The thread-local encoder owns this non-null context exclusively.
        unsafe { fjpeg_ctx_destroy(self.0.as_ptr()) }
    }
}

thread_local! {
    // SAFETY: The constructor has no prerequisites and returns null on failure.
    static ENCODER: Option<Encoder> = NonNull::new(unsafe { fjpeg_ctx_create() }).map(Encoder);
}

pub(super) fn encode(fb: &Framebuffer) -> Result<Vec<u8>, String> {
    if !fb.alpha.is_empty() {
        return Err("JPEG cannot preserve transparency".into());
    }
    let (w, h) = (fb.w, fb.h);
    if !(1..=2048).contains(&w) || !(1..=2048).contains(&h) || fb.rgb.len() != w * h * 3 {
        return Err("invalid JPEG framebuffer dimensions".into());
    }
    let (w, h) = (w as c_int, h as c_int);
    ENCODER.with(|encoder| {
        let ctx = encoder.as_ref().ok_or("JPEG encoder allocation failed")?;
        // SAFETY: Both dimensions are in the supported range.
        let capacity = unsafe { sculta_jpeg_capacity(w, h) };
        let mut output = Vec::with_capacity(capacity);
        let mut len = 0;
        // SAFETY: The input contains exactly h tightly packed RGB24 rows. The
        // context is confined to this thread and the synchronous encoder has
        // no callbacks. It writes at most capacity bytes and reports overflow.
        let rc = unsafe {
            sculta_jpeg_encode(
                ctx.0.as_ptr(),
                fb.rgb.as_ptr(),
                w,
                h,
                output.as_mut_ptr(),
                capacity,
                &mut len,
            )
        };
        if rc != 0 || len == 0 || len > capacity {
            return Err(format!("JPEG encoding failed (fastlibjpeg {rc})"));
        }
        // SAFETY: A successful encode initialized the first len bytes.
        unsafe { output.set_len(len) };
        Ok(output)
    })
}
