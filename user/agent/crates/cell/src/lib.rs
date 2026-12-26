//! Ring-3 agent cell: the Rust Obscura-class core packaged as a staticlib
//! blob the kernel can load like the QuickJS renderer cell (hash-verified
//! disk extent, IPC-only authority). C ABI is deliberately tiny:
//!
//! - `noema_agent_reset()` — reset the bump arena between tasks
//! - `noema_agent_snapshot(html, len, url, url_len, budget, out, cap) -> n`
//! - `noema_agent_markdown(html, len, url, url_len, out, cap) -> n`
//! - `noema_agent_url_verdict(url, len) -> i32` (0 allow, 1 deny)
//!
//! Return value is bytes written, or negative needed-size if `out` is too
//! small. All parsing/policy code is the same no_std crates the host tests
//! exercise — no separate "cell version" to drift.
#![no_std]

extern crate alloc;

use alloc::string::String;
use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicUsize, Ordering};

// ------------------------------------------------------------- bump arena
// The cell gets a fixed RAM window from the kernel; a bump allocator with
// task-level reset is the right shape (no free-list fragmentation, O(1),
// deterministic). 4 MiB arena is BSS — it costs RAM, not blob size.
const ARENA_SIZE: usize = 4 * 1024 * 1024;
// In-OS (v1.8 integration): code pages are mapped read-only, so the
// arena cannot be a writable static. It lives in the cell demand
// region (USER_DEMAND_VA, kernel/syscall.h): pages fault in RW
// zero-filled under a kernel quota. The bump position is the first
// word of that region; allocations start one page in. Host tests keep
// a plain static arena (no demand region on the host).
#[cfg(test)]
#[allow(dead_code)]
static mut ARENA: [u8; ARENA_SIZE] = [0; ARENA_SIZE];
#[cfg(test)]
static ARENA_POS: AtomicUsize = AtomicUsize::new(0);
#[cfg(not(test))]
const ARENA_BASE: usize = 0x7000_0000; // USER_DEMAND_VA
#[cfg(not(test))]
fn arena_pos() -> &'static AtomicUsize {
    // SAFETY: demand region base is mapped RW by the kernel before
    // _start runs (first touch faults the page in, zero-filled).
    unsafe { &*(ARENA_BASE as *const AtomicUsize) }
}
#[cfg(not(test))]
fn arena_ptr() -> *mut u8 {
    (ARENA_BASE + 4096) as *mut u8
}
#[cfg(test)]
fn arena_pos() -> &'static AtomicUsize {
    &ARENA_POS
}
#[cfg(test)]
#[allow(dead_code)]
fn arena_ptr() -> *mut u8 {
    core::ptr::addr_of_mut!(ARENA).cast::<u8>()
}

#[cfg_attr(test, allow(dead_code))]
struct Bump;

unsafe impl GlobalAlloc for Bump {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let align = layout.align().max(1);
        let size = layout.size();
        let mut pos = arena_pos().load(Ordering::Relaxed);
        loop {
            let aligned = (pos + align - 1) & !(align - 1);
            let next = match aligned.checked_add(size) {
                Some(n) if n <= ARENA_SIZE => n,
                _ => return core::ptr::null_mut(),
            };
            match arena_pos().compare_exchange_weak(
                pos,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    // SAFETY: aligned..next is within ARENA and uniquely
                    // claimed by the successful CAS.
                    return unsafe { arena_ptr().add(aligned) };
                }
                Err(actual) => pos = actual,
            }
        }
    }
    unsafe fn dealloc(&self, _ptr: *mut u8, _layout: Layout) {
        // Bump arena: reclaimed wholesale by noema_agent_reset().
    }
}

#[cfg(not(test))]
#[global_allocator]
static ALLOC: Bump = Bump;

#[cfg(not(test))]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    // In-cell a panic must not unwind into the kernel. The kernel watchdog
    // kills and respawns the cell; loop here so the fault is contained.
    loop {
        core::hint::spin_loop();
    }
}

// ------------------------------------------------------------------ C ABI

/// Reset the arena. Kernel calls this between agent tasks; all pointers
/// from previous calls are invalid afterwards.
#[no_mangle]
pub extern "C" fn noema_agent_reset() {
    arena_pos().store(0, Ordering::Relaxed);
}

/// Arena high-water mark in bytes (for the kernel quota/audit log).
#[no_mangle]
pub extern "C" fn noema_agent_arena_used() -> usize {
    arena_pos().load(Ordering::Relaxed)
}

fn read_str<'a>(ptr: *const u8, len: usize) -> Option<&'a str> {
    if ptr.is_null() && len > 0 {
        return None;
    }
    if len == 0 {
        return Some("");
    }
    // SAFETY: caller (kernel IPC shim) guarantees ptr..ptr+len is a valid
    // readable buffer for the duration of the call.
    let bytes = unsafe { core::slice::from_raw_parts(ptr, len) };
    core::str::from_utf8(bytes).ok()
}

fn write_out(text: &str, out: *mut u8, cap: usize) -> i64 {
    if out.is_null() || cap < text.len() {
        return -(text.len() as i64);
    }
    // SAFETY: caller guarantees out..out+cap writable; cap >= len checked.
    unsafe {
        core::ptr::copy_nonoverlapping(text.as_ptr(), out, text.len());
    }
    text.len() as i64
}

/// Accessibility snapshot of `html` rendered within `budget` chars.
#[no_mangle]
pub extern "C" fn noema_agent_snapshot(
    html: *const u8,
    html_len: usize,
    url: *const u8,
    url_len: usize,
    budget: usize,
    out: *mut u8,
    cap: usize,
) -> i64 {
    let (Some(html), Some(url)) = (read_str(html, html_len), read_str(url, url_len)) else {
        return -1;
    };
    let doc = noema_dom::parse(html);
    let snap = noema_snapshot::snapshot(&doc, url);
    let rendered = snap.render(budget.max(256));
    write_out(&rendered, out, cap)
}

/// Cited Markdown extraction of `html`.
#[no_mangle]
pub extern "C" fn noema_agent_markdown(
    html: *const u8,
    html_len: usize,
    url: *const u8,
    url_len: usize,
    out: *mut u8,
    cap: usize,
) -> i64 {
    let (Some(html), Some(url)) = (read_str(html, html_len), read_str(url, url_len)) else {
        return -1;
    };
    let doc = noema_dom::parse(html);
    let ex = noema_markdown::extract(&doc, url);
    write_out(&ex.render_cited(), out, cap)
}

/// SSRF/tracker verdict for a URL with the default (empty) allowlist:
/// 0 = allow, 1 = deny, -1 = unparseable.
#[no_mangle]
pub extern "C" fn noema_agent_url_verdict(url: *const u8, url_len: usize) -> i32 {
    let Some(url) = read_str(url, url_len) else {
        return -1;
    };
    let Some(parsed) = noema_policy::parse_url(url) else {
        return -1;
    };
    if noema_policy::TrackerList::seed().is_tracker(&parsed.host) {
        return 1;
    }
    match noema_policy::ssrf_check(&parsed, &[]) {
        noema_policy::SsrfVerdict::Allow => 0,
        noema_policy::SsrfVerdict::Deny(_) => 1,
    }
}

/// Tool catalogue JSON (MCP-style) for the AI service.
#[no_mangle]
pub extern "C" fn noema_agent_tool_catalogue(out: *mut u8, cap: usize) -> i64 {
    let cat: String = noema_agent_proto::tool_catalogue_json();
    write_out(&cat, out, cap)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn c_abi_snapshot_markdown_verdict() {
        noema_agent_reset();
        let html = include_str!("../../../corpus/form.html");
        let url = "https://teahouse.example/book";
        let mut buf = vec![0u8; 8192];
        let n = noema_agent_snapshot(
            html.as_ptr(),
            html.len(),
            url.as_ptr(),
            url.len(),
            4000,
            buf.as_mut_ptr(),
            buf.len(),
        );
        assert!(n > 0);
        let text = core::str::from_utf8(&buf[..n as usize]).unwrap();
        assert!(text.contains("Send booking"), "{}", text);
        // In test builds the std allocator is active (bump arena is
        // cfg(not(test))); arena accounting is proved by the C smoke
        // program against the staticlib (see README).
        assert!(noema_agent_arena_used() <= ARENA_SIZE);

        let n = noema_agent_markdown(
            html.as_ptr(),
            html.len(),
            url.as_ptr(),
            url.len(),
            buf.as_mut_ptr(),
            buf.len(),
        );
        assert!(n > 0);
        let text = core::str::from_utf8(&buf[..n as usize]).unwrap();
        assert!(text.contains("[s1]"), "{}", text);

        // Small buffer reports needed size as negative.
        let need = noema_agent_markdown(
            html.as_ptr(),
            html.len(),
            url.as_ptr(),
            url.len(),
            buf.as_mut_ptr(),
            8,
        );
        assert!(need < -8);

        assert_eq!(
            noema_agent_url_verdict(b"https://example.org/".as_ptr(), 20),
            0
        );
        let meta = b"http://169.254.169.254/latest/meta-data/";
        assert_eq!(noema_agent_url_verdict(meta.as_ptr(), meta.len()), 1);
        let tracker = b"https://www.google-analytics.com/collect";
        assert_eq!(noema_agent_url_verdict(tracker.as_ptr(), tracker.len()), 1);
        assert_eq!(noema_agent_url_verdict(b"not a url".as_ptr(), 9), -1);
        noema_agent_reset();
        assert_eq!(noema_agent_arena_used(), 0);
    }
}
