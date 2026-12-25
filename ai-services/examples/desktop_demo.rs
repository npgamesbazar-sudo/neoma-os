//! Phase 19M demo: serve the NOEMA desktop shell on loopback.
//!
//! Usage: cargo run --release --offline --example desktop_demo [port]
//! Then open http://127.0.0.1:8765/ in a browser.

use std::path::PathBuf;

use noema_ai_services::desktop::{serve, DesktopState};

fn main() {
    let port: u16 = std::env::args()
        .nth(1)
        .and_then(|arg| arg.parse().ok())
        .unwrap_or(8765);
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut state = DesktopState::new(&base.join(".models"));
    serve(&mut state, port).expect("serve desktop");
}
