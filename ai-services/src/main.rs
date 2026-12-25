//! Phase 19A demo: runs the spec's own example —
//! "What is happening in front of my camera?" — through the real
//! permission/IPC path with a simulated camera service, and shows
//! denial before consent, success after, and instant revocation.
//!
//! The camera service here is a stub that returns a labelled
//! simulated frame reference. No camera hardware is touched and no
//! model runs; that is Phase 19E/19I work and is not claimed here.

use noema_ai_services::ipc::{Envelope, MessageKind, Payload, Priority};
use noema_ai_services::registry::{catalogue, ServiceId};
use noema_ai_services::{MessageBus, Permission};

fn main() {
    println!("NOEMA OS Phase 19A — multimodal architecture & IPC contracts");
    println!("Service catalogue ({} services):", catalogue().len());
    for d in catalogue() {
        println!(
            "  {:26} in={:?} out={:?} perms={:?} offline={} lands={}",
            d.id.name(),
            d.inputs,
            d.outputs,
            d.required_permissions
                .iter()
                .map(|p| p.name())
                .collect::<Vec<_>>(),
            d.offline_capable,
            d.implemented_in_phase
        );
    }
    println!();

    let mut bus = MessageBus::new([0x4E; 32]); // demo key; real key lives in noema-ai-security
    bus.register(
        ServiceId::Camera.code(),
        Box::new(|env| {
            Ok(Some(Envelope {
                message_id: env.message_id + 1000,
                correlation_id: env.message_id,
                source: env.destination,
                destination: env.source,
                kind: MessageKind::Response,
                priority: Priority::Realtime,
                deadline_tick: 0,
                required_permission: None,
                payload: Payload::SharedBuffer {
                    handle: 1,
                    len: 640 * 480 * 3,
                    sha256: noema_ai_services::sha256::sha256(b"simulated-frame"),
                    media_type: "image/rgb24;w=640;h=480;simulated=true".into(),
                },
            }))
        }),
    );

    let token = bus.issue_token(ServiceId::Multimodal.code(), &[Permission::Camera], 10_000);
    let ask = Envelope {
        message_id: 1,
        correlation_id: 0,
        source: ServiceId::Multimodal.code(),
        destination: ServiceId::Camera.code(),
        kind: MessageKind::Request,
        priority: Priority::Realtime,
        deadline_tick: 0,
        required_permission: Some(Permission::Camera),
        payload: Payload::Text("What is happening in front of my camera?".into()),
    };

    // 1. No user grant yet: denied, even with a valid token.
    match bus.dispatch(&token, &ask) {
        Err(e) => println!("[1] before consent  -> DENIED as required: {e}"),
        Ok(_) => panic!("camera dispatch succeeded without a user grant"),
    }

    // 2. Grant attempt without user confirmation: refused.
    assert!(bus
        .grant(ServiceId::Multimodal.code(), Permission::Camera, false, None, 10_000)
        .is_err());
    println!("[2] unconfirmed grant -> REFUSED as required (sensitive permission)");

    // 3. User confirms: grant + sensor session + indicator + dispatch.
    bus.grant(ServiceId::Multimodal.code(), Permission::Camera, true, None, 10_000)
        .unwrap();
    bus.grant(ServiceId::Camera.code(), Permission::Camera, true, None, 10_000)
        .unwrap();
    bus.start_sensor_session(ServiceId::Camera.code(), Permission::Camera)
        .unwrap();
    println!(
        "[3] user confirmed  -> indicators visible: {:?}",
        bus.active_indicators()
            .iter()
            .map(|p| p.name())
            .collect::<Vec<_>>()
    );
    let reply = bus
        .dispatch(&token, &ask)
        .expect("dispatch after grant")
        .expect("camera reply");
    println!("[4] camera reply    -> {:?}", reply.payload);

    // Wire-format roundtrip of the same request.
    let wire = ask.encode().expect("encode");
    assert_eq!(Envelope::decode(&wire).expect("decode"), ask);
    println!("[5] IPC wire format -> {} bytes, roundtrip OK", wire.len());

    // 4. Revoke: session, indicator, and routing all stop immediately.
    bus.revoke(ServiceId::Camera.code(), Permission::Camera);
    bus.revoke(ServiceId::Multimodal.code(), Permission::Camera);
    assert!(bus.active_indicators().is_empty());
    assert!(bus.dispatch(&token, &ask).is_err());
    println!("[6] after revoke    -> indicator off, dispatch DENIED again");

    assert!(bus.audit.verify_chain());
    println!(
        "[7] audit log       -> {} entries, hash chain verifies",
        bus.audit.entries().len()
    );
    for e in bus.audit.entries() {
        println!("      #{} tick={} actor={} {} — {}", e.seq, e.tick, e.actor, e.action, e.detail);
    }
    println!("\nPHASE 19A DEMO PASS");
}
