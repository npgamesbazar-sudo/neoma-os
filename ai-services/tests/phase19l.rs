//! Phase 19L integration: detection is honest on this machine.

use noema_ai_services::inference::{plan_execution, AcceleratorInventory, Provider};
use noema_ai_services::registry::ModelType;

#[test]
fn detection_never_invents_accelerators() {
    let inventory = AcceleratorInventory::detect();
    assert!(inventory.has(Provider::Cpu));
    assert!(inventory.cpu_cores >= 1);
    // Provider claims must match device evidence.
    if inventory.has(Provider::Cuda) {
        assert!(inventory.gpu_present);
    }
    if inventory.has(Provider::OpenVino) {
        assert!(inventory.npu_present);
    }
    let plan = plan_execution(ModelType::Language, &inventory, true, 1);
    assert_eq!(plan.fallback_chain.last(), Some(&Provider::Cpu));
    assert!(!plan.fallback_chain.contains(&Provider::Cloud));
}
