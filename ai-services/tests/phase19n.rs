//! Phase 19N integration: the full adversarial audit must pass.

use noema_ai_services::security::run_security_audit;

#[test]
fn security_audit_all_checks_pass() {
    let results = run_security_audit();
    assert!(results.len() >= 28);
    for category in ["permissions", "privacy", "fuzz", "performance"] {
        assert!(
            results.iter().any(|r| r.category == category),
            "missing category {category}"
        );
    }
    let failures: Vec<_> = results.iter().filter(|r| !r.passed).collect();
    assert!(failures.is_empty(), "failures: {failures:#?}");
}
