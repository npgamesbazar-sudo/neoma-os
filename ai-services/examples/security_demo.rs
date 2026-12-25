//! Phase 19N demo: run the adversarial security audit and print
//! the scorecard. Exit code is non-zero if any check fails.

use noema_ai_services::security::run_security_audit;

fn main() {
    let results = run_security_audit();
    let mut current_category = "";
    let mut passed = 0usize;
    for result in &results {
        if result.category != current_category {
            current_category = result.category;
            println!("\n## {}", current_category.to_uppercase());
        }
        println!(
            "{} {} — {}",
            if result.passed { "PASS" } else { "FAIL" },
            result.name,
            result.detail
        );
        if result.passed {
            passed += 1;
        }
    }
    println!("\nSCORECARD: {passed}/{} checks passed", results.len());
    if passed != results.len() {
        std::process::exit(1);
    }
    println!("PHASE 19N SECURITY AUDIT PASS");
}
