feat(ai-services): merge former Nexus Phase 19 ecosystem into Noema

One OS: Noema. The permission-gated multimodal service layer
(15 services, model manager with SHA-256 verify/quarantine,
desktop assistant + Permission Center, adversarial security
audit 30/30) lands as noema-ai-services, host-side today,
contracts mapping onto ring-3 cells + capability gates.

- Consumes the v1.6 catalogue/router/model_store; no second
  registry or routing table.
- Default speech engines follow v1.7 licence-clean choices;
  Piper Nepali stays out of the default bundle.
- Weights never committed (.gitignore: .models, target/).
- Tests: 116/116 cargo test --offline at landing.
