# Workers

Python training/evaluation workers. Lands with **Phase 1**.

Planned layout per `PLAN.md` §Repository layout:

```
workers/
├── trainer-hf/         HuggingFace causal-LM / seq2seq / classification
├── trainer-sklearn/    classical ML backstop
├── trainer-diffusers/  image / video LoRA
└── evaluator/          eval runner (metrics + LLM-judge)
```

Each worker is a small Python process that speaks gRPC (over UDS on
single-box on-prem, or network gRPC in K8s) to the Rust
orchestrator. See `PLAN.md` §13.

Nothing here yet.
