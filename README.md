# robotic-orchestrator

The inner conductor: orchestration machinery that coordinates the model's own
improvement processes. Where the memory system handles persistence, the
orchestrator handles directed self-improvement — evaluating behavior
counterfactually, distilling expert episodes, and scheduling consolidation.

## Position in the architecture

```mermaid
flowchart TD
    subgraph the Robotic architecture
        MEM[memory system<br/>visitor-runtime + memory-tools] 
        ORC[orchestrator<br/>this repository]
        TRN[training<br/>robotic-training]
    end
    EP[episodes: successes and failures] --> ORC
    ORC -->|counterfactual evaluation| CF{what should have happened?}
    CF -->|correction signal| DST[distillation dataset]
    DST --> TRN
    ORC -->|consolidation scheduling| MEM
    MEM -->|ledger state| ORC
```

## Components

| File | Role |
|---|---|
| `counterfactual.py` | counterfactual episode evaluation — comparing what the model did against what it should have done |
| `distill_dataset.py` | expert distillation dataset construction |
| `inmodel_consolidation.py` | consolidation executed inside the model artifact |
| `env.py` / `worldmodel.py` | orchestration environment and world model |
| `expert.py` / `model.py` / `train.py` | expert policies and training loop |

## License

MIT. Built by ThinkingLabs.
