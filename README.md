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

## Layout

```
robotic_orchestrator/
    env.py                    orchestration environment: multi-agent task graphs,
                              action masking, rollback, curriculum tiers
    model.py                  orchestrator brain: graph attention encoder + GRU core
                              + hierarchical policy + value head
    expert.py                 scripted expert policy (imitation bootstrap + baseline)
    worldmodel.py             world model predicting action outcomes
    counterfactual.py         counterfactual planning over the world model
    train.py                  training loop: imitation warmup, then PPO with curriculum
    distill_dataset.py        distillation dataset construction from trained episodes
    inmodel_consolidation.py  proof of methodology: consolidate the dataset into a
                              language model's weights via the real trainer
```

## Usage

Install in editable mode and run the pipeline stages as modules:

```
pip install -e .
python -m robotic_orchestrator.train              # imitation warmup + PPO
python -m robotic_orchestrator.distill_dataset    # build the distillation dataset
python -m robotic_orchestrator.inmodel_consolidation
```

`inmodel_consolidation` uses the trainer machinery from the companion
[robotic-training](https://github.com/Thinking-LabsHQ/robotic-training) repository;
clone it alongside this one or point the `ROBOTIC_TRAINING` environment variable
at its `code/` directory.

## License

MIT. Built by ThinkingLabs.
