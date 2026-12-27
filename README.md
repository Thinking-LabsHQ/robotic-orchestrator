# robotic-orchestrator

The inner conductor: orchestration machinery that coordinates the model's own
improvement processes — counterfactual evaluation, expert distillation, in-model
consolidation and world-model based training episodes.

## Contents

- `counterfactual.py` — counterfactual episode evaluation
- `distill_dataset.py` — expert distillation dataset construction
- `env.py` / `worldmodel.py` — orchestration environment and world model
- `expert.py` / `model.py` / `train.py` — expert policies and training loop
- `inmodel_consolidation.py` — consolidation executed inside the model artifact

## License

MIT. Built by ThinkingLabs.
