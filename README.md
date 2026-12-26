# PPL-TSC

Code for **Discovering Programmatic Policies from Reinforcement Learning-Based Traffic Signal Controllers** (NeurIPS 2026).

This release implements **Tailored** distillation. Each source network and flow gets its own symbolic policy. Batch runs repeat that search independently. The paper’s Unified search is not included.

## Install

Linux x86_64, Python 3.10, a C++ toolchain, and `bubblewrap` are required.

```bash
bash scripts/setup_venv.sh
source .venv/bin/activate
```

## Train and distill

Run this MPLight example on Hangzhou1, flow 0 from the repository root. Only load checkpoints from trusted sources.

```bash
python train_teacher.py --teacher MPLight --scenario Hangzhou1 --flow 0 --output-dir outputs/teacher
python collect_teacher.py --teacher MPLight --scenario Hangzhou1 --flow 0 --checkpoint outputs/teacher/checkpoint.pth --output outputs/trajectory.jsonl.gz
python scripts/prepare_distillation.py --variant MPLight --trajectory outputs/trajectory.jsonl.gz --output-dir outputs/student
python configure_api.py
python run.py --config outputs/student/config.json
```

`configure_api.py` asks for your API address, model name and key, and saves them locally.
Keys are bound to the API host and port. Re-run setup when switching hosts or upgrading an older unbound key. For unattended use, set `LLM_API_KEY` and `LLM_API_KEY_HOST` together. Optional `LLM_EXTRA_HEADERS` also require `LLM_EXTRA_HEADERS_HOST`.
Distillation makes paid LLM requests. API setup sends no request unless `--test` is added.
Add `--dry-run` to `run.py` to check a configuration without calling the API.
`python scripts/check_environment.py` runs a local self-check without API calls.
Run records include source and input hashes for reproducibility.

For CoLight, FRAP, MPLight and TinyLight, use the teacher name as `--variant`.
For `--teacher EcoLight`, choose `EcoLight-original` (current vs. next phase), `EcoLight-native` (keep or switch using green/red vehicle totals) or `EcoLight-phase-selection` (all phases).

Search uses five candidates over five generations including initialization. CMA-ES uses a population of 20 for up to 20 iterations.
Configuration templates are in `configs/examples/`; all commands share `configs/traffic.json`.
Fitness is `ABF + exp(min(Delta, 0))`, with `Delta = (teacher_ATT - student_ATT) / (abs(teacher_ATT) + 1e-4)`.
Each source intersection and physical phase has an offset in [-0.5, 0.5].
The verifier tests sampled source states and boundary cases. Signed pressure is compared in increasing numerical order. Passing these checks does not guarantee safety or performance in every state.

## Evaluate

Replace `POLICY.json` with the generated `deployment_model*.json` path.
Changing `--flow` retains the formula, source statistics and calibrated offsets on the same network.

```bash
python evaluate.py --deployment POLICY.json --scenario Hangzhou1 --flow 1 --output outputs/evaluation.json
```

For a different network, export the formula and frozen source statistics. The export removes source intersection offsets. No target calibration is performed.

```bash
python scripts/export_formula_transfer.py --deployment POLICY.json --output outputs/transfer.json
python evaluate.py --deployment outputs/transfer.json --scenario Atlanta --flow 0 --steps 900 --output outputs/transfer_result.json
```

For teacher evaluation, `--protocol same_network` keeps each intersection’s own agent.
For cross-network comparisons with FRAP, MPLight and EcoLight, `--protocol source_agent0` copies source agent 0 to each compatible target intersection. Incompatible weights are rejected. See `python evaluate_teacher.py --help`.
Use `--help` on each command for additional options.

## Code

- `src/ppl_tsc/`: data contracts, LLM prompts, verification, search, calibration, and policy execution.
- `src/agent/`: the five DRL teachers and their training code.
- `src/env/` and `src/utilities/`: traffic environments and shared utilities.
- `configs/`: method and environment settings.
- `data/`: seven networks and five traffic flows per network.
- `CityFlow/`: simulator source and build dependencies.
- `scripts/`: installation, preparation, and transfer export.

No pretrained weights, collected trajectories, generated policies, or API keys are included.
See [third-party notices](THIRD_PARTY_NOTICES.md) for attribution and bundled licenses. Project, teacher code and dataset license terms remain unconfirmed.
