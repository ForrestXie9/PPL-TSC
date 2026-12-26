# PPL-TSC

**Discovering Programmatic Policies from Reinforcement Learning-Based Traffic Signal Controllers** · NeurIPS 2026

PPL-TSC uses a language model to generate interpretable traffic signal rules, then scores them based on agreement with the teacher’s actions and average travel time in simulation.

## Installation

Run from the repository root on Linux x86_64 with Python 3.10, a C++ toolchain and `bubblewrap`.

```bash
bash scripts/setup_venv.sh
source .venv/bin/activate
python scripts/check_environment.py
```

## Quick start

Train MPLight on Hangzhou1, flow 0 and collect its decisions. Use only trusted checkpoints.

```bash
python train_teacher.py --teacher MPLight --scenario Hangzhou1 --flow 0 \
  --output-dir outputs/teacher
python collect_teacher.py --teacher MPLight --scenario Hangzhou1 --flow 0 \
  --checkpoint outputs/teacher/checkpoint.pth --output outputs/trajectory.jsonl.gz
```

Distill a symbolic policy from the trajectory. API settings are saved locally. The final command may incur API charges. Add `--dry-run` to check the configuration for free.

```bash
python scripts/prepare_distillation.py --variant MPLight \
  --trajectory outputs/trajectory.jsonl.gz --output-dir outputs/student
python configure_api.py
python run.py --config outputs/student/config.json
```

[Example configurations](configs/examples/) cover CoLight, FRAP, MPLight, TinyLight and three EcoLight variants.

## Evaluation

Replace `POLICY.json` with the generated `deployment_model*.json` path. Test on another flow of the same network with the learned offsets intact.

```bash
python evaluate.py --deployment POLICY.json --scenario Hangzhou1 --flow 1 \
  --output outputs/evaluation.json
```

For a new network, export the rule and frozen source statistics without intersection-specific offsets.

```bash
python scripts/export_formula_transfer.py --deployment POLICY.json --output outputs/transfer.json
python evaluate.py --deployment outputs/transfer.json --scenario Atlanta --flow 0 \
  --steps 900 --output outputs/transfer_result.json
```

[Teacher evaluation](evaluate_teacher.py) · [Third-party notices](THIRD_PARTY_NOTICES.md)
