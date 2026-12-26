# PPL-TSC

**Discovering Programmatic Policies from Reinforcement Learning-Based Traffic Signal Controllers** · NeurIPS 2026

This paper proposes PPL-TSC, a programming policy learning framework for discovering explicit and executable control rules from trained deep reinforcement learning (DRL) traffic signal controllers.

## Installation

Use Linux x86_64 with Python 3.10, a C++ toolchain and `bubblewrap`. Run all commands from the repository root.

```bash
bash scripts/setup_venv.sh
source .venv/bin/activate
python scripts/check_environment.py
```

## Quick start

In this example, the **teacher** is a trained MPLight controller. The **student** is an executable rule that PPL-TSC learns from MPLight’s decisions.

Train MPLight on Hangzhou1 using flow 0, then record the traffic conditions and signal choices at each decision step.

```bash
python train_teacher.py --teacher MPLight --scenario Hangzhou1 --flow 0 \
  --output-dir outputs/teacher
python collect_teacher.py --teacher MPLight --scenario Hangzhou1 --flow 0 \
  --checkpoint outputs/teacher/checkpoint.pth --output outputs/trajectory.jsonl.gz
```

Run PPL-TSC on the recorded data. `configure_api.py` saves your model settings locally. Add `--dry-run` to the last command to check the setup without paid API calls.

```bash
python scripts/prepare_distillation.py --variant MPLight \
  --trajectory outputs/trajectory.jsonl.gz --output-dir outputs/student
python configure_api.py
python run.py --config outputs/student/config.json
```

[Example configurations](configs/examples/) cover CoLight, FRAP, MPLight, TinyLight and three EcoLight variants.

## Evaluation

Compare the student and MPLight on a different traffic flow in Hangzhou1. Replace `POLICY.json` with the path to `deployment_model*.json` under `outputs/student/`. Use only trusted checkpoints.

```bash
python evaluate.py --deployment POLICY.json --scenario Hangzhou1 --flow 1 \
  --seed 42 --output outputs/student_result.json
python evaluate_teacher.py --checkpoint outputs/teacher/checkpoint.pth \
  --training-audit outputs/teacher/audit.json --protocol same_network \
  --scenario Hangzhou1 --flow 1 --seed 42 --output outputs/teacher_result.json
```

Compare average travel time in seconds (`avg_travel_time` for the student and `ATT` for MPLight). Lower is better.

To test the student in Atlanta, export the rule and its traffic statistics without the adjustments learned for individual intersections in Hangzhou1.

```bash
python scripts/export_formula_transfer.py --deployment POLICY.json --output outputs/transfer.json
python evaluate.py --deployment outputs/transfer.json --scenario Atlanta --flow 0 \
  --steps 900 --output outputs/transfer_result.json
```
