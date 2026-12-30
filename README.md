# QuantumSafeSemanticNetwork

Adaptive semantic communication for robotic kinematic data, protected with post-quantum cryptography and sent over a priority-scheduled network.

Instead of sending raw motion data, a neural encoder compresses it, a reinforcement learning agent decides how much of the compressed representation to keep, and a scheduler decides which packet goes first.

## Pipeline

```
JIGSAWS kinematics
  -> semantic encoder (autoencoder, 16-dim latent)
  -> orchestration objective (rule-based)
  -> PPO picks retention: 25 / 50 / 75 / 100 %
  -> ML-KEM-768 + ML-DSA-65 + AES-256-GCM
  -> packet scheduling (DQN, EDF, priority or random)
  -> decoder -> reconstructed motion
```

The parts are built and evaluated separately; this is not a single deployable end-to-end system. In particular, the semantic RL reward does not model cryptographic overhead.

## Repository layout

| Path | Contents |
|------|----------|
| `semantic/` | Data loader, encoder, decoder, latent compression |
| `orchestration/` | Rule-based objective selection (not learned) |
| `rl/` | PPO and DQN environments, training, checkpoints, results |
| `crypto/` | ML-KEM, ML-DSA, AES-GCM, secure channel, benchmarks |
| `network/` | Event-driven Python network simulator and scenario generators |
| `evaluation/` | Latency, metrics and PQC overhead models |
| `dashboard/` | React + Vite dashboard for exploring results |
| `data/` | Not included: put your own copy of JIGSAWS here |

## Setup

```bash
git clone https://github.com/K-a-y-D-e-e/QuantumSafeSemanticNetwork.git
cd QuantumSafeSemanticNetwork
# then copy JIGSAWS into data/ (see Dataset below)
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install liboqs-python      # needed by crypto/, requires liboqs
```

## Usage

```bash
# Train the PPO compression policy
python train_semantic_rl.py --seed 42 --timesteps 10000

# Compare PPO with fixed-retention baselines
python evaluate_semantic_rl.py --seed 42

# Full comparison (3 seeds x 100 episodes)
python ai_vs_baseline_evaluation.py

# Tests
python -m pytest test_semantic_rl.py tests rl network crypto

# Dashboard
cd dashboard && npm install && npm run dev
```

## Results

From [`rl/results/ai_vs_baseline/report.md`](rl/results/ai_vs_baseline/report.md). Network figures come from the **Python simulator, not NS-3**.

| Configuration | Semantic quality | Mean latency (ms) | Deadline miss |
|---------------|-----------------:|------------------:|--------------:|
| Fixed 25% + EDF | 0.571 | 2.55 | 0.0% |
| Fixed 50% + EDF | 0.728 | 4.82 | 5.1% |
| Fixed 75% + EDF | 0.843 | 7.09 | 32.9% |
| PPO + EDF | 0.668 | 4.12 | 4.2% |
| PPO + orchestration + EDF | 0.684 | 4.39 | 5.5% |
| PPO + orchestration + DQN | 0.684 | 4.13 | 15.7% |

What this shows:

- Retention is a direct trade-off between reconstruction quality and latency.
- DQN lowers mean latency compared with EDF (4.13 vs 4.39 ms) but misses many more deadlines.
- Against the fixed 50% + EDF baseline, the full AI setup is 14% faster but has lower quality and more deadline misses.
- Orchestration improves quality slightly over PPO alone, at slightly higher latency.

## More documentation

- [Semantic RL components](SEMANTIC_RL.md)
- [RL handoff notes](HANDOFF_RL.md)
- [NS-3 handoff guide](NS3_HANDOFF.md)

## Dataset

This project uses the JHU-ISI Gesture and Skill Assessment Working Set (JIGSAWS). It is not included in this repository: request it from its official source, follow its terms of use, and place it in `data/`.

> Gao et al., "JHU-ISI Gesture and Skill Assessment Working Set (JIGSAWS): A Surgical Activity Dataset for Human Motion Modeling," M2CAI Workshop, 2014.
