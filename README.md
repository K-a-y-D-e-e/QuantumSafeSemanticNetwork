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
| `rl/` | PPO and DQN agents, environments, DQN training and evaluation |
| `crypto/` | ML-KEM, ML-DSA, AES-GCM, secure channel, classical baselines |
| `network/` | Event-driven Python network simulator and scenario generators |
| `evaluation/` | PQC overhead model |
| `scripts/` | Experiment, analysis, figure and benchmark entry points |
| `examples/` | Small printed walkthroughs of the crypto and network layers |
| `configs/` | RL configuration, evaluation seeds, network scenarios |
| `checkpoints/` | Trained encoder, decoder, PPO and DQN weights |
| `results/` | Recorded results, figures and training log |
| `tests/` | Automated tests |
| `dashboard/` | React + Vite dashboard for exploring results |
| `docs/` | Semantic RL design and NS-3 validation guide |
| `data/` | Your own copy of JIGSAWS (not distributed) |

## Setup

Requires Python 3.10 to 3.12.

```bash
git clone https://github.com/K-a-y-D-e-e/QuantumSafeSemanticNetwork.git
cd QuantumSafeSemanticNetwork
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pip install -e ".[pqc]"        # only for ML-KEM / ML-DSA; requires liboqs
pytest
```

Then add the dataset as described in [`data/README.md`](data/README.md). Tests that need JIGSAWS or liboqs are skipped when those are missing.

## Reproducing the results

Run everything from the repository root. These commands overwrite the recorded files in `results/` and `checkpoints/`.

| Output | Command | Needs JIGSAWS |
|--------|---------|:---:|
| Main comparison, `results/ai_vs_baseline/` | `python scripts/ai_vs_baseline_evaluation.py` | yes |
| Main comparison graphs | `python scripts/generate_comparison_graphs.py` | no |
| Retention baselines, `results/semantic_network_baselines_rawppo_*` | `python scripts/semantic_network_baselines.py --data-root data` | yes |
| Confidence intervals for those baselines | `python scripts/analyze_semantic_network_baselines.py` | no |
| `results/figures/` | `python scripts/generate_semantic_network_figures.py` | no |
| PPO vs fixed retention | `python scripts/evaluate_semantic_rl.py --seed 42` | yes |
| Scheduler comparison, `results/comparison_results.*` | `python rl/evaluate.py` | no |
| PQC overhead model | `python evaluation/pqc_overhead.py` | no |
| PQC vs classical timings | `python scripts/benchmark_classical_vs_pqc.py` | no (liboqs) |
| Train PPO compression policy | `python scripts/train_semantic_rl.py --seed 42 --timesteps 10000` | yes |
| Train DQN scheduler | `python rl/train.py` | no |

Data files and reports in `results/` are kept exactly as recorded, so some mention older paths such as `rl/results/`.

## Results

From [`results/ai_vs_baseline/report.md`](results/ai_vs_baseline/report.md). Network figures come from the **Python simulator, not NS-3**.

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

## Limitations

- All network results come from a simplified Python simulator and have not been validated in NS-3.
- PQC overhead is modeled separately and is not part of the scheduling or RL results.
- The autoencoder training script is not included, only its trained weights.

## Documentation

- [Semantic RL components](docs/semantic_rl.md)
- [NS-3 validation guide](docs/ns3_validation.md)

## Dataset

This project uses the JHU-ISI Gesture and Skill Assessment Working Set (JIGSAWS), which is not included here. See [`data/README.md`](data/README.md).

> Gao et al., "JHU-ISI Gesture and Skill Assessment Working Set (JIGSAWS): A Surgical Activity Dataset for Human Motion Modeling," M2CAI Workshop, 2014.

## Citation

Citation metadata is in [`CITATION.cff`](CITATION.cff).

## License

Released under the [MIT License](LICENSE). It does not cover the JIGSAWS dataset, which has its own terms of use.
