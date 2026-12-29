# Autonomous Listening-Based Synthesizer Control with Reinforcement Learning for Live Sound Matching

Vincenzo Madaghiele, Stefano Fasciani, Tejaswinee Kelkar, Çağrı Erdem

Department of Musicology, University of Oslo
New Interfaces for Musical Expression (NIME) 2026

## Abstract

In this paper, we build on a previously proposed method for training an artificial agent that performs live control of sound synthesizers, using reinforcement learning and machine-listening to match the sound of a live musician. The agent listens to an incoming live audio stream and attempts to match its sound according to specific audio descriptors by controlling the parameters of an arbitrary synthesizer. We introduce a reinforcement-learning model with a continuous action space that integrates sound synthesis during training and live performance. We propose five complementary reward functions for matching target sounds, and evaluate their effectiveness in three scenarios: in-domain matching of synthesized target sounds, out-of-domain matching of synthesized targets, and out-of-domain matching using a corpus of musician-recorded audio. Finally, we compare the proposed reward functions across these scenarios, we discuss a live implementation and we present the results of quantitative experiments evaluating the matching task.

Supplementary materials can be found at the companion page of the paper at [https://vincenzomadaghiele.github.io/sound-matching-RL-NIME/](https://vincenzomadaghiele.github.io/sound-matching-RL-NIME/)

## Repository Structure

This repository contains two main experiments:

- **`synth-target/`** — Train and evaluate an RL agent to control a synthesizer to match another synthesizer's sound
- **`corpus-target/`** — Train and evaluate an RL agent to control a synthesizer to match audio from a corpus (e.g., voice, guitar)

Each directory contains:
- `train.py` — Training script for the RL agent
- `evaluate.py` — Evaluation script for trained models
- `live.py` — Real-time live performance script (requires audio hardware)
- `environment.py` — Gym environment definition
- `synthesizers.py` — Synthesizer implementations
- `01_model_logs/` — Trained model checkpoints and logs
- `02_synthesizers/` — Synthesizer sample/data files

## Setup

### Prerequisites

- Python 3.11+
- A virtual environment (already included as `.venv/`)

### Installation

The repository comes with a pre-configured virtual environment. To activate it:

```bash
source .venv/bin/activate
```

To deactivate:

```bash
deactivate
```

### Dependencies

Key dependencies include:
- `torch` — PyTorch for deep learning
- `stable_baselines3` — RL algorithms (SAC, TD3, PPO, A2C)
- `gymnasium` — RL environment interface
- `librosa` — Audio feature extraction
- `soundfile` — Audio file I/O
- `signalflow` — Real-time audio graph (for live performance)
- `scikit-learn` — Feature scaling
- `tensorboard` — Training visualization

## Usage

All commands should be run from the repository root directory.

### 1. Training

#### Synth-target experiment

Train an agent to match one synthesizer (source) to another (target):

```bash
python synth-target/train.py
```

Configuration is defined in `synth-target/train.py` (source/target synth types, features, reward functions, etc.).

#### Corpus-target experiment

Train an agent to match a synthesizer to audio from a corpus:

```bash
python corpus-target/train.py
```

Configuration is defined in `corpus-target/train.py`. The corpus path is set to `./corpus-target/00_corpus/myvoice` by default.

### 2. Evaluation

Evaluate a trained model:

```bash
# Synth-target
python synth-target/evaluate.py

# Corpus-target
python corpus-target/evaluate.py
```

Update the `MODEL_NAME` variable in each `evaluate.py` to specify which trained model to evaluate.

### 3. Live Performance

Run the trained agent in real-time with audio input/output:

```bash
# Synth-target (requires audio interface setup)
python synth-target/live.py

# Corpus-target (requires audio interface setup)
python corpus-target/live.py
```

**Note:** Live scripts require:
- An audio interface (e.g., Focusrite Scarlett, MOTU UltraLite)
- Audio input connected (microphone/line in)
- Audio output connected (speakers/monitors)

Update the `MODEL_NAME` and audio device names in each `live.py` before running.

### 4. TensorBoard Monitoring

View training logs in TensorBoard:

```bash
tensorboard --logdir ./synth-target/01_model_logs
# or
tensorboard --logdir ./corpus-target/01_model_logs
```

Then open http://localhost:6006 in your browser.

## Available Synthesizers

The repository includes several synthesizer models in `02_synthesizers/`:

- **Benjolin** — Analog-style synthesizer
- **FM** — Frequency modulation synthesizer
- **Granular** — Granular synthesis
- **Theremin** — Theremin-style controller

## Corpus

The `corpus-target/00_corpus/` directory contains audio corpora:
- `myvoice/` — Voice recordings
- `moisesdb_guitar/` — Guitar recordings

## Model Logs

Trained models are saved in `01_model_logs/` with the structure:
```
01_model_logs/
├── YYYY-MM-DD/
│   ├── <timestamp>-<AGENT_TYPE>/
│   │   ├── training_config.json
│   │   ├── best.zip (trained model)
│   │   └── evaluation/
```

## Citation

If you use this code in your research, please cite the accompanying paper:

```bibtex
@inproceedings{madagNIME26,
 address = {London, United Kingdom},
 title = {Autonomous Listening-Based Synthesizer Control with Reinforcement Learning for Live Sound Matching},
 author = {Madaghiele, Vincenzo and Fasciani, Stefano and Kelkar, Tejaswinee and Erdem, Çağrı},
 booktitle = {Proceedings of the International Conference on New Interfaces for Musical Expression},
 track = {Paper},
 year = {2026}
}
```
