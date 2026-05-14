# 🧠 Spiking Neural Network (SNN) — Sample Project

A beginner-friendly, **laptop-ready** implementation of Spiking Neural Networks
with three self-contained experiments, rich documentation, and visualization output.

---

## What Are Spiking Neural Networks?

| Aspect | Traditional ANN | Spiking Neural Network (SNN) |
|--------|-----------------|------------------------------|
| Neuron output | Continuous number (e.g., 0.73) | Binary spike: fired (1) or silent (0) |
| Time | Ignored — static computation | Essential — *when* a neuron fires matters |
| Learning | Backpropagation (gradient descent) | STDP — local Hebbian rule, no gradients |
| Hardware | GPUs (power hungry) | Neuromorphic chips (100–1000× more efficient) |
| Biological realism | Low | High |

**In short:** SNNs think in *pulses* across *time*, just like your brain.

---

## Project Structure

```
snn_project/
├── snn_core.py      ← Main simulation code (heavily commented)
├── README.md        ← This file
└── outputs/         ← Auto-created; experiment plots saved here
    ├── exp1_rate_coding.png
    ├── exp2_single_neuron.png
    └── exp3_wta.png
```

---

## Requirements

Only Python 3.8+ and two standard libraries:

```bash
pip install numpy matplotlib
```

No GPU, no TensorFlow, no PyTorch — runs on any laptop.

---

## How to Run

```bash
cd snn_project
python snn_core.py
```

Output appears in `./outputs/` as PNG files.

---

## The Three Experiments

### Experiment 1 — Rate Coding Pattern Recognition
Two patterns (A and B) are encoded as different spike rates.
A two-layer SNN learns to distinguish them using **STDP** (Spike-Timing-Dependent Plasticity).

**What to look for in the plot:**
- Weights drift apart over 20 trials → the network specializes
- Output Neuron 0 fires more for Pattern A; Neuron 1 fires more for Pattern B

### Experiment 2 — Single LIF Neuron Dynamics *(start here)*
The simplest possible SNN: one neuron, constant current injection.

**What to look for:**
- Low current → slow rise, few spikes (or none)
- High current → fast rise, frequent spikes
- Flat lines after spikes = refractory period

### Experiment 3 — Winner-Take-All Population Coding
Five neurons with different tuning curves compete via lateral inhibition.
Only the neuron whose "preferred" input best matches the actual input wins.

**What to look for:**
- Each row of the heatmap has exactly one bright cell (the winner ★)
- Winner always matches the neuron whose preferred rate is closest to the input

---

## Key Concepts Explained

### Leaky Integrate-and-Fire (LIF) Model
```
V[t+1] = decay * (V[t] − V_rest) + V_rest + I[t]

if V[t] ≥ V_threshold:
    emit spike
    V ← V_reset
    enter refractory period
```

### STDP Learning Rule
```
Δt = t_post − t_pre

if Δt > 0:  ΔW = +A_plus  * exp(−Δt / τ_plus)   # pre before post → strengthen
if Δt < 0:  ΔW = −A_minus * exp(+Δt / τ_minus)   # post before pre → weaken
```

### Rate Coding
A scalar value `v ∈ [0, 1]` is encoded as a Poisson spike train with:
```
P(spike at step t) = v × max_rate × dt / 1000
```

---

## Real-World Applications of SNNs

| Application | How SNNs Help |
|------------|---------------|
| **Gesture recognition** | Temporal spike patterns match movement dynamics naturally |
| **Hearing aids / cochlear implants** | Encode sound as spike trains matching auditory nerve biology |
| **Event cameras** | Silicon retinas output spikes; SNNs process them efficiently |
| **Autonomous robotics** | Ultra-low-power inference on Intel Loihi neuromorphic chips |
| **Brain-computer interfaces** | Decode neural spike data to control prosthetics |

---

## Parameters to Experiment With

Open `snn_core.py` and try changing:

| Parameter | Default | Try | Effect |
|-----------|---------|-----|--------|
| `tau_m` (LIFNeuron) | `20.0` ms | `5.0` or `50.0` | Faster/slower forgetting |
| `v_threshold` (LIFNeuron) | `-50.0` mV | `-45.0` or `-55.0` | Easier/harder to fire |
| `t_refractory` (LIFNeuron) | `5` steps | `1` or `20` | More/fewer spikes possible |
| `A_plus` (STDP) | `0.01` | `0.05` | Faster learning |
| `n_trials` (Exp 1) | `20` | `50` | More weight specialization |
| `tau_s` (Synapse) | `5.0` ms | `1.0` or `20.0` | Brief/prolonged synaptic pulses |

---

## Further Reading

- **Mahowald & Douglas (1991)** — First silicon neuron implementation
- **Maass (1997)** — "Networks of spiking neurons: the third generation of neural network models"
- **Bi & Poo (1998)** — Original experimental discovery of STDP
- **Pfeiffer & Pfeil (2018)** — "Deep learning with spiking neurons"
- [**Brian2 simulator**](https://briansimulator.org) — Production-grade SNN simulator in Python
- [**Intel Loihi**](https://www.intel.com/content/www/us/en/research/neuromorphic-computing.html) — Neuromorphic hardware that runs SNNs
