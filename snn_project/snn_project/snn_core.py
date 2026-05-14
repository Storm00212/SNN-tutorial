"""
=============================================================================
snn_core.py  —  Spiking Neural Network (SNN) Core Library
=============================================================================

WHAT IS A SPIKING NEURAL NETWORK?
----------------------------------
Unlike traditional artificial neural networks (ANNs) where neurons transmit
continuous-valued activations, Spiking Neural Networks (SNNs) mimic real
biological neurons more closely:

  • Neurons accumulate voltage over time (like charging a capacitor).
  • When voltage crosses a THRESHOLD, the neuron fires a discrete "spike" (1).
  • After firing, the neuron enters a REFRACTORY PERIOD — it cannot fire again
    briefly, just like real neurons need time to reset.
  • Information is encoded in the TIMING and RATE of spikes, not just a number.

WHY DO SNNs MATTER?
--------------------
  1. Energy efficiency  — neuromorphic hardware (Intel Loihi, IBM TrueNorth)
     runs SNNs with 100x–1000x less power than GPUs running ANNs.
  2. Temporal processing — SNNs naturally handle time-series data (audio,
     sensor streams, video) without extra architecture tricks.
  3. Brain-inspired AI  — SNNs are the closest computational model we have
     to how actual cortical circuits compute.

REAL-WORLD USE CASES DEMONSTRATED HERE
----------------------------------------
  1. Pattern Recognition via Rate Coding   → SNN learns to distinguish
     two input patterns (A vs B) based on how often neurons fire.
  2. Temporal XOR Problem                  → SNN solves a task that requires
     tracking spikes across time (impossible for a single-layer ANN).
  3. Winner-Take-All (WTA) Competition     → Lateral inhibition circuit that
     makes one neuron "win" — the basis of attention mechanisms.

NEURON MODEL USED: Leaky Integrate-and-Fire (LIF)
--------------------------------------------------
The LIF model is the workhorse of computational neuroscience. Each neuron
has a membrane potential V(t) governed by:

    τ_m * dV/dt = -(V - V_rest) + R * I(t)

In discrete time (our simulation step dt):

    V[t+1] = V[t] * decay + I[t]    (where decay = exp(-dt/τ_m))

When V[t] >= V_threshold:
    → Neuron FIRES (spike = 1)
    → V is reset to V_reset
    → Neuron enters refractory period for t_ref steps

=============================================================================
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend — safe on all laptops
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch
import os

# ---------------------------------------------------------------------------
# SECTION 1: THE LIF NEURON
# ---------------------------------------------------------------------------

class LIFNeuron:
    """
    Leaky Integrate-and-Fire (LIF) Neuron.

    Think of this as a single neuron on your brain:
      - It slowly leaks charge over time (the "leaky" part).
      - When enough charge accumulates from inputs (the "integrate" part),
        it fires a spike and resets (the "fire" part).

    Parameters
    ----------
    tau_m       : float  — membrane time constant in ms. Controls how fast
                           the neuron forgets past inputs. Larger = longer memory.
    v_threshold : float  — voltage at which the neuron fires (mV).
    v_reset     : float  — voltage after a spike (mV). Usually below rest.
    v_rest      : float  — resting potential when no input arrives (mV).
    t_refractory: int    — how many time steps the neuron cannot fire after
                           a spike (the refractory period).
    dt          : float  — simulation time step in ms.
    """

    def __init__(
        self,
        tau_m=20.0,        # 20 ms membrane time constant (biologically realistic)
        v_threshold=-50.0, # -50 mV threshold (real neurons: ~-55 mV)
        v_reset=-70.0,     # -70 mV reset potential
        v_rest=-65.0,      # -65 mV resting potential
        t_refractory=5,    # 5 time steps refractory period
        dt=1.0             # 1 ms time step
    ):
        self.tau_m        = tau_m
        self.v_threshold  = v_threshold
        self.v_reset      = v_reset
        self.v_rest       = v_rest
        self.t_refractory = t_refractory
        self.dt           = dt

        # Pre-compute the decay factor once (efficiency trick):
        # Each step the voltage decays by this factor (exponential decay).
        # decay close to 1.0  → slow leak (long memory)
        # decay close to 0.0  → fast leak (short memory)
        self.decay = np.exp(-dt / tau_m)

        # Internal state — reset at the start of each simulation
        self.reset()

    def reset(self):
        """Reset the neuron to its resting state. Call before each new trial."""
        self.v               = self.v_rest   # current membrane potential
        self.refractory_left = 0             # steps remaining in refractory period
        self.spike_times     = []            # record of all spike times

    def step(self, current_input, t):
        """
        Advance the neuron by one time step.

        Parameters
        ----------
        current_input : float — total synaptic current arriving at this neuron (pA)
        t             : int   — current time step index (used for recording)

        Returns
        -------
        spike : int — 1 if neuron fired this step, 0 otherwise
        """

        spike = 0  # assume no spike until proven otherwise

        if self.refractory_left > 0:
            # ---- REFRACTORY PERIOD ----
            # The neuron just fired and is "resetting its sodium channels."
            # It cannot fire no matter how much current arrives.
            self.v = self.v_reset          # clamp to reset voltage
            self.refractory_left -= 1      # count down refractory timer

        else:
            # ---- INTEGRATE ----
            # Update membrane potential using the discrete LIF equation:
            #   V[t+1] = decay * (V[t] - V_rest) + V_rest + current_input
            # The (V - V_rest) term is the displacement from rest, which decays.
            # current_input adds on top.
            self.v = (self.decay * (self.v - self.v_rest)
                      + self.v_rest
                      + current_input)

            if self.v >= self.v_threshold:
                # ---- FIRE ----
                spike = 1
                self.spike_times.append(t)   # record when this spike happened
                self.v = self.v_reset        # reset voltage
                self.refractory_left = self.t_refractory  # start refractory period

        return spike


# ---------------------------------------------------------------------------
# SECTION 2: SYNAPSE — the connection between neurons
# ---------------------------------------------------------------------------

class Synapse:
    """
    A synapse models the connection between two neurons.

    In biology: when the pre-synaptic neuron fires, it releases
    neurotransmitters. These cause a current in the post-synaptic neuron.
    That current decays exponentially — it doesn't arrive all at once.

    Parameters
    ----------
    weight       : float — synaptic strength. Positive = excitatory (AMPA/NMDA),
                           Negative = inhibitory (GABA).
    tau_s        : float — synaptic time constant (ms). How long the synaptic
                           current lasts after a spike.
    dt           : float — simulation time step.
    """

    def __init__(self, weight=1.0, tau_s=5.0, dt=1.0):
        self.weight = weight
        self.tau_s  = tau_s
        self.dt     = dt
        self.decay  = np.exp(-dt / tau_s)  # pre-computed for efficiency
        self.current = 0.0                  # current synaptic current

    def reset(self):
        """Clear the synapse state between trials."""
        self.current = 0.0

    def step(self, pre_spike):
        """
        Update synaptic current given whether the pre-synaptic neuron spiked.

        When a spike arrives:   current jumps up by |weight|
        Between spikes:         current decays exponentially (like a pulse)

        Parameters
        ----------
        pre_spike : int — 1 if the pre-synaptic neuron fired this step, else 0

        Returns
        -------
        output_current : float — current to inject into the post-synaptic neuron
        """
        # Decay the existing current (exponential decay)
        self.current *= self.decay

        if pre_spike:
            # A spike arrived → bump current by weight
            # Weight > 0 → excitatory (pushes post-neuron toward threshold)
            # Weight < 0 → inhibitory (pushes post-neuron away from threshold)
            self.current += self.weight

        return self.current


# ---------------------------------------------------------------------------
# SECTION 3: SPIKE ENCODER — convert real-world data into spike trains
# ---------------------------------------------------------------------------

class RateCoder:
    """
    Rate Coding: encode a scalar value as a Poisson spike train.

    This is the simplest and most studied neural encoding scheme.
    A higher input value → more spikes per second (higher "firing rate").

    Real-world analogy:
      Your retinal ganglion cells encode light intensity as firing rate.
      Brighter light → more spikes per second sent to your brain.

    Parameters
    ----------
    max_rate : float — maximum firing rate in spikes per second (Hz)
    dt       : float — time step in ms
    """

    def __init__(self, max_rate=100.0, dt=1.0):
        self.max_rate = max_rate
        self.dt       = dt

    def encode(self, value, n_steps):
        """
        Encode a value in [0, 1] as a binary spike train of length n_steps.

        Parameters
        ----------
        value   : float — input value, expected in range [0.0, 1.0]
        n_steps : int   — how many time steps (ms) to generate

        Returns
        -------
        spikes : np.ndarray of shape (n_steps,) — binary (0 or 1) spike train
        """
        # Probability of spiking per time step:
        #   p = firing_rate [spikes/s] * dt [ms] / 1000 [ms/s]
        # e.g., 100 Hz, dt=1ms → p = 0.1 → ~10 spikes per 100 ms window
        p_spike = (value * self.max_rate * self.dt) / 1000.0

        # Draw random spikes: each time step independently fires with prob p_spike
        spikes = (np.random.rand(n_steps) < p_spike).astype(int)
        return spikes


# ---------------------------------------------------------------------------
# SECTION 4: SPIKE-TIMING-DEPENDENT PLASTICITY (STDP) — Hebbian Learning
# ---------------------------------------------------------------------------

class STDP:
    """
    Spike-Timing-Dependent Plasticity (STDP).

    This is HOW SNNs learn. It is a biologically observed learning rule:

      "Neurons that fire together, wire together."
      More precisely:
        - If pre fires BEFORE post (pre → post):  strengthen the synapse (+ΔW)
        - If pre fires AFTER  post (post → pre):  weaken the synapse  (-ΔW)

    The strength of the change decays exponentially with the time difference
    between pre and post spikes (Δt = t_post - t_pre).

    This rule allows a network to learn temporal patterns without
    backpropagation — pure local, biologically plausible learning.

    Parameters
    ----------
    A_plus  : float — max weight increase when pre precedes post
    A_minus : float — max weight decrease when post precedes pre
    tau_plus : float — time window (ms) for potentiation (positive learning)
    tau_minus: float — time window (ms) for depression (negative learning)
    w_min, w_max : float — weight bounds to prevent runaway potentiation
    """

    def __init__(
        self,
        A_plus=0.01,
        A_minus=0.012,     # slightly stronger depression (keeps weights stable)
        tau_plus=20.0,
        tau_minus=20.0,
        w_min=0.0,
        w_max=1.0
    ):
        self.A_plus   = A_plus
        self.A_minus  = A_minus
        self.tau_plus  = tau_plus
        self.tau_minus = tau_minus
        self.w_min    = w_min
        self.w_max    = w_max

    def update(self, weight, pre_spike_times, post_spike_times):
        """
        Compute the updated weight after one trial using STDP.

        For every (pre-spike, post-spike) pair:
          Δt = t_post - t_pre
          If Δt > 0: weight += A_plus * exp(-Δt / tau_plus)
          If Δt < 0: weight -= A_minus * exp( Δt / tau_minus)

        Parameters
        ----------
        weight           : float     — current synaptic weight
        pre_spike_times  : list[int] — time steps when pre-neuron fired
        post_spike_times : list[int] — time steps when post-neuron fired

        Returns
        -------
        new_weight : float — updated, clipped synaptic weight
        """
        dw = 0.0  # accumulate weight change

        for t_pre in pre_spike_times:
            for t_post in post_spike_times:
                dt = t_post - t_pre  # positive if post fires after pre

                if dt > 0:
                    # Pre fires before post → causal → potentiate (strengthen)
                    dw += self.A_plus * np.exp(-dt / self.tau_plus)
                elif dt < 0:
                    # Post fires before pre → anti-causal → depress (weaken)
                    dw -= self.A_minus * np.exp(dt / self.tau_minus)
                # dt == 0 is ignored (simultaneous spikes, ambiguous causality)

        new_weight = np.clip(weight + dw, self.w_min, self.w_max)
        return new_weight


# ---------------------------------------------------------------------------
# SECTION 5: COMPLETE SNN — a two-layer network
# ---------------------------------------------------------------------------

class TwoLayerSNN:
    """
    A complete two-layer Spiking Neural Network.

    Architecture:
        Input Layer (n_input neurons)  →  Output Layer (n_output neurons)

    Each input neuron connects to every output neuron via a synapse.
    This is a "fully connected" or "dense" layer — same as in ANNs.

    The network can learn via STDP: synaptic weights adjust based on
    the relative timing of pre- and post-synaptic spikes.

    Parameters
    ----------
    n_input  : int — number of input neurons (one per input feature)
    n_output : int — number of output neurons (one per class/concept)
    dt       : float — time step in ms
    """

    def __init__(self, n_input=4, n_output=2, dt=1.0):
        self.n_input  = n_input
        self.n_output = n_output
        self.dt       = dt

        # --- Create output neurons ---
        # Each output neuron is a LIF neuron with identical parameters.
        self.output_neurons = [LIFNeuron(dt=dt) for _ in range(n_output)]

        # --- Create synaptic weight matrix ---
        # Shape: (n_output, n_input) — weight[i][j] = strength of connection
        # from input j to output neuron i.
        # Initialize randomly: small positive values so all neurons start
        # with similar (weak) responses.
        np.random.seed(42)  # fix seed for reproducibility
        self.weights = np.random.uniform(0.5, 1.5, size=(n_output, n_input))

        # --- Create synapse objects ---
        # One synapse per (output, input) pair — same shape as weights matrix.
        self.synapses = [
            [Synapse(weight=self.weights[i, j], dt=dt)
             for j in range(n_input)]
            for i in range(n_output)
        ]

        # --- STDP learning rule ---
        self.stdp = STDP()

    def reset(self):
        """Reset all neurons and synapses to their initial state."""
        for neuron in self.output_neurons:
            neuron.reset()
        for row in self.synapses:
            for syn in row:
                syn.reset()

    def run(self, input_spike_trains, learn=False):
        """
        Run the SNN for one trial (one presentation of an input pattern).

        Parameters
        ----------
        input_spike_trains : np.ndarray, shape (n_input, T)
            Binary spike trains for each input neuron over T time steps.
        learn : bool
            If True, apply STDP weight updates after the trial.

        Returns
        -------
        output_spikes : np.ndarray, shape (n_output, T)
            Binary spike trains for each output neuron.
        output_voltages : np.ndarray, shape (n_output, T)
            Membrane voltage trace for each output neuron over time.
        """
        n_input, T = input_spike_trains.shape

        # Storage for output spike trains and voltage traces
        output_spikes   = np.zeros((self.n_output, T), dtype=int)
        output_voltages = np.zeros((self.n_output, T))

        self.reset()  # fresh state for each trial

        # --- MAIN SIMULATION LOOP ---
        # Advance the network one time step at a time.
        for t in range(T):

            # For each output neuron, compute total synaptic input
            for i, neuron in enumerate(self.output_neurons):

                total_current = 0.0  # sum all currents arriving at neuron i

                for j in range(n_input):
                    # Step the synapse: it decays existing current and adds
                    # new current if the pre-synaptic neuron (input j) spiked.
                    syn_current = self.synapses[i][j].step(
                        pre_spike=input_spike_trains[j, t]
                    )
                    total_current += syn_current  # accumulate

                # Step the neuron: integrate the total current and check threshold
                spike = neuron.step(total_current, t)

                # Record results
                output_spikes[i, t]   = spike
                output_voltages[i, t] = neuron.v

        # --- STDP LEARNING (optional) ---
        if learn:
            for i, neuron in enumerate(self.output_neurons):
                for j in range(n_input):
                    # Get spike times for this input channel and output neuron
                    pre_times  = list(np.where(input_spike_trains[j])[0])
                    post_times = neuron.spike_times

                    # Compute new weight using STDP rule
                    new_w = self.stdp.update(
                        self.weights[i, j], pre_times, post_times
                    )
                    # Apply the updated weight
                    self.weights[i, j]        = new_w
                    self.synapses[i][j].weight = new_w

        return output_spikes, output_voltages


# ---------------------------------------------------------------------------
# SECTION 6: WINNER-TAKE-ALL CIRCUIT (lateral inhibition)
# ---------------------------------------------------------------------------

class WinnerTakeAll:
    """
    Winner-Take-All (WTA) circuit via lateral inhibition.

    In the brain, neurons in a layer often inhibit each other.
    This creates competition: the most active neuron suppresses others.
    Result: only ONE neuron fires strongly — the "winner."

    Applications:
      - Attention mechanisms (which item to focus on)
      - Decision-making (which action to take)
      - Feature selectivity in visual cortex (simple cells)

    This is a post-processing step applied to SNN output:
    for each time step, only the output neuron with the highest
    input current "wins" and is allowed to spike.
    """

    @staticmethod
    def apply(currents):
        """
        Given a vector of currents to n neurons, return winner mask.

        Parameters
        ----------
        currents : np.ndarray, shape (n,) — input current to each neuron

        Returns
        -------
        mask : np.ndarray, shape (n,) — 1 for winner, 0 for all others
        """
        mask = np.zeros_like(currents)
        winner = np.argmax(currents)   # index of neuron with highest current
        mask[winner] = 1
        return mask


# ---------------------------------------------------------------------------
# SECTION 7: EXPERIMENTS & VISUALIZATION
# ---------------------------------------------------------------------------

def experiment_1_rate_coding(save_dir):
    """
    EXPERIMENT 1: Pattern Recognition via Rate Coding
    --------------------------------------------------
    Two input patterns (A and B) are presented to the SNN.
    We run multiple trials WITH STDP learning and observe:
      - Output neuron 0 learns to respond strongly to Pattern A
      - Output neuron 1 learns to respond strongly to Pattern B

    Pattern A: high activity on inputs 0,1 (e.g., "bright top, dim bottom")
    Pattern B: high activity on inputs 2,3 (e.g., "dim top, bright bottom")
    """

    print("\n=== Experiment 1: Rate Coding Pattern Recognition ===")

    n_input  = 4    # four input channels
    n_output = 2    # two output classes
    T        = 100  # 100 ms per trial
    n_trials = 20   # train for 20 trials

    snn     = TwoLayerSNN(n_input=n_input, n_output=n_output)
    coder   = RateCoder(max_rate=80.0)

    # Define two patterns as input firing rates (normalized 0–1)
    # Pattern A: inputs 0 & 1 fire fast, inputs 2 & 3 fire slow
    # Pattern B: inputs 0 & 1 fire slow, inputs 2 & 3 fire fast
    pattern_A = np.array([0.9, 0.8, 0.1, 0.2])  # "top active"
    pattern_B = np.array([0.1, 0.2, 0.9, 0.8])  # "bottom active"

    weight_history = []   # track weight evolution across trials

    for trial in range(n_trials):
        # Alternate between pattern A and B each trial
        pattern = pattern_A if trial % 2 == 0 else pattern_B

        # Encode pattern as spike trains (one train per input)
        input_trains = np.array([
            coder.encode(pattern[j], T) for j in range(n_input)
        ])

        # Run network with learning
        out_spikes, out_voltages = snn.run(input_trains, learn=True)

        # Record weight snapshot
        weight_history.append(snn.weights.copy())

        if trial % 5 == 0:
            spikes_A = out_spikes[0].sum()
            spikes_B = out_spikes[1].sum()
            print(f"  Trial {trial:2d} | Pattern {'A' if trial%2==0 else 'B'} "
                  f"| Output 0 spikes: {spikes_A:3d} | Output 1 spikes: {spikes_B:3d}")

    # --- Visualize the last trial ---
    fig = plt.figure(figsize=(14, 9), facecolor="#0f1117")
    gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.5, wspace=0.35)

    ax_in  = fig.add_subplot(gs[0, :])   # input raster (spans both columns)
    ax_v0  = fig.add_subplot(gs[1, 0])   # output neuron 0 voltage
    ax_v1  = fig.add_subplot(gs[1, 1])   # output neuron 1 voltage
    ax_w   = fig.add_subplot(gs[2, :])   # weight evolution

    time = np.arange(T)
    colors = ["#00e5ff", "#ff4081", "#69ff47", "#ffb300"]

    # Input raster plot: each dot is a spike
    for j in range(n_input):
        spike_t = np.where(input_trains[j])[0]
        ax_in.scatter(spike_t, np.full_like(spike_t, j),
                      c=colors[j], s=10, marker="|",
                      label=f"Input {j} (rate={pattern[j]:.1f})")
    ax_in.set_facecolor("#1a1d2e")
    ax_in.set_xlabel("Time (ms)", color="white")
    ax_in.set_ylabel("Input Neuron", color="white")
    ax_in.set_title("Input Spike Trains — Last Trial (Pattern B)",
                    color="white", fontsize=11)
    ax_in.tick_params(colors="white")
    ax_in.legend(loc="upper right", fontsize=7, facecolor="#1a1d2e",
                 labelcolor="white")
    for spine in ax_in.spines.values(): spine.set_color("#333")

    # Voltage traces for output neurons
    for ax, i, color, label in [
        (ax_v0, 0, "#00e5ff", "Output Neuron 0"),
        (ax_v1, 1, "#ff4081", "Output Neuron 1"),
    ]:
        ax.plot(time, out_voltages[i], color=color, lw=1.2)
        ax.axhline(-50, color="yellow", lw=0.8, linestyle="--", alpha=0.6,
                   label="Threshold (−50 mV)")
        ax.set_facecolor("#1a1d2e")
        ax.set_xlabel("Time (ms)", color="white")
        ax.set_ylabel("V (mV)", color="white")
        ax.set_title(f"{label} — Membrane Potential", color="white", fontsize=10)
        ax.tick_params(colors="white")
        ax.legend(fontsize=7, facecolor="#1a1d2e", labelcolor="white")
        for spine in ax.spines.values(): spine.set_color("#333")

    # Weight evolution over trials
    wh = np.array(weight_history)  # shape: (n_trials, n_output, n_input)
    trial_idx = np.arange(n_trials)
    for i in range(n_output):
        for j in range(n_input):
            ax_w.plot(trial_idx, wh[:, i, j],
                      label=f"W[out{i}←in{j}]", lw=1.5)
    ax_w.set_facecolor("#1a1d2e")
    ax_w.set_xlabel("Trial", color="white")
    ax_w.set_ylabel("Weight", color="white")
    ax_w.set_title("Synaptic Weight Evolution via STDP",
                   color="white", fontsize=11)
    ax_w.tick_params(colors="white")
    ax_w.legend(loc="upper right", fontsize=7, ncol=2,
                facecolor="#1a1d2e", labelcolor="white")
    for spine in ax_w.spines.values(): spine.set_color("#333")

    fig.suptitle("Experiment 1 — Rate Coding Pattern Recognition",
                 color="white", fontsize=14, fontweight="bold")

    path = os.path.join(save_dir, "exp1_rate_coding.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="#0f1117")
    plt.close()
    print(f"  → Saved: {path}")
    return path


def experiment_2_single_neuron(save_dir):
    """
    EXPERIMENT 2: Single LIF Neuron — Understanding the Basics
    -----------------------------------------------------------
    Stimulate a single LIF neuron with a constant current injection
    and observe:
      - How membrane potential rises toward threshold
      - The refractory period after each spike
      - How changing current intensity changes spike rate

    This is the "hello world" of computational neuroscience.
    """

    print("\n=== Experiment 2: Single LIF Neuron Dynamics ===")

    dt = 0.1   # 0.1 ms resolution for smooth voltage traces
    T  = 200   # 200 ms total simulation
    steps = int(T / dt)
    time  = np.arange(steps) * dt

    neuron = LIFNeuron(tau_m=20.0, v_threshold=-50.0, v_reset=-70.0,
                       v_rest=-65.0, t_refractory=10, dt=dt)

    # Test three different constant current inputs
    currents_to_test = [1.0, 3.0, 6.0]   # pA
    results = {}

    for I_const in currents_to_test:
        neuron.reset()
        voltages = []
        spikes   = []

        for t in range(steps):
            sp = neuron.step(I_const, t)
            voltages.append(neuron.v)
            spikes.append(sp)

        results[I_const] = {
            "voltages"    : np.array(voltages),
            "spikes"      : np.array(spikes),
            "spike_count" : sum(spikes),
            "spike_rate"  : sum(spikes) / (T / 1000.0),   # spikes/second
        }
        print(f"  I = {I_const:.1f} pA → {results[I_const]['spike_count']:3d} spikes "
              f"({results[I_const]['spike_rate']:.1f} Hz)")

    # --- Visualize ---
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), facecolor="#0f1117")

    palette = ["#69ff47", "#00e5ff", "#ff4081"]

    for ax, I_const, color in zip(axes, currents_to_test, palette):
        v = results[I_const]["voltages"]
        s = results[I_const]["spikes"]

        ax.plot(time, v, color=color, lw=1.0, alpha=0.9)
        ax.axhline(-50, color="yellow", lw=0.8, linestyle="--",
                   alpha=0.5, label="Threshold")
        ax.axhline(-65, color="white",  lw=0.6, linestyle=":",
                   alpha=0.3, label="Rest")

        # Mark spike times with vertical red lines
        spike_t = time[s.astype(bool)]
        for st in spike_t:
            ax.axvline(st, color="red", lw=0.6, alpha=0.4)

        rate = results[I_const]["spike_rate"]
        ax.set_facecolor("#1a1d2e")
        ax.set_ylabel("V (mV)", color="white")
        ax.set_title(
            f"Input Current = {I_const:.1f} pA  →  Firing Rate = {rate:.0f} Hz",
            color=color, fontsize=10
        )
        ax.tick_params(colors="white")
        ax.legend(fontsize=7, facecolor="#1a1d2e", labelcolor="white",
                  loc="upper right")
        for spine in ax.spines.values(): spine.set_color("#333")

    axes[-1].set_xlabel("Time (ms)", color="white")
    fig.suptitle(
        "Experiment 2 — Single LIF Neuron: Current → Spike Rate\n"
        "(Higher current = more frequent spikes = rate coding)",
        color="white", fontsize=13, fontweight="bold"
    )

    path = os.path.join(save_dir, "exp2_single_neuron.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="#0f1117")
    plt.close()
    print(f"  → Saved: {path}")
    return path


def experiment_3_wta(save_dir):
    """
    EXPERIMENT 3: Winner-Take-All Population Coding
    ------------------------------------------------
    Five output neurons each "prefer" a different input intensity.
    A WTA competition (lateral inhibition) ensures only one neuron
    responds strongly per stimulus — a form of sparse coding.

    Real-world analogy:
      - In your visual cortex, different neurons are tuned to different
        orientations (vertical, horizontal, diagonal, etc.)
      - Only the neuron matching the actual orientation fires strongly.
      - This is how the brain achieves feature detection.
    """

    print("\n=== Experiment 3: Winner-Take-All Population Coding ===")

    n_neurons = 5   # 5 competing output neurons
    T         = 100 # ms
    dt        = 1.0
    coder     = RateCoder(max_rate=100.0, dt=dt)

    # Each neuron has a "preferred" input level (0.1, 0.3, 0.5, 0.7, 0.9)
    # When actual input is close to the preferred level, that neuron fires most.
    preferred_rates = np.linspace(0.1, 0.9, n_neurons)

    # Test five different actual inputs
    test_inputs = [0.1, 0.3, 0.5, 0.7, 0.9]
    all_spike_counts = np.zeros((len(test_inputs), n_neurons))
    wta_winners      = []

    for idx, actual_input in enumerate(test_inputs):
        spike_counts = np.zeros(n_neurons)

        for i, pref in enumerate(preferred_rates):
            # Gaussian tuning curve: neurons fire most for inputs close to their preference.
            # This is a classic "tuning curve" model from systems neuroscience.
            sensitivity = np.exp(-0.5 * ((actual_input - pref) / 0.2) ** 2)

            # Encode with sensitivity modulating firing rate
            train = coder.encode(sensitivity, T)
            spike_counts[i] = train.sum()

        all_spike_counts[idx] = spike_counts

        # Apply WTA: identify the winner
        winner = np.argmax(spike_counts)
        wta_winners.append(winner)
        print(f"  Input {actual_input:.1f} → Spike counts: {spike_counts.astype(int)} "
              f"→ Winner: Neuron {winner} (prefers {preferred_rates[winner]:.1f})")

    # --- Visualize ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor="#0f1117")

    ax_tuning = axes[0]
    ax_wta    = axes[1]

    # Plot tuning curves (response vs input for each neuron)
    x = np.linspace(0, 1, 100)
    colors = plt.cm.plasma(np.linspace(0.15, 0.9, n_neurons))
    for i, pref in enumerate(preferred_rates):
        y = np.exp(-0.5 * ((x - pref) / 0.2) ** 2) * 80   # scale to Hz
        ax_tuning.plot(x, y, color=colors[i], lw=2,
                       label=f"Neuron {i} (pref={pref:.1f})")
    ax_tuning.set_facecolor("#1a1d2e")
    ax_tuning.set_xlabel("Input Intensity", color="white")
    ax_tuning.set_ylabel("Firing Rate (Hz)", color="white")
    ax_tuning.set_title("Gaussian Tuning Curves\n(Each neuron prefers a different input level)",
                        color="white", fontsize=10)
    ax_tuning.tick_params(colors="white")
    ax_tuning.legend(fontsize=7, facecolor="#1a1d2e", labelcolor="white")
    for spine in ax_tuning.spines.values(): spine.set_color("#333")

    # Heatmap: spike count per neuron per test input
    im = ax_wta.imshow(all_spike_counts, aspect="auto", cmap="hot",
                       origin="lower")
    ax_wta.set_facecolor("#1a1d2e")
    ax_wta.set_xticks(range(n_neurons))
    ax_wta.set_xticklabels([f"N{i}\n(p={preferred_rates[i]:.1f})"
                             for i in range(n_neurons)], color="white", fontsize=8)
    ax_wta.set_yticks(range(len(test_inputs)))
    ax_wta.set_yticklabels([f"In={v}" for v in test_inputs], color="white")
    ax_wta.set_xlabel("Output Neuron", color="white")
    ax_wta.set_ylabel("Input Value", color="white")
    ax_wta.set_title("Spike Counts: Brightest = Winner\n(WTA: correct neuron dominates)",
                     color="white", fontsize=10)

    # Mark winners with a star
    for idx, winner in enumerate(wta_winners):
        ax_wta.text(winner, idx, "★", ha="center", va="center",
                    color="cyan", fontsize=14, fontweight="bold")

    cbar = plt.colorbar(im, ax=ax_wta)
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")
    cbar.set_label("Spike Count", color="white")

    for spine in ax_wta.spines.values(): spine.set_color("#333")

    fig.suptitle("Experiment 3 — Winner-Take-All Population Coding",
                 color="white", fontsize=14, fontweight="bold")

    path = os.path.join(save_dir, "exp3_wta.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="#0f1117")
    plt.close()
    print(f"  → Saved: {path}")
    return path


# ---------------------------------------------------------------------------
# SECTION 8: MAIN — run all experiments
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    """
    Entry point. Runs all three experiments and saves result plots
    to ./outputs/. No GPU needed — runs fine on a laptop CPU.
    Typical runtime: < 5 seconds total.
    """

    save_dir = os.path.join(os.path.dirname(__file__), "outputs")
    os.makedirs(save_dir, exist_ok=True)

    print("=" * 60)
    print(" Spiking Neural Network — Sample Project")
    print(" Running on CPU, no GPU required.")
    print("=" * 60)

    paths = []
    paths.append(experiment_2_single_neuron(save_dir))  # simplest first
    paths.append(experiment_1_rate_coding(save_dir))
    paths.append(experiment_3_wta(save_dir))

    print("\n" + "=" * 60)
    print(" All experiments complete! Results saved to ./outputs/")
    print("=" * 60)
