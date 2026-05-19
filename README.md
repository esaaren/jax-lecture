# TinyMoE in JAX/Flax

A pedagogical, end-to-end implementation of a **Mixture of Experts (MoE)** Causal Language Model written in JAX and Flax. This project is designed to be highly instructional, illustrating core JAX features like SPMD sharding, JIT compilation, and PyTree manipulations.

## Features & Architecture

*   **Model (`model.py`)**: A mini Causal Transformer featuring a dynamic dense Mixture of Experts (MoE) Feed-Forward Network layer.
*   **Routing**: The router dynamically decides which expert module processes each token, with results combined via Einstein Summation (`jnp.einsum`).
*   **Training (`train.py`)**: A distributed, data-parallel training loop utilizing JAX SPMD. Automatically fetches Shakespeare text and trains auto-regressively.
*   **Generation (`generate.py`)**: Fast inference utilizing fixed-shape padding to circumvent JAX recompilation penalties, paired with stochastic temperature sampling.
*   **Visualization (`viz.py`)**: Tooling to graph Training Loss, Step Timing, and hardware Model FLOPs Utilization (MFU).

---

## Instructional Guide to JAX Concepts Used

This codebase is heavily commented to act as a learning resource. Here are the core JAX and Flax concepts demonstrated:

### 1. `jax.jit` (Just-In-Time Compilation)
JAX is exceptionally fast because it compiles mathematical functions down to XLA (Accelerated Linear Algebra) which executes natively on GPU/TPU. 
*   **In `train.py`**: The `train_step` function is decorated with `@jax.jit` so the forward pass, loss calculation, and backward pass (gradients) are fused into one hyper-optimized routine.
*   **In `generate.py`**: The dynamic generation loop pads the array to a constant length. Since JIT functions recompile whenever the *shape* of an array changes, maintaining a static shape ensures generation remains instantaneous.

### 2. PyTrees and Flax `TrainState`
In JAX, state is purely functional. Instead of having model objects that mutate internally, Flax bundles the model function, parameters, and optimizer into a `TrainState` object (a PyTree).
*   During training, we pass `state` into the `train_step`, compute gradients via `jax.value_and_grad`, and return an entirely *new* `state`.

### 3. PRNG Keys (`jax.random`)
JAX requires explicit pseudo-random number generator (PRNG) state tracking to guarantee pure reproducibility.
*   Instead of calling `random.randint()` and mutating global state, we start with a root `PRNGKey(42)`. Every time we need randomness (e.g., initializing weights, sampling text, sampling a batch), we explicitly `rng, new_rng = jax.random.split(rng)`. 

### 4. SPMD Distributed Sharding
SPMD (Single Program, Multiple Data) is JAX's modern approach to multi-GPU/TPU training.
*   **In `train.py`**: We map all available physical devices to a `Mesh`. We declare `NamedSharding` rules: `P('data', None)` for inputs (Data Parallelism) and `P()` for model weights (Replication). JAX's compiler automatically figures out how to distribute the matrix multiplications across the hardware!

### 5. `jax.vmap` (Vectorizing Map)
`vmap` allows us to write a function that operates on a *single* data sample, and seamlessly promote it to operate over a batch.
*   **In `train.py`**: We define `get_single` to pull one text sequence, then `jax.vmap(get_single)(batch_keys)` executes it concurrently for the entire batch size without manually writing `for` loops.

---

## How to Run

### 1. Environment Setup & Install Dependencies
We recommend using [uv](https://github.com/astral-sh/uv) for lightning-fast virtual environment creation and package installation.

```bash
# 1. Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.zshrc
source ~/.zshrc

# 2. Create and activate a Python 3.12 virtual environment
uv venv --python 3.12 --seed
source .venv/bin/activate

# 3. Install requirements
uv pip install -r requirements.txt
```

### 2. Autotune Hardware (Optional but Recommended)
Before training, you can run the autotuner to find the optimal batch size and SPMD sharding strategy (`DP` vs `FSDP`) that maximizes Model FLOPs Utilization (MFU) on your specific hardware.
```bash
python autotune.py
```

### 3. Train the Model
The model trains on the Tiny Shakespeare dataset. Use the optimal parameters discovered by the autotuner (e.g., `DP` with a batch size of `1024`):
```bash
# Train for 4000 steps with optimal autotuned parameters
python train.py --batch_size 1024 --sharding_strategy DP --steps 4000
```
**Expected Output:**
```text
=== JAX Hardware Setup ===
Detected 2 device(s).
==========================

=== Downloading and Tokenizing Dataset ===
Dataset loaded! Total tokens: 338025
Training for 4000 steps with global batch size 2048
=== Setting up JAX Mesh & Sharding ===
Total Model Parameters: 28,214,869
=== Starting Training ===
Step 0000 | Loss: 11.2949 | (includes compilation time)
Step 0020 | Loss: 6.3616 | Step Time: 0.0065s
...
```
*Note: The model automatically checkpoints to the `moe_checkpoint/` directory.*

### 4. Visualize Training Metrics (MFU)
Generate a plot showing Training Loss, Step Execution Time, and Hardware Model FLOPs Utilization (MFU). The script defaults to a target chip peak of **467.8 TFLOPs (BF16)**.
```bash
python viz.py
```
This produces `training_metrics.png`. It calculates MFU dynamically based on the model's 28M parameters, the batch size, sequence length, and step execution time. The below chart was built using the above run command (Using DP, batch_size=1024 across 4000 training steps)

![Training Metrics Visualization](training_metrics.png)

### 5. Generate Text
Once a checkpoint is saved, you can prompt the model. Note that higher training steps lead to much better structural text.
```bash
python generate.py --prompt "O Romeo, Romeo! wherefore art thou" --length 100 --temperature 0.8
```

**Expected Output:**
```text
=== Loading Checkpoint ===
Model restored successfully!

=== Generating Sample Text ===
Prompt: 'O Romeo, Romeo! wherefore art thou'
Temperature: 0.8
--------------------------------------------------
[PROMPT]    O Romeo, Romeo! wherefore art thou
[GENERATED]  Romeo?
Deny thy father and refuse thy name;
Or, if thou wilt not, be but sworn my love,
And I'll no longer be a Capulet.
--------------------------------------------------
```

Notice that after 4,000 steps our model can correctly complete sentences from the training dataset. 

