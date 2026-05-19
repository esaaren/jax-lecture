import argparse
import os
import time
import urllib.request
import numpy as np
import csv

import jax
import jax.numpy as jnp
import optax
from flax.training import train_state
from transformers import AutoTokenizer

# Modern JAX SPMD (Single Program, Multiple Data) imports for distributed training
from jax.sharding import Mesh, PartitionSpec as P, NamedSharding
from jax.experimental import mesh_utils
import orbax.checkpoint as ocp

# Import our architecture
from model import TinyMoETransformer, get_config

# ==============================================================================
# Train State Initialization
# ==============================================================================
def create_train_state(rng, config):
    """
    Initializes the model parameters and the Optax optimizer.
    In Flax, the `TrainState` is a standard container that bundles the model's 
    apply function, its parameters, and the optimizer state into one pytree object.
    """
    model = TinyMoETransformer(
        vocab_size=config['vocab_size'], 
        hidden_dim=config['hidden_dim'],
        num_experts=config['num_experts'],
        max_seq_len=config['max_seq_len']
    )
    # We pass a dummy input of the correct shape to trace the model and initialize variables
    dummy_input = jnp.ones((config['global_batch_size'], config['seq_len']), dtype=jnp.int32)
    variables = model.init(rng, dummy_input)
    
    # Initialize AdamW optimizer
    tx = optax.adamw(learning_rate=config['learning_rate'])
    
    return train_state.TrainState.create(
        apply_fn=model.apply, params=variables['params'], tx=tx
    )

# ==============================================================================
# JIT-Compiled Training Step
# ==============================================================================
@jax.jit
def train_step(state, batch):
    """
    Executes a single step of training (forward pass, loss, backward pass, optimizer update).
    @jax.jit compiles this function into XLA (Accelerated Linear Algebra) code, 
    making it run extremely fast on the GPU/TPU.
    """
    def loss_fn(params):
        inputs, targets = batch
        # Forward pass
        logits = state.apply_fn({'params': params}, inputs)
        
        # Calculate Cross Entropy Loss
        vocab_size = logits.shape[-1]
        one_hot_targets = jax.nn.one_hot(targets, vocab_size)
        loss = optax.softmax_cross_entropy(logits=logits, labels=one_hot_targets).mean()
        return loss

    # jax.value_and_grad returns a new function that computes both the loss and the gradients
    grad_fn = jax.value_and_grad(loss_fn)
    loss, grads = grad_fn(state.params)
    
    # Apply gradients to update the model parameters
    state = state.apply_gradients(grads=grads)
    return state, loss

# ==============================================================================
# Main Training Loop
# ==============================================================================
def main():
    # CLI Argument Parsing
    parser = argparse.ArgumentParser(description="Train TinyMoETransformer")
    parser.add_argument('--steps', type=int, default=None, help='Number of training steps')
    parser.add_argument('--batch_size', type=int, default=None, help='Batch size per device')
    parser.add_argument('--log_interval', type=int, default=20, help='Steps between logging metrics')
    parser.add_argument('--sharding_strategy', type=str, default='DP', choices=['DP', 'FSDP'], help='Sharding strategy: DP (Data Parallel) or FSDP (Fully Sharded Data Parallel)')
    args = parser.parse_args()

    # Hardware Detection
    devices = jax.devices()
    num_devices = len(devices)
    print(f"=== JAX Hardware Setup ===")
    print(f"Detected {num_devices} device(s).")
    print("==========================\n")

    # Dataset Loading
    print("=== Downloading and Tokenizing Dataset ===")
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    full_text = urllib.request.urlopen(url).read().decode('utf-8')
    tokens = jnp.array(tokenizer.encode(full_text), dtype=jnp.int32)
    
    config = get_config()
    if args.steps is not None: config['steps'] = args.steps
    if args.batch_size is not None:
        config['batch_size_per_device'] = args.batch_size
        config['global_batch_size'] = args.batch_size * num_devices

    print(f"Dataset loaded! Total tokens: {len(tokens)}")
    print(f"Training for {config['steps']} steps with global batch size {config['global_batch_size']}")
    
    # ==============================================================================
    # Distributed Training Setup (SPMD)
    # ==============================================================================
    print(f"=== Setting up JAX Mesh & Sharding ===")
    # Create a logical 2D device mesh (devices_x, devices_y). 
    # Here we map all devices to a single 'data' axis for Data Parallelism.
    device_mesh = mesh_utils.create_device_mesh((num_devices, 1))
    mesh = Mesh(devices=device_mesh, axis_names=('data', 'model'))
    
    # We define shardings based on the mesh. 
    # P('data', None) means split across the 'data' axis, replicate across others.
    data_sharding = NamedSharding(mesh, P('data', None))
    # P() means replicate entirely (used for model weights in simple Data Parallelism)
    replicated_sharding = NamedSharding(mesh, P())

    # Initialize JAX Pseudo-Random Number Generator (PRNG) key
    rng = jax.random.PRNGKey(42)
    rng, init_rng = jax.random.split(rng)
    
    state = create_train_state(init_rng, config)
    
    # Apply the selected sharding strategy to the state (parameters + optimizer state)
    if args.sharding_strategy == 'DP':
        # Data Parallelism: Replicate all weights across devices
        state = jax.tree_util.tree_map(lambda x: jax.device_put(x, replicated_sharding), state)
    elif args.sharding_strategy == 'FSDP':
        # Fully Sharded Data Parallelism (Lite): Shard parameters along the 0th axis if evenly divisible
        def fsdp_shard(x):
            if hasattr(x, 'shape') and len(x.shape) > 0 and x.shape[0] % num_devices == 0:
                return NamedSharding(mesh, P('data'))
            return replicated_sharding
        state = jax.tree_util.tree_map(lambda x: jax.device_put(x, fsdp_shard(x)), state)
        print("Enabled FSDP-lite Sharding Strategy.")

    max_idx = len(tokens) - config['seq_len'] - 1
    
    # ==============================================================================
    # Data Loading
    # ==============================================================================
    @jax.jit
    def _get_batch(key):
        """
        Dynamically slices random sequences from the dataset.
        Because we use jax.lax.dynamic_slice, this runs highly efficiently directly on the GPU/TPU.
        """
        def get_single(idx_key):
            idx = jax.random.randint(idx_key, (), 0, max_idx)
            x = jax.lax.dynamic_slice(tokens, (idx,), (config['seq_len'],))
            y = jax.lax.dynamic_slice(tokens, (idx + 1,), (config['seq_len'],))
            return x, y
        
        batch_keys = jax.random.split(key, config['global_batch_size'])
        # jax.vmap automatically vectorizes `get_single` over the batch of random keys
        x, y = jax.vmap(get_single)(batch_keys)
        return x, y
        
    # We JIT compile the batch fetching and enforce that its output is sharded across our devices
    get_batch = jax.jit(_get_batch, out_shardings=(data_sharding, data_sharding))

    # Metric initialization
    num_params = sum(np.prod(x.shape) for x in jax.tree_util.tree_leaves(state.params))
    print(f"Total Model Parameters: {num_params:,}")

    print(f"=== Starting Training ===")
    log_file_path = "training_log.csv"
    log_file = open(log_file_path, 'w', newline='')
    csv_writer = csv.writer(log_file)
    csv_writer.writerow(['step', 'loss', 'step_time', 'num_params', 'global_batch_size', 'seq_len'])

    start_time = time.time()
    t0 = time.time()
    
    # The `with mesh:` context manager tells JAX how to map the SPMD code to the physical devices
    with mesh:
        for step in range(config['steps']):
            # Always split the PRNG key before using it to ensure true randomness
            rng, step_rng = jax.random.split(rng)
            
            # Fetch sharded batch and train
            batch = get_batch(step_rng)
            state, loss = train_step(state, batch)
            
            if step % args.log_interval == 0:
                # In JAX, execution is asynchronous. We must call `.block_until_ready()`
                # on the loss scalar to force the GPU to finish its work before taking a timestamp.
                loss.block_until_ready()
                t1 = time.time()
                dt = t1 - t0
                
                # Exclude step 0 compile time from step_time metric
                step_time = dt / args.log_interval if step > 0 else 0
                t0 = t1
                
                csv_writer.writerow([step, float(loss), step_time, num_params, config['global_batch_size'], config['seq_len']])
                log_file.flush()
                
                if step == 0:
                    print(f"Step {step:04d} | Loss: {loss:.4f} | (includes compilation time)")
                else:
                    print(f"Step {step:04d} | Loss: {loss:.4f} | Step Time: {step_time:.4f}s")

    log_file.close()
    print(f"\nTraining Complete in {time.time() - start_time:.2f} seconds!")
    
    # ==============================================================================
    # Saving via Orbax
    # ==============================================================================
    print("\n=== Saving Checkpoint ===")
    ckpt_dir = os.path.abspath("moe_checkpoint")
    checkpointer = ocp.StandardCheckpointer()
    checkpointer.save(ckpt_dir, state, force=True)
    
    # Checkpointing happens on a background thread. Wait before exiting.
    checkpointer.wait_until_finished()
    
    print(f"Checkpoint saved to: {ckpt_dir}")

if __name__ == "__main__":
    main()
