import argparse
import time
import numpy as np
import jax
import jax.numpy as jnp
import optax
from flax.training import train_state
from jax.sharding import Mesh, PartitionSpec as P, NamedSharding
from jax.experimental import mesh_utils
import gc
import os

# Use platform allocator to gracefully recover from XLA OOMs during grid search
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"

from model import TinyMoETransformer, get_config

def create_train_state(rng, config):
    model = TinyMoETransformer(
        vocab_size=config['vocab_size'], 
        hidden_dim=config['hidden_dim'],
        num_experts=config['num_experts'],
        max_seq_len=config['max_seq_len']
    )
    dummy_input = jnp.ones((config['global_batch_size'], config['seq_len']), dtype=jnp.int32)
    variables = model.init(rng, dummy_input)
    tx = optax.adamw(learning_rate=config['learning_rate'])
    return train_state.TrainState.create(
        apply_fn=model.apply, params=variables['params'], tx=tx
    )

def test_config(batch_size_per_device, strategy, num_devices, dummy_tokens, peak_flops):
    """Compiles and runs a few steps of the model with the given config to measure MFU."""
    config = get_config()
    config['batch_size_per_device'] = batch_size_per_device
    config['global_batch_size'] = batch_size_per_device * num_devices
    
    device_mesh = mesh_utils.create_device_mesh((num_devices, 1))
    mesh = Mesh(devices=device_mesh, axis_names=('data', 'model'))
    
    data_sharding = NamedSharding(mesh, P('data', None))
    replicated_sharding = NamedSharding(mesh, P())
    
    rng = jax.random.PRNGKey(42)
    state = create_train_state(rng, config)
    
    # Apply requested sharding strategy
    if strategy == 'DP':
        state = jax.tree_util.tree_map(lambda x: jax.device_put(x, replicated_sharding), state)
    elif strategy == 'FSDP':
        def fsdp_shard(x):
            if hasattr(x, 'shape') and len(x.shape) > 0 and x.shape[0] % num_devices == 0:
                return NamedSharding(mesh, P('data'))
            return replicated_sharding
        state = jax.tree_util.tree_map(lambda x: jax.device_put(x, fsdp_shard(x)), state)
        
    @jax.jit
    def train_step(state, batch):
        def loss_fn(params):
            inputs, targets = batch
            logits = state.apply_fn({'params': params}, inputs)
            vocab_size = logits.shape[-1]
            one_hot_targets = jax.nn.one_hot(targets, vocab_size)
            loss = optax.softmax_cross_entropy(logits=logits, labels=one_hot_targets).mean()
            return loss

        grad_fn = jax.value_and_grad(loss_fn)
        loss, grads = grad_fn(state.params)
        state = state.apply_gradients(grads=grads)
        return state, loss

    @jax.jit
    def _get_batch(key):
        idx = jax.random.randint(key, (config['global_batch_size'],), 0, len(dummy_tokens) - config['seq_len'] - 1)
        def get_single(i):
            return jax.lax.dynamic_slice(dummy_tokens, (i,), (config['seq_len'],)), \
                   jax.lax.dynamic_slice(dummy_tokens, (i + 1,), (config['seq_len'],))
        x, y = jax.vmap(get_single)(idx)
        return x, y
        
    get_batch = jax.jit(_get_batch, out_shardings=(data_sharding, data_sharding))

    with mesh:
        # Warmup step (triggers JIT compilation)
        rng, step_rng = jax.random.split(rng)
        batch = get_batch(step_rng)
        state, loss = train_step(state, batch)
        loss.block_until_ready()
        
        # Timing steps
        num_timing_steps = 5
        start_time = time.time()
        for _ in range(num_timing_steps):
            rng, step_rng = jax.random.split(rng)
            batch = get_batch(step_rng)
            state, loss = train_step(state, batch)
        loss.block_until_ready()
        end_time = time.time()
        
    step_time = (end_time - start_time) / num_timing_steps
    num_params = sum(np.prod(x.shape) for x in jax.tree_util.tree_leaves(state.params))
    
    flops_per_sec = (6 * num_params * config['global_batch_size'] * config['seq_len']) / step_time
    mfu = (flops_per_sec / peak_flops) * 100
    
    # Rigorous cleanup to prevent compounding OOMs across grid search runs
    del state, train_step, _get_batch, get_batch, batch, loss
    jax.clear_caches()
    gc.collect()
    
    return mfu, step_time

def main():
    parser = argparse.ArgumentParser(description="Autotune batch size and sharding for maximum MFU")
    parser.add_argument('--peak_flops', type=float, default=467.8e12, help='Hardware Peak FLOPs/s')
    args = parser.parse_args()

    num_devices = len(jax.devices())
    print(f"=== Starting Autotuner ===")
    print(f"Detected {num_devices} device(s). Target Peak FLOPs: {args.peak_flops / 1e12:.1f} TFLOPs")
    
    config = get_config()
    # Generate dummy data locally for rapid testing (avoids network downloads)
    rng = jax.random.PRNGKey(0)
    dummy_tokens = jax.random.randint(rng, (100000,), 0, config['vocab_size'], dtype=jnp.int32)
    
    strategies = ['DP', 'FSDP']
    # Explore increasing powers of 2 for batch size
    batch_sizes = [8, 16, 32, 64, 128, 256, 512, 1024]
    
    best_mfu = 0.0
    best_config = None
    
    print("\nRunning Grid Search...")
    print("-" * 60)
    
    for strategy in strategies:
        for bs in batch_sizes:
            print(f"Testing Config -> Strategy: {strategy:4s} | Batch Size (per device): {bs:3d} ... ", end="", flush=True)
            try:
                mfu, step_time = test_config(bs, strategy, num_devices, dummy_tokens, args.peak_flops)
                print(f"MFU: {mfu:6.2f}% | Step Time: {step_time*1000:6.2f}ms")
                
                if mfu > best_mfu:
                    best_mfu = mfu
                    best_config = (strategy, bs)
            except Exception as e:
                # Catching generic Exception because XLA runtime errors manifest as general Exceptions
                print(f"FAILED: {e}")
                # Once we OOM on a batch size, higher batch sizes in the same strategy will also OOM
                break 

    print("-" * 60)
    if best_config:
        print(f"\n🏆 Best Configuration Found 🏆")
        print(f"Strategy:    {best_config[0]}")
        print(f"Batch Size:  {best_config[1]} (per device)")
        print(f"Global Batch:{best_config[1] * num_devices}")
        print(f"Peak MFU:    {best_mfu:.2f}%")
        print(f"\n🚀 Use this command to train:")
        print(f"python train.py --batch_size {best_config[1]} --sharding_strategy {best_config[0]} --steps 5000\n")
    else:
        print("No configurations succeeded.")

if __name__ == "__main__":
    main()