import argparse
import os
import jax
import jax.numpy as jnp
import optax
from flax.training import train_state
from transformers import AutoTokenizer
import orbax.checkpoint as ocp

# Import our architecture
from model import TinyMoETransformer, get_config

def create_empty_train_state(rng, config):
    """
    Creates an empty state structure used as a target for loading the checkpoint.
    Orbax needs to know the exact PyTree shape and data types of what it is loading.
    """
    model = TinyMoETransformer(
        vocab_size=config['vocab_size'], 
        hidden_dim=config['hidden_dim'],
        num_experts=config['num_experts'],
        max_seq_len=config['max_seq_len']
    )
    dummy_input = jnp.ones((1, config['seq_len']), dtype=jnp.int32)
    variables = model.init(rng, dummy_input)
    
    tx = optax.adamw(learning_rate=config['learning_rate'])
    return train_state.TrainState.create(
        apply_fn=model.apply, params=variables['params'], tx=tx
    )

def main():
    parser = argparse.ArgumentParser(description="Generate text with TinyMoETransformer")
    parser.add_argument('--prompt', type=str, default="O Romeo, Romeo! wherefore art thou", help='Prompt text')
    parser.add_argument('--length', type=int, default=100, help='Number of tokens to generate')
    parser.add_argument('--temperature', type=float, default=0.8, help='Sampling temperature')
    args = parser.parse_args()

    print("=== Loading Checkpoint ===")
    config = get_config()
    ckpt_dir = os.path.abspath("moe_checkpoint")
    
    if not os.path.exists(ckpt_dir):
        print(f"Error: Checkpoint directory '{ckpt_dir}' not found.")
        print("Please run 'python train.py' first!")
        return

    # 1. Create an empty state structure
    rng = jax.random.PRNGKey(0)
    empty_state = create_empty_train_state(rng, config)

    # 2. Restore the state from the checkpoint
    checkpointer = ocp.StandardCheckpointer()
    state = checkpointer.restore(ckpt_dir, target=empty_state)
    print("Model restored successfully!\n")

    print("=== Generating Sample Text ===")
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    
    # ==============================================================================
    # JIT-Compiled Generation Step
    # ==============================================================================
    # We use jax.jit to compile our generation step for extremely fast inference.
    # CRITICAL: JAX recompiles a function every time the SHAPE of the inputs changes.
    # To prevent recompilation on every step, we must pass a strictly padded input 
    # array (always shape `seq_len`) and use `valid_len_minus_1` to dynamically index 
    # the correct output token without changing shapes.
    @jax.jit
    def generate_step(params, inputs, valid_len_minus_1, temperature, key):
        # Run forward pass
        logits = state.apply_fn({'params': params}, inputs)
        
        # Extract the logit corresponding to the last valid token in the sequence.
        # This dynamic index extraction happens inside the compiled XLA code.
        next_token_logits = logits[0, valid_len_minus_1, :]
        
        # Temperature sampling: higher temperature flattens probabilities (more random)
        next_token_logits = next_token_logits / temperature
        
        # Sample the next token using the categorical distribution
        next_token_id = jax.random.categorical(key, next_token_logits)
        return next_token_id

    input_ids = tokenizer.encode(args.prompt)
    prompt_length = len(input_ids)
    
    print(f"Prompt: '{args.prompt}'")
    print(f"Temperature: {args.temperature}")
    print("--------------------------------------------------")
    
    # Split the PRNG key once before entering the loop
    rng, sample_rng = jax.random.split(rng)
    
    for _ in range(args.length): 
        # Get the trailing window of tokens (up to max seq_len)
        window = input_ids[-config['seq_len']:]
        valid_len = len(window)
        
        # Pad the window on the right to EXACTLY seq_len to avoid JAX recompilation
        pad_len = config['seq_len'] - valid_len
        padded_window = window + [tokenizer.pad_token_id] * pad_len
        
        # Convert to JAX arrays
        current_input = jnp.array([padded_window], dtype=jnp.int32)
        valid_len_minus_1 = jnp.array(valid_len - 1, dtype=jnp.int32)
        
        # Split PRNG key inside the loop to ensure a different sample each step
        rng, sample_rng = jax.random.split(rng)
        
        # Predict the next token id
        next_token_id = int(generate_step(
            state.params, 
            current_input, 
            valid_len_minus_1, 
            args.temperature, 
            sample_rng
        ))
        
        # Append to our running context window
        input_ids.append(next_token_id)
        
    prompt_text = tokenizer.decode(input_ids[:prompt_length])
    generated_text = tokenizer.decode(input_ids[prompt_length:])
    
    print(f"[PROMPT]    {prompt_text}")
    print(f"[GENERATED] {generated_text}")
    print("--------------------------------------------------\n")

if __name__ == "__main__":
    main()
