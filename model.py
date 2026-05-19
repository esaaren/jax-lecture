import jax
import jax.numpy as jnp
import flax.linen as nn

# ==============================================================================
# 1. Expert Layer
# ==============================================================================
class Expert(nn.Module):
    """
    A standard Feed-Forward Network (FFN) expert.
    In a Mixture of Experts (MoE) model, multiple such experts exist, 
    and a 'Router' decides which token goes to which expert.
    """
    hidden_dim: int

    # The @nn.compact decorator in Flax allows us to define sub-modules 
    # directly inside the __call__ method without needing a separate setup() method.
    @nn.compact
    def __call__(self, x):
        # Expand dimensionality (standard Transformer FFN practice)
        x = nn.Dense(self.hidden_dim * 4)(x)
        # Activation function
        x = nn.gelu(x)
        # Contract back to original dimension
        x = nn.Dense(self.hidden_dim)(x)
        return x

# ==============================================================================
# 2. Mixture of Experts (MoE) Layer
# ==============================================================================
class MoELayer(nn.Module):
    """
    Pedagogical MoE Layer with a simple Router.
    This demonstrates how to route tokens to different Experts dynamically.
    """
    hidden_dim: int
    num_experts: int

    @nn.compact
    def __call__(self, x):
        # 1. Routing: Calculate probabilities for each expert per token
        # The router is a simple linear layer mapping hidden_dim -> num_experts
        router_logits = nn.Dense(self.num_experts, name="router")(x)
        routing_probs = jax.nn.softmax(router_logits, axis=-1)
        
        # 2. Compute outputs from ALL experts.
        # Note: In a true sparse MoE, we would only compute the top-k experts to save FLOPs.
        # For pedagogical simplicity, we compute all and perform a weighted sum.
        expert_outputs = jnp.stack([Expert(self.hidden_dim, name=f"expert_{i}")(x) 
                                    for i in range(self.num_experts)], axis=-1)
        
        # 3. Combine expert outputs weighted by routing probabilities using Einstein Summation
        # b: batch, s: seq_len, d: hidden_dim, e: num_experts
        # We multiply the (b, s, d, e) expert_outputs by the (b, s, e) routing_probs
        # and sum over 'e' to get the final (b, s, d) output.
        output = jnp.einsum('bsde,bse->bsd', expert_outputs, routing_probs)
        return output

# ==============================================================================
# 3. Main Transformer Architecture
# ==============================================================================
class TinyMoETransformer(nn.Module):
    """
    A miniature Causal Transformer utilizing our MoE Layer.
    """
    vocab_size: int
    hidden_dim: int
    num_experts: int
    max_seq_len: int = 512
    
    @nn.compact
    def __call__(self, x):
        batch, seq_len = x.shape
        
        # 1. Token Embeddings
        tok_emb = nn.Embed(num_embeddings=self.vocab_size, features=self.hidden_dim)(x)
        
        # 2. Positional Embeddings
        positions = jnp.arange(seq_len)
        pos_emb = nn.Embed(num_embeddings=self.max_seq_len, features=self.hidden_dim)(positions)
        x = tok_emb + pos_emb
        
        # 3. Causal Attention Mask
        # Prevents tokens from "looking ahead" into the future during training
        causal_mask = nn.make_causal_mask(jnp.ones((batch, seq_len)))
        
        # 4. Multi-Head Attention
        attn_out = nn.MultiHeadDotProductAttention(
            num_heads=4, qkv_features=self.hidden_dim, out_features=self.hidden_dim
        )(x, x, mask=causal_mask)
        
        # 5. Residual connection + LayerNorm
        x = x + attn_out
        x = nn.LayerNorm()(x)
        
        # 6. MoE FFN Layer
        moe_out = MoELayer(hidden_dim=self.hidden_dim, num_experts=self.num_experts)(x)
        
        # 7. Residual connection + LayerNorm
        x = x + moe_out
        x = nn.LayerNorm()(x)
        
        # 8. Final Logits Projection (mapping back to vocabulary size)
        logits = nn.Dense(self.vocab_size)(x)
        return logits

def get_config():
    """
    Returns the hyperparameter configuration for the model and training.
    """
    num_devices = jax.device_count()
    batch_size_per_device = 16
    
    return {
        'vocab_size': 50257, # Using GPT-2's vocabulary size
        'hidden_dim': 256,
        'num_experts': 4,
        'batch_size_per_device': batch_size_per_device,
        'global_batch_size': batch_size_per_device * num_devices,
        'seq_len': 64,
        'max_seq_len': 256,
        'learning_rate': 1e-3,
        'steps': 200
    }
