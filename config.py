"""
GPT-2 Configuration
-------------------
Contains the GPT-2 small model configuration.
"""

from dataclasses import dataclass

from debug import trace_log


@dataclass
class GPT2Config:
    """Configuration for GPT-2 small (117M parameters)"""

    vocab_size: int = 50257  # Vocabulary size
    context_window_size: int = 1024  # Maximum sequence length
    embedding_dimension: int = 768  # Embedding dimension
    num_layers: int = 12  # Number of transformer layers
    num_heads: int = 12  # Number of attention heads
    layer_norm_epsilon: float = 1e-5  # Epsilon for normalization

    trace_log(f"vocab_size={vocab_size}")
    trace_log(f"context_window_size={context_window_size}")
    trace_log(f"embedding_dimension={embedding_dimension}")
    trace_log(f"num_layers={num_layers}")
    trace_log(f"num_heads={num_heads}")
