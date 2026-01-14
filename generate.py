"""
Text Generation - NumPy Implementation
--------------------------------------
Token-by-token text generation function with NumPy.
"""

import numpy as np

from model import GPT2
from tensor_ops import cat
from tokenizer import load_gpt2_tokenizer


def generate_text(
    prompt: str,
    stop_tokens=None,
    repo_id: str = "openai-community/gpt2",
):
    """
    Generates text from a prompt using GPT-2.

    Educational note on efficiency (KV Cache):
    ------------------------------------------
    This implementation uses a naive generation loop where the ENTIRE sequence
    is re-processed by the model for each new token (O(N^2) complexity).
    In a production inference engine, a "KV Cache" would be used to store
    keys and values from past tokens, computing attention only for the new
    token (O(N) complexity).
    The KV Cache is intentionally omitted here to keep the code simple and readable.

    Autoregressive generation process:
    1. Tokenize the prompt
    2. For each token to generate:
       a. Run a forward pass on the current sequence
       b. Get the logits for the last token
       c. Select the most probable token (greedy sampling)
       d. Add the token to the sequence

    Args:
        prompt: Starting text
        stop_tokens: List of tokens that stop generation (punctuation only for now)
        repo_id: HuggingFace model identifier

    Returns:
        The complete text (prompt + generated text)
    """
    show_debug = False

    # Load tokenizer and model
    tokenizer = load_gpt2_tokenizer(repo_id=repo_id)
    model = GPT2.from_pretrained(repo_id=repo_id)

    # Tokenize the prompt
    input_ids = np.array(tokenizer.encode(prompt), dtype=np.int64)
    if input_ids.shape[0] > model.config.context_window_size:
        # Didactic choice: truncate the prompt to stay within the model's window.
        print(
            f"Prompt longer than {model.config.context_window_size} tokens; "
            "truncating to the most recent tokens for this demo."
        )
        input_ids = input_ids[-model.config.context_window_size :]

    # Prepare stop conditions (IDs if possible, otherwise text)
    stop_token_ids = set()
    stop_token_texts = set()
    if stop_tokens:
        # stop_tokens is designed for punctuation (., !, ?) in this demo.
        for token in stop_tokens:
            ids = tokenizer.encode(token)
            if len(ids) == 1:
                stop_token_ids.add(ids[0])
            stop_token_texts.add(token)

    # List to store generated tokens
    generated_tokens = []
    current_input = input_ids.copy()

    print(f"{prompt}", end="", flush=True)

    # Token-by-token generation
    for step in range(model.config.context_window_size - input_ids.shape[0]):
        # Forward pass (Note: recomputes the entire sequence at each step)
        logits = model.forward(current_input)

        # Logits for the last token (the one we just generated)
        last_logits = logits[-1, :]

        # Token selection (greedy: pick the most probable)
        next_token = int(np.argmax(last_logits))
        next_token_text = tokenizer.decode([next_token])
        print(f"{next_token_text}", end="", flush=True)

        # Add token to sequence so returned text matches printed output.
        generated_tokens.append(next_token)

        # Check stop conditions
        if stop_tokens and (
            next_token in stop_token_ids or next_token_text.strip() in stop_token_texts
        ):
            if show_debug:
                print(f"\nStop token encountered: '{next_token_text}'")
            break

        next_token_array = np.array([next_token], dtype=np.int64)
        current_input = cat([current_input, next_token_array], axis=0)

    print()  # new line

    # Decode generated text
    generated_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)

    # Complete text
    complete_text = prompt + generated_text
    return complete_text
