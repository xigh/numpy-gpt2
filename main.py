"""
GPT-2 Main Entry Point - NumPy Implementation
-----------------------------------------------
Entry point to generate text with GPT-2 using NumPy only.

Usage:
    python main.py                          # Uses the default prompt
    python main.py "Your custom prompt"     # Generates from a custom prompt
"""

import sys

from generate import generate_text

if __name__ == "__main__":
    # Get the prompt from command line arguments
    prompt = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "Once upon a time"

    # Generate text
    result = generate_text(
        prompt,
        stop_tokens=[".", "!", "?"],
    )
