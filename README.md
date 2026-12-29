# GPT-Style Decoder-Only Architecture

[MynkGPT](mynkgpt.py) is a character-level Transformer that learns to predict the next character in [Tiny Shakespeare](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt). One Python script covers tokenization, training, validation and text generation.

## Architecture

```text
Character IDs → token + position embeddings → 4 causal blocks → LayerNorm → 65 scores
   [8, 128]           [8, 128, 256]             [8, 128, 256]            [8, 128, 65]
```

Each block uses PyTorch's `TransformerEncoderLayer` with a causal mask. When the input is `hello`, the second `l` can see `hell` and its training target is `o`. This lets the model learn from every position in parallel while keeping later characters hidden.

| Setting | Value |
|---|---|
| Parameters | 3,225,600 with the 65-character vocabulary |
| Context window | 128 characters |
| Transformer | 4 blocks, 8 heads per block, 256 features |
| Feed-forward network | 256 → 1,024 → 256 with GELU |
| Regularization | 0.1 dropout |
| Optimizer | AdamW with a learning rate of 0.0003 |
| Training | 5,000 updates, 8 sequences per batch |
| Sampling | Temperature 0.8, top 20 candidates |

## Run locally

```bash
git clone https://github.com/mynkaiml/gpt-style-decoder-only-architecture.git
cd gpt-style-decoder-only-architecture
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python mynkgpt.py
```

The script uses CUDA when available and otherwise runs on CPU. The first run downloads the dataset into `tiny_shakespeare.txt`. It splits the text into 90% training and 10% validation, then reports mean losses over ten batches from each split at step 1 and every 100 updates.

For a quick check, temporarily set `steps = 2`. Expect mostly random characters from such a short run.

## Output

After training, the script saves the final weights and character list in `mynkgpt_simple.pt` and generates 200 characters after the prompt `ROMEO:`. Each completed run replaces that file. Copy it elsewhere before starting another run if you want to keep it.

The save contains no optimizer state or intermediate checkpoints. The dataset and generated weights are excluded from version control.
