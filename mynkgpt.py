# 1. Imports and settings

from pathlib import Path
from urllib.request import urlopen

import torch
import torch.nn as nn

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"

batch_size = 8
block_size = 128
d_model = 256
heads = 8
layers = 4
dropout = 0.1
learning_rate = 0.0003
steps = 5000

print("Device:", device)


# 2. Download and read the dataset

file = Path("tiny_shakespeare.txt")
url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

if not file.exists():
    with urlopen(url, timeout=60) as response:
        file.write_bytes(response.read())

text = file.read_text(encoding="utf-8")


# 3. Create the tokenizer

chars = sorted(set(text))
vocab_size = len(chars)

stoi = {ch: i for i, ch in enumerate(chars)}


def encode(text):
    return [stoi[ch] for ch in text]


def decode(ids):
    return "".join(chars[i] for i in ids)


data = torch.tensor(encode(text), dtype=torch.long)

split = int(0.9 * len(data))
train_data = data[:split]
val_data = data[split:]

print("Vocabulary size:", vocab_size)


# 4. Prepare input and target batches

def get_batch(data):
    starts = torch.randint(0, len(data) - block_size, (batch_size,))

    rows = torch.stack([
        data[i:i + block_size + 1] for i in starts
    ])

    x = rows[:, :-1]  # First 128 characters
    y = rows[:, 1:]   # Last 128 characters

    return x.to(device), y.to(device)


# 5. Build the decoder-only GPT

class MynkGPT(nn.Module):

    def __init__(self):
        super().__init__()

        self.token = nn.Embedding(vocab_size, d_model)
        self.position = nn.Embedding(block_size, d_model)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.blocks = nn.TransformerEncoder(
            layer,
            num_layers=layers,
            enable_nested_tensor=False
        )

        # Give each block different starting weights
        for weight in self.blocks.parameters():
            if weight.ndim > 1:
                nn.init.xavier_uniform_(weight)

        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, ids):
        length = ids.size(1)
        positions = torch.arange(length, device=ids.device)

        # Add token and position embeddings
        x = self.token(ids) + self.position(positions)

        # Hide future characters
        mask = nn.Transformer.generate_square_subsequent_mask(
            length, device=ids.device
        )

        x = self.blocks(x, mask=mask)
        x = self.norm(x)

        return self.head(x)


# 6. Create the model, optimizer and loss function

model = MynkGPT().to(device)

optimizer = torch.optim.AdamW(
    model.parameters(), lr=learning_rate
)

criterion = nn.CrossEntropyLoss()


def batch_loss(data):
    x, y = get_batch(data)

    logits = model(x)

    # [8, 128, 65] becomes [1024, 65]
    predictions = logits.reshape(-1, vocab_size)

    # [8, 128] becomes [1024]
    targets = y.reshape(-1)

    return criterion(predictions, targets)


# 7. Calculate average loss over 10 batches

@torch.no_grad()
def average_loss(data):
    model.eval()

    total = 0

    for _ in range(10):
        total += batch_loss(data).item()

    model.train()

    return total / 10


# 8. Train the model

def train():
    model.train()
    history = []

    for step in range(1, steps + 1):

        # One weight update
        optimizer.zero_grad()
        loss = batch_loss(train_data)
        loss.backward()
        optimizer.step()

        # Check progress
        if step == 1 or step % 100 == 0 or step == steps:
            train_loss = average_loss(train_data)
            val_loss = average_loss(val_data)

            history.append((step, train_loss, val_loss))

            print(
                f"Step {step} | "
                f"train {train_loss:.4f} | "
                f"val {val_loss:.4f}"
            )

    return history


# 9. Generate text

@torch.no_grad()
def generate(prompt, count=200, temperature=0.8, top_k=20):
    if not prompt or temperature < 0 or top_k < 1:
        raise ValueError("Check the prompt, temperature and top_k.")

    model.eval()

    ids = torch.tensor([encode(prompt)], device=device)

    for _ in range(count):

        # Use the latest 128 characters
        context = ids[:, -block_size:]

        # Get the prediction after the last character
        scores = model(context)[:, -1, :]

        if temperature == 0:
            # Choose the highest-scoring character
            next_id = scores.argmax(dim=1, keepdim=True)

        else:
            # Sample from the top candidates
            values, choices = scores.topk(min(top_k, vocab_size))

            probs = torch.softmax(values / temperature, dim=1)

            pick = torch.multinomial(probs, 1)
            next_id = choices.gather(1, pick)

        # Append the new character
        ids = torch.cat([ids, next_id], dim=1)

    return decode(ids[0].tolist())


# 10. Train, save and generate

if __name__ == "__main__":
    history = train()

    torch.save(
        {"weights": model.state_dict(), "chars": chars},
        "mynkgpt_simple.pt"
    )

    print(generate("ROMEO:"))
