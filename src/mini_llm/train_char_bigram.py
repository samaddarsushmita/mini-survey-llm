from __future__ import annotations #gets around recursive code

#importing and loading libraries
import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

#configuration for parameters and paths
@dataclass
class Config:
    corpus_path: Path = Path("data/processed/survey_corpus.txt") #input corpus
    output_dir: Path = Path("outputs/mini_llm") #output directory

    block_size: int = 64 #size of input sequence for training. Number of characters it will see at one time.
    batch_size: int = 32 #size of batches or training examples processed at once.
    epochs: int = 40 #number of training iterations over the entire training dataset. 
    learning_rate: float = 1e-2

    generation_prompt: str = "This survey" #starting text for generating new text after training. 
    generation_length: int = 500 #how many characters to generate after the prompt
    temperature: float = 0.8 #randomness of the generated text. 

    seed: int = 123


class CharTokenizer:
    """
    A simple character-level tokenizer.

    It learns a vocabulary from the text, then converts:
    characters -> integer IDs
    integer IDs -> characters
    """

    def __init__(self, chars: list[str]):
        self.chars = chars
        self.stoi = {char: i for i, char in enumerate(chars)}
        self.itos = {i: char for i, char in enumerate(chars)}

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        chars = sorted(list(set(text)))
        return cls(chars)

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        """
        Convert text into a list of integer token IDs.
        """
        unknown_chars = sorted(set(text) - set(self.stoi.keys()))
        if unknown_chars:
            raise ValueError(
                f"The text contains characters not in the vocabulary: {unknown_chars}"
            )

        return [self.stoi[char] for char in text]

    def decode(self, token_ids: list[int]) -> str:
        """
        Convert a list of integer token IDs back into text.
        """
        return "".join(self.itos[token_id] for token_id in token_ids)

    def save(self, path: Path) -> None:
        with path.open("w", encoding="utf-8") as f:
            json.dump({"chars": self.chars}, f, indent=2)

    @classmethod
    def load(cls, path: Path) -> "CharTokenizer":
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        return cls(chars=data["chars"])


class CharDataset(Dataset):
    """
    Creates input-target pairs for next-character prediction.

    Example:
    text:   "This survey"
    input:  "This surve"
    target: "his survey"

    The target is the input shifted one character to the right.
    """

    def __init__(self, token_ids: list[int], block_size: int):
        if len(token_ids) <= block_size:
            raise ValueError(
                "The corpus is too short for the chosen block_size. "
                "Use more text or reduce block_size."
            )

        self.data = torch.tensor(token_ids, dtype=torch.long)
        self.block_size = block_size

    def __len__(self) -> int:
        return len(self.data) - self.block_size

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.data[index : index + self.block_size]
        y = self.data[index + 1 : index + self.block_size + 1]

        return x, y


class BigramLanguageModel(nn.Module):
    """
    A tiny character-level bigram language model.

    For each character, the model learns a probability distribution over
    the next possible character.

    This model has no memory beyond the current character. It is intentionally
    simple so that the next-token prediction setup is easy to understand.
    """

    def __init__(self, vocab_size: int):
        super().__init__()

        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        input_ids shape: batch_size x sequence_length
        logits shape: batch_size x sequence_length x vocab_size
        """

        logits = self.token_embedding_table(input_ids)

        loss = None
        if targets is not None:
            batch_size, sequence_length, vocab_size = logits.shape

            logits_flat = logits.view(batch_size * sequence_length, vocab_size)
            targets_flat = targets.view(batch_size * sequence_length)

            loss = F.cross_entropy(logits_flat, targets_flat)

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """
        Generate text one character at a time.

        input_ids shape: batch_size x current_sequence_length
        """

        for _ in range(max_new_tokens):
            logits, _ = self(input_ids)

            # We only need the prediction for the final character.
            next_token_logits = logits[:, -1, :]

            # Temperature controls randomness.
            # Lower temperature = more conservative.
            # Higher temperature = more random.
            next_token_logits = next_token_logits / temperature

            probabilities = F.softmax(next_token_logits, dim=-1)

            next_token_id = torch.multinomial(probabilities, num_samples=1)

            input_ids = torch.cat([input_ids, next_token_id], dim=1)

        return input_ids


def split_train_val(
    token_ids: list[int],
    train_fraction: float = 0.9,
) -> tuple[list[int], list[int]]:
    split_index = int(len(token_ids) * train_fraction)

    train_ids = token_ids[:split_index]
    val_ids = token_ids[split_index:]

    return train_ids, val_ids


def evaluate_loss(
    model: BigramLanguageModel,
    data_loader: DataLoader,
    device: torch.device,
) -> float:
    model.eval()

    losses = []

    with torch.no_grad():
        for x, y in data_loader:
            x = x.to(device)
            y = y.to(device)

            _, loss = model(x, y)

            if loss is not None:
                losses.append(loss.item())

    model.train()

    return sum(losses) / len(losses)


def main() -> None:
    config = Config()

    torch.manual_seed(config.seed)

    config.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not config.corpus_path.exists():
        raise FileNotFoundError(
            f"Could not find corpus file at {config.corpus_path}. "
            "Create data/processed/survey_corpus.txt first."
        )

    text = config.corpus_path.read_text(encoding="utf-8")

    tokenizer = CharTokenizer.from_text(text)
    token_ids = tokenizer.encode(text)

    print("Corpus length, in characters:", len(text))
    print("Vocabulary size:", tokenizer.vocab_size)
    print("Device:", device)

    train_ids, val_ids = split_train_val(token_ids)

    # If the validation set is too small, use a slightly larger slice
    # from the end of the corpus.
    if len(val_ids) <= config.block_size:
        val_ids = token_ids[-(config.block_size + 200) :]

    train_dataset = CharDataset(train_ids, block_size=config.block_size)
    val_dataset = CharDataset(val_ids, block_size=config.block_size)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
    )

    model = BigramLanguageModel(vocab_size=tokenizer.vocab_size)
    model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)

    print("\nTraining model...\n")

    for epoch in range(1, config.epochs + 1):
        model.train()

        epoch_losses = []

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            _, loss = model(x, y)

            optimizer.zero_grad()

            if loss is not None:
                loss.backward()
                optimizer.step()
                epoch_losses.append(loss.item())

        train_loss = sum(epoch_losses) / len(epoch_losses)
        val_loss = evaluate_loss(model, val_loader, device)

        print(
            f"Epoch {epoch:03d} | "
            f"train loss: {train_loss:.4f} | "
            f"val loss: {val_loss:.4f}"
        )

    checkpoint_path = config.output_dir / "char_bigram_model.pt"
    tokenizer_path = config.output_dir / "char_tokenizer.json"

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "vocab_size": tokenizer.vocab_size,
            "block_size": config.block_size,
        },
        checkpoint_path,
    )

    tokenizer.save(tokenizer_path)

    print("\nSaved model checkpoint to:", checkpoint_path)
    print("Saved tokenizer to:", tokenizer_path)

    print("\nGenerating sample text...\n")

    prompt_ids = tokenizer.encode(config.generation_prompt)
    input_tensor = torch.tensor([prompt_ids], dtype=torch.long).to(device)

    generated_ids = model.generate(
        input_tensor,
        max_new_tokens=config.generation_length,
        temperature=config.temperature,
    )

    generated_text = tokenizer.decode(generated_ids[0].tolist())

    print(generated_text)

    sample_path = config.output_dir / "char_bigram_sample.txt"
    sample_path.write_text(generated_text, encoding="utf-8")

    print("\nSaved generated sample to:", sample_path)


if __name__ == "__main__":
    main()