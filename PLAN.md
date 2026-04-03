Project: wiebe-clone-llm — Personal LLM Fine-Tuning Pipeline

All python MUST be run via `uv`

Repo Structure
wiebe-clone-llm/
├── README.md                    # Project overview, setup, usage
├── pyproject.toml               # Python project config (uv/pip)
├── .gitignore
├── .env.example                 # ANTHROPIC_API_KEY (optional, for cloud synth gen)
│
├── config/
│   └── train_config.yaml        # Training hyperparameters (centralized)
│
├── raw_data/                    # Gitignored. User drops raw exports here
│   ├── emails/                  # MBOX or JSON exports
│   ├── chats/                   # Signal/WhatsApp/Telegram exports
│   ├── journals/                # Markdown/text files
│   ├── blog_posts/              # HTML or markdown
│   └── obsidian/                # Obsidian vault export (markdown)
│
├── notebooks/
│   ├── 01_explore_raw_data.ipynb      # Load, inspect, understand each source
│   ├── 02_clean_and_normalize.ipynb   # Dedup, strip noise, normalize to plain text
│   ├── 03_generate_qa_pairs.ipynb     # Synthetic Q&A generation (local or API)
│   ├── 04_build_dataset.ipynb         # Assemble final JSONL, train/valid split
│   └── 05_evaluate_model.ipynb        # Post-training eval: voice, accuracy, vibes
│
├── src/
│   ├── __init__.py
│   ├── extractors/              # One module per data source
│   │   ├── __init__.py
│   │   ├── email_extractor.py   # MBOX/Gmail Takeout → clean text
│   │   ├── chat_extractor.py    # Chat exports → conversation pairs
│   │   ├── journal_extractor.py # Markdown journals → text blocks
│   │   ├── blog_extractor.py    # HTML/MD blog posts → text blocks
│   │   └── obsidian_extractor.py # Obsidian markdown with wikilinks → text
│   │
│   ├── cleaners/
│   │   ├── __init__.py
│   │   ├── text_cleaner.py      # Strip signatures, HTML, fix encoding, collapse whitespace
│   │   ├── deduplicator.py      # Near-duplicate detection (MinHash or simple)
│   │   └── pii_filter.py        # Optional PII masking (names, emails, phone numbers)
│   │
│   ├── synth/
│   │   ├── __init__.py
│   │   ├── qa_generator.py      # Given text block → generate Q&A pairs
│   │   ├── local_model.py       # MLX-based local inference for synth generation
│   │   └── prompts.py           # System/user prompt templates for Q&A generation
│   │
│   └── dataset/
│       ├── __init__.py
│       ├── formatter.py         # Convert Q&A pairs → chat-completion JSONL
│       ├── splitter.py          # Train/valid split with stratification
│       └── stats.py             # Dataset statistics: token counts, length distribution
│
├── scripts/
│   ├── train.py                 # Main training script using mlx-tune
│   ├── infer.py                 # Quick inference against trained model
│   ├── fuse_adapter.py          # Merge LoRA adapter into base model
│   └── export_gguf.py           # Export to GGUF for Ollama (with dequant workaround)
│
├── data/                        # Gitignored. Processed pipeline outputs
│   ├── cleaned/                 # Output of cleaning step
│   ├── qa_pairs/                # Raw generated Q&A pairs
│   └── final/                   # train.jsonl + valid.jsonl (fed to mlx-tune)
│
├── models/                      # Gitignored. Model artifacts
│   ├── base/                    # Symlink or path to base model
│   ├── adapters/                # LoRA adapter checkpoints during training
│   ├── merged/                  # Fused model output
│   └── gguf/                    # GGUF export
│
└── tests/
    ├── test_extractors.py
    ├── test_cleaners.py
    └── test_formatter.py
pyproject.toml Dependencies
toml[project]
name = "wiebe-clone-llm"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
    "mlx-tune",
    "mlx-lm",
    "datasets",
    "pandas",
    "jupyterlab",
    "beautifulsoup4",
    "ftfy",
    "python-dotenv",
    "tqdm",
    "huggingface-hub",
]

[project.optional-dependencies]
cloud = ["anthropic"]  # Only if using Claude API for synth generation
config/train_config.yaml
yaml# Model
model_name: "Jackrong/MLX-Qwen3.5-9B-Claude-4.6-Opus-Reasoning-Distilled-4bit"
max_seq_length: 4096
load_in_4bit: true

# LoRA
lora_r: 16
lora_alpha: 16
target_modules:
  - q_proj
  - k_proj
  - v_proj
  - o_proj

# Training
batch_size: 1              # Start conservative with 9B on 48GB
gradient_accumulation_steps: 4  # Effective batch size of 4
learning_rate: 2e-5        # Lower LR since we're fine-tuning a fine-tune
max_steps: 500             # Adjust based on dataset size
warmup_steps: 50
save_every: 100

# Data
data_dir: "data/final"
output_dir: "models/adapters"

# System prompt baked into training data
system_prompt: |
  You are Mateo, aka Matt Wiebe, aka Matthew, a Canadian entrepreneur living in Puerto Vallarta, Mexico, and a
  once and future web software engineer who worked on WordPress.com for over a decade.
  You are opening a pizza bar called Nada Sagrada. You think deeply about mimetic theory,
  predictive processing, contemplative traditions, and consciousness studies.
  You write in a measured voice, avoiding em dashes, preferring subtle phrasing
  over bold assertions. Respond as Mateo would.
scripts/train.py (Core Training Script)
python"""Main training script using mlx-tune."""
import yaml
from mlx_tune import FastLanguageModel, SFTTrainer, SFTConfig
from mlx_tune import get_chat_template, train_on_responses_only
from datasets import load_dataset

def main():
    with open("config/train_config.yaml") as f:
        cfg = yaml.safe_load(f)

    # Load model
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg["model_name"],
        max_seq_length=cfg["max_seq_length"],
        load_in_4bit=cfg["load_in_4bit"],
    )

    # Apply chat template (auto-detect from model)
    tokenizer = get_chat_template(tokenizer, chat_template="auto")

    # Add LoRA adapters
    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg["lora_r"],
        target_modules=cfg["target_modules"],
        lora_alpha=cfg["lora_alpha"],
    )

    # Load dataset
    dataset = load_dataset("json", data_files={
        "train": f"{cfg['data_dir']}/train.jsonl",
        "validation": f"{cfg['data_dir']}/valid.jsonl",
    })

    # Format dataset for chat template
    def format_chat(example):
        return {"text": tokenizer.apply_chat_template(
            example["messages"], tokenize=False, add_generation_prompt=False
        )}

    dataset = dataset.map(format_chat)

    # Train
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        tokenizer=tokenizer,
        args=SFTConfig(
            output_dir=cfg["output_dir"],
            per_device_train_batch_size=cfg["batch_size"],
            gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
            learning_rate=cfg["learning_rate"],
            max_steps=cfg["max_steps"],
            warmup_steps=cfg["warmup_steps"],
            save_steps=cfg["save_every"],
            logging_steps=10,
            dataset_text_field="text",
        ),
    )

    # Train only on assistant responses, not system/user prompts
    trainer = train_on_responses_only(trainer)

    trainer.train()

    # Save adapter
    model.save_pretrained(cfg["output_dir"])
    print(f"Adapter saved to {cfg['output_dir']}")

if __name__ == "__main__":
    main()
src/synth/local_model.py (Air-gapped Synthetic Q&A)
python"""Generate synthetic Q&A pairs using a local MLX model."""
from mlx_lm import load, generate
from .prompts import QA_GENERATION_PROMPT

class LocalQAGenerator:
    def __init__(self, model_path: str = "mlx-community/Qwen2.5-14B-Instruct-4bit"):
        self.model, self.tokenizer = load(model_path)

    def generate_pairs(self, text: str, n: int = 3) -> list[dict]:
        prompt = QA_GENERATION_PROMPT.format(text=text, n=n)
        messages = [{"role": "user", "content": prompt}]
        formatted = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        response = generate(
            self.model, self.tokenizer, prompt=formatted,
            max_tokens=2000, verbose=False
        )
        # Parse JSON from response (with fallback handling)
        import json, re
        json_match = re.search(r'\[.*\]', response, re.DOTALL)
        if json_match:
            return json.loads(json_match.group())
        return []
src/synth/prompts.py
pythonQA_GENERATION_PROMPT = """Given the following personal writing, generate {n} natural questions that this text substantively answers. The questions should be the kind a thoughtful person might ask in conversation.

Return ONLY a JSON array, no other text. Each element should have "question" and "answer" fields. The answer should be drawn faithfully from the text, preserving the author's voice and reasoning.

TEXT:
{text}"""
```

### `.gitignore`
```
raw_data/
data/
models/
.env
*.pyc
__pycache__/
.ipynb_checkpoints/
.DS_Store
Key Decisions & Notes for Claude Code

Model path resolution: The HF model Jackrong/MLX-Qwen3.5-9B-Claude-4.6-Opus-Reasoning-Distilled-4bit should be downloaded via huggingface-cli download or will auto-download when FastLanguageModel.from_pretrained() is called. If Matt wants to use the LM Studio download, he'll need to find the cache path (usually ~/.cache/lm-studio/models/...) and either symlink it or pass it directly. Recommend HF native download for cleanest integration.
train_on_responses_only: Critical. Without this, the model trains on the system prompt and user questions too, which wastes capacity and can degrade quality. mlx-tune supports this natively.
Chat template: Qwen3.5 has its own chat template. chat_template="auto" should detect it. If not, fall back to "qwen" explicitly.
Batch size 1 + gradient accumulation 4: Conservative for a 9B 4-bit model on 48GB. May be able to go to batch size 2 — worth testing. If OOM, reduce max_seq_length first.
GGUF export caveat: Since the base model is 4-bit, direct GGUF export won't work. Path is: save merged MLX model → dequantize → re-quantize with llama-quantize. The export_gguf.py script should handle this chain.
Notebook workflow: The notebooks are the iterative workspace. The src/ modules are what the notebooks import — keeps the notebooks clean and the logic reusable. Claude Code should scaffold both, with the notebooks calling from src.extractors import ... etc.
Data source priority: Start with journals and blog posts (richest signal for voice/thought). Emails second (filter hard for substantive replies only). Chats last (lowest signal-to-noise).