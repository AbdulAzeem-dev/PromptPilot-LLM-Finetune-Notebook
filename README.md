# PromptPilot — LLM Fine-Tuning with Unsloth

<p align="left">
  <img src="https://img.shields.io/badge/Model-LLaMA%203.2%203B-blue?logo=meta" />
  <img src="https://img.shields.io/badge/Fine--tuning-LoRA%20%2B%20Unsloth-orange" />
  <img src="https://img.shields.io/badge/Framework-HuggingFace%20TRL-yellow?logo=huggingface" />
  <img src="https://img.shields.io/badge/GPU-Tesla%20T4-green?logo=nvidia" />
  <img src="https://img.shields.io/badge/Colab-Open%20Notebook-F9AB00?logo=googlecolab&logoColor=white" />
</p>

Fine-tuning pipeline for **PromptPilot** — a smart prompt-engineering engine that transforms short, vague user prompts into structured, high-quality prompts, reducing token waste and improving LLM output quality across any downstream application.

> **No expensive GPU required.** This entire fine-tuning run was completed on a **free Google Colab T4 GPU** (14.7 GB VRAM) using Unsloth's memory-efficient LoRA implementation. If you have a Google account, you can reproduce it at zero cost.

---

## Overview

Most users write prompts like `"explain machine learning"` or `"write a poem"`. These work — but they leave enormous potential on the table. PromptPilot automatically rewrites them into prompts that are:

- **Specific** — with concrete scope, constraints, and expected format
- **Persona-framed** — directing the LLM to respond as an expert
- **Token-efficient** — precise instructions that reduce back-and-forth

This repository contains the fine-tuning notebook used to teach **LLaMA 3.2 3B Instruct** this enhancement behaviour using 3 000 curated prompt pairs.

---

## Quick Example

| | Text |
|--|------|
| **Raw prompt** | `how to improve the efficiency of lstm` |
| **Enhanced prompt** | *"As an AI expert, could you provide a detailed explanation on how to improve the efficiency of LSTM (Long Short-Term Memory) networks? Please include: 1) LSTM architecture limitations, 2) the role of memory cells, 3) batch normalisation, 4) pruning, 5) knowledge distillation, 6) gradient clipping and accumulation techniques. Structure your response with clear headings and practical code examples where applicable."* |

---

## Architecture

```
Raw User Prompt
      │
      ▼
┌─────────────────────────────────┐
│  LLaMA 3.2 3B Instruct          │
│  + LoRA Adapters (r=64)         │   ← fine-tuned on 3 000 pairs
│  + Unsloth 2× speed patches     │
└─────────────────────────────────┘
      │
      ▼
Enhanced Prompt
(structured, detailed, effective)
```

---

## Training Details

| Parameter | Value |
|-----------|-------|
| Base model | `unsloth/Llama-3.2-3B-Instruct` |
| LoRA rank (`r`) | 64 |
| LoRA alpha | 16 |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Trainable parameters | **97M** (~3% of full model) |
| Training samples | **3 000** prompt pairs |
| Batch size (effective) | 8 (2 per device × 4 gradient accumulation steps) |
| Learning rate | 2e-4 with linear schedule |
| Optimiser | AdamW 8-bit |
| Precision | BFloat16 / Float16 (auto) |
| Gradient checkpointing | Unsloth mode (saves ~30% VRAM) |
| GPU | Tesla T4 — 14.7 GB VRAM (**free Google Colab**) |
| Peak VRAM | ~12.5 GB |
| Training speed | **2× faster** than vanilla Hugging Face Trainer |
| Cost | **$0** — runs entirely on Colab free tier |

---

## Dataset

The training dataset contains **3 000 raw → enhanced prompt pairs** covering diverse topics:

- General knowledge questions
- Creative writing tasks
- Technical / coding prompts
- Analytical and research prompts

Each record has two fields:

```json
{
  "raw_prompt": "How can we reduce air pollution?",
  "enhanced_prompt": "Can you give a detailed list of strategies or actions that can be employed at both a societal and individual level to reduce air pollution? We're looking for measures such as energy conservation, commuting habits, waste management, supporting renewable energy, vehicle maintenance, and conscientious product choices..."
}
```

A 20-example sample is provided in [`data/sample_dataset.jsonl`](data/sample_dataset.jsonl). The full 3 000-pair dataset is available on request.

---

## Repository Structure

```
prompt-pilot-finetune/
├── PromptPilot_LLM_Finetuning.ipynb   # Main fine-tuning notebook
├── data/
│   └── sample_dataset.jsonl           # 20-example dataset preview
├── requirements.txt                   # Python dependencies
└── README.md
```

---

## Getting Started

### Run on Google Colab — Free T4 GPU (Recommended)

> You do **not** need to buy or rent any GPU. Google Colab's free tier provides a Tesla T4 which is sufficient to run this entire notebook end-to-end.

1. Open [`PromptPilot_LLM_Finetuning.ipynb`](PromptPilot_LLM_Finetuning.ipynb) in Google Colab.
2. Set the runtime to **GPU (T4 or better)** under *Runtime → Change runtime type*.
3. Upload your dataset file or update `DATASET_PATH` to point to your JSONL file.
4. Run all cells top-to-bottom.

### Local Setup

```bash
# Clone the repo
git clone https://github.com/<your-username>/prompt-pilot-finetune.git
cd prompt-pilot-finetune

# Create a virtual environment
python -m venv venv && source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

Then open the notebook with Jupyter:

```bash
jupyter notebook PromptPilot_LLM_Finetuning.ipynb
```

> **Note:** Training requires a CUDA-enabled GPU with at least 12 GB VRAM. The notebook is optimised for Google Colab.

---

## Published Model

The fine-tuned model is available on Hugging Face:

**[`azy54/ModelPromptPilot`](https://huggingface.co/azy54/ModelPromptPilot)**

Load it directly:

```python
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="azy54/ModelPromptPilot",
    max_seq_length=2048,
    load_in_4bit=False,
)
FastLanguageModel.for_inference(model)

instruction = "User: explain machine learning to a beginner\nAssistant:"
inputs = tokenizer(instruction, return_tensors="pt").to("cuda")
outputs = model.generate(**inputs, max_new_tokens=250)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

---

## Key Technologies

| Technology | Role |
|------------|------|
| [Unsloth](https://github.com/unslothai/unsloth) | 2× faster LoRA fine-tuning with reduced VRAM |
| [LLaMA 3.2 3B Instruct](https://huggingface.co/unsloth/Llama-3.2-3B-Instruct) | Base language model |
| [PEFT / LoRA](https://github.com/huggingface/peft) | Parameter-efficient fine-tuning |
| [Hugging Face TRL (SFTTrainer)](https://github.com/huggingface/trl) | Supervised fine-tuning trainer |
| [Hugging Face Hub](https://huggingface.co/) | Model hosting and versioning |

---

## About PromptPilot

PromptPilot is a **Final Year Project (FYP)** focused on building a full-stack intelligent prompt-engineering platform. This repository covers the LLM fine-tuning component. The broader system includes:

- A **Flask REST API** serving the fine-tuned model for real-time prompt enhancement
- A **React frontend** for users to submit raw prompts and view enhanced versions
- A **token-saving engine** that estimates token reduction from prompt optimisation

---

## License

This project is released under the [MIT License](LICENSE).

---

*Built with Unsloth · LLaMA 3.2 · Hugging Face TRL · PromptPilot FYP 2025*
