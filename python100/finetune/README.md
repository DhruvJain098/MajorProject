# CUAD Fine-Tuning for Rakib/roberta-base-on-cuad

This project fine-tunes the **Rakib/roberta-base-on-cuad** model on the **CUAD (Contract Understanding Attentive Dataset)**.

## Overview

CUAD is a large-scale annotated legal contract dataset designed for machine reading comprehension. This setup fine-tunes a RoBERTa-based model to extract answers from contract documents.

## Prerequisites

- Python 3.8+
- pip package manager
- GPU recommended (NVIDIA with CUDA for faster training)
- ~10GB disk space for model and dataset

## Quick Start

### Option 1: Automated Setup (Windows)
```bash
setup_and_run.bat
```

### Option 2: Manual Setup

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

2. **Run fine-tuning:**
```bash
python finetune_cuad.py
```

## Files

- **finetune_cuad.py** - Main fine-tuning script
- **requirements.txt** - Python dependencies
- **setup_and_run.bat** - Automated setup for Windows
- **README.md** - This file

## Configuration

You can customize the training by modifying these parameters in `finetune_cuad.py`:

```python
MODEL_NAME = "Rakib/roberta-base-on-cuad"    # Pre-trained model
DATASET_NAME = "cuad"                         # Dataset name
MAX_LENGTH = 384                              # Max token length
BATCH_SIZE = 16                               # Training batch size
EPOCHS = 3                                    # Number of training epochs
LEARNING_RATE = 2e-5                          # Learning rate
WARMUP_STEPS = 500                            # Warmup steps
OUTPUT_DIR = "./roberta-cuad-finetuned"      # Output directory
```

## Training Details

- **Task:** Extractive Question Answering
- **Model:** RoBERTa (Robustly Optimized BERT Pretraining Approach)
- **Dataset:** CUAD (950 expert-annotated legal contracts)
- **Metrics:** 
  - Training loss
  - Validation loss
  - Exact Match (EM)
  - F1 Score

## Hardware Requirements

- **Minimum:** CPU with ~8GB RAM
- **Recommended:** GPU with 8GB+ VRAM (NVIDIA RTX 3060 or better)
- **Training time:** 
  - CPU: ~24-48 hours
  - GPU: ~2-4 hours

## Output

After fine-tuning completes:
- Fine-tuned model weights saved in `./roberta-cuad-finetuned`
- Tokenizer configuration
- Training logs in `./logs`
- Best model checkpoint selected based on validation loss

## Using the Fine-Tuned Model

```python
from transformers import AutoTokenizer, AutoModelForQuestionAnswering

tokenizer = AutoTokenizer.from_pretrained("./roberta-cuad-finetuned")
model = AutoModelForQuestionAnswering.from_pretrained("./roberta-cuad-finetuned")

# Use for inference
question = "What is the governing law?"
context = "This agreement is governed by the laws of..."

inputs = tokenizer(question, context, return_tensors="pt")
outputs = model(**inputs)
```

## Troubleshooting

**CUDA out of memory:**
- Reduce `BATCH_SIZE` to 8 or even 4
- Set `MAX_LENGTH` to 256 instead of 384

**Slow training:**
- Ensure GPU is being used (check with `torch.cuda.is_available()`)
- Reduce number of `EPOCHS`

**Dataset download fails:**
- Check internet connection
- Try: `huggingface-cli login` (requires HuggingFace account)

## References

- [CUAD Dataset](https://huggingface.co/datasets/cuad)
- [Rakib/roberta-base-on-cuad](https://huggingface.co/Rakib/roberta-base-on-cuad)
- [Transformers Documentation](https://huggingface.co/docs/transformers)
- [CUAD Paper](https://arxiv.org/abs/2103.06268)

## License

This project uses models and datasets from HuggingFace Hub. Please refer to their respective licenses.
