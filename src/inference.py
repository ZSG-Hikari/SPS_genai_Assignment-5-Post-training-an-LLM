import os
import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel

MODEL_DIR = "checkpoints/gpt2-finetuned"

_device = "cuda" if torch.cuda.is_available() else "cpu"
_tokenizer = None
_model = None


def load_model():
    global _tokenizer, _model
    if _tokenizer is None or _model is None:
        if not os.path.exists(MODEL_DIR):
            raise RuntimeError(
                f"Model directory '{MODEL_DIR}' not found. "
                f"Run `python src/finetune_gpt2.py` first."
            )
        _tokenizer = GPT2Tokenizer.from_pretrained(MODEL_DIR)
        _tokenizer.pad_token = _tokenizer.eos_token
        _model = GPT2LMHeadModel.from_pretrained(MODEL_DIR)
        _model.to(_device)
        _model.eval()
    return _tokenizer, _model


def generate_answer(question: str, max_length: int = 256) -> str:
    tokenizer, model = load_model()

    prompt = f"Question: {question}\nAnswer: "

    inputs = tokenizer.encode(prompt, return_tensors="pt").to(_device)

    with torch.no_grad():
        outputs = model.generate(
            inputs,
            max_length=max_length,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )

    text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Just return the part after "Answer:"
    if "Answer:" in text:
        text = text.split("Answer:", 1)[1].strip()

    return text
