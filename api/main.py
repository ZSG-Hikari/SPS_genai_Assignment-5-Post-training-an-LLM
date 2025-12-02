import os
import torch
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import GPT2Tokenizer, GPT2LMHeadModel

DEVICE = "cpu"
CHECKPOINT_DIR = "checkpoints/gpt2-finetuned"

PREFIX = "That is a great question. "
SUFFIX = " Let me know if you have any other questions."

app = FastAPI(title="Assignment 5: Fine-Tuned GPT-2 API")

# Load fine-tuned model
print("Loading fine-tuned GPT-2...")
tokenizer = GPT2Tokenizer.from_pretrained(CHECKPOINT_DIR)
model = GPT2LMHeadModel.from_pretrained(CHECKPOINT_DIR).to(DEVICE)
tokenizer.pad_token = tokenizer.eos_token


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 80


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": os.path.exists(CHECKPOINT_DIR),
        "device": DEVICE
    }


@app.post("/generate")
def generate(req: GenerateRequest):

    # Add your formatted prefix into the prompt
    full_prompt = PREFIX + req.prompt

    input_ids = tokenizer.encode(full_prompt, return_tensors="pt").to(DEVICE)

    # Generate continuation
    output = model.generate(
        input_ids,
        max_new_tokens=req.max_new_tokens,
        temperature=0.7,
        top_p=0.9,
        no_repeat_ngram_size=3,      
        repetition_penalty=1.7,  
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id,
    )

    decoded = tokenizer.decode(output[0], skip_special_tokens=True)

    # Guarantee suffix at the end
    if not decoded.strip().endswith(SUFFIX.strip()):
        decoded = decoded.strip() + SUFFIX

    return {"generated_text": decoded}
