import os
from datasets import load_dataset
from transformers import (
    GPT2Tokenizer,
    GPT2LMHeadModel,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)

MODEL_NAME = "openai-community/gpt2"
OUTPUT_DIR = "checkpoints/gpt2-finetuned"

PREFIX = "That is a great question. "
SUFFIX = " Let me know if you have any other questions."


def format_example(example):
    question = example["question"]
    context = example.get("context", "")
    answer_list = example["answers"]["text"]
    answer = answer_list[0] if len(answer_list) > 0 else ""

    formatted_answer = PREFIX + answer + SUFFIX

    text = (
        "Question: " + question + "\n"
        "Context: " + context + "\n"
        "Answer: " + formatted_answer
    )

    return {"text": text}


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading SQuAD dataset...")
    dataset = load_dataset("rajpurkar/squad")

    # Apply formatting to Q/A pairs
    dataset = dataset.map(format_example)

    # ✅ FAST TRAINING SUBSET (5–10 minutes)
    print("Reducing dataset for fast CPU training...")
    dataset["train"] = dataset["train"].select(range(1000))   # first 1k samples
    dataset["validation"] = dataset["validation"].select(range(200))  # first 200 samples

    print("Loading tokenizer and model...")
    tokenizer = GPT2Tokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    def tokenize_fn(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=256,
        )

    print("Tokenizing...")
    tokenized_train = dataset["train"].map(
        tokenize_fn, batched=True, remove_columns=dataset["train"].column_names
    )

    model = GPT2LMHeadModel.from_pretrained(MODEL_NAME)
    model.resize_token_embeddings(len(tokenizer))

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        overwrite_output_dir=True,
        per_device_train_batch_size=2,
        num_train_epochs=1,
        learning_rate=5e-5,
        logging_steps=50,
        save_steps=500,
        save_total_limit=1,
        report_to=[],  # no wandb
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )

    print("Starting training...")
    trainer.train()

    print("Saving model and tokenizer...")
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Saved fine-tuned model to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
