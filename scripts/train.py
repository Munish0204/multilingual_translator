from transformers import MarianMTModel, MarianTokenizer, Seq2SeqTrainer, Seq2SeqTrainingArguments, DataCollatorForSeq2Seq
from datasets import load_from_disk
import torch

print("📂 Loading dataset...")
dataset = load_from_disk("data/multilingual_dataset")

model_name = "Helsinki-NLP/opus-mt-mul-en"  
print(f"🔧 Loading model: {model_name}")
tokenizer = MarianTokenizer.from_pretrained(model_name)
model = MarianMTModel.from_pretrained(model_name)

def preprocess_function(examples):
    inputs = examples["src"]
    targets = examples["en"]
    model_inputs = tokenizer(inputs, max_length=128, truncation=True, padding="max_length")
    with tokenizer.as_target_tokenizer():
        labels = tokenizer(targets, max_length=128, truncation=True, padding="max_length")
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

print("🧩 Tokenizing...")
tokenized = dataset.map(preprocess_function, batched=True)

args = Seq2SeqTrainingArguments(
    output_dir="model/multilingual_finetuned",
    evaluation_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    num_train_epochs=3,
    weight_decay=0.01,
    save_total_limit=2,
    predict_with_generate=True,
    fp16=torch.cuda.is_available(),
    logging_steps=10,
    logging_dir="./logs"
)

data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

trainer = Seq2SeqTrainer(
    model=model,
    args=args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["test"],
    tokenizer=tokenizer,
    data_collator=data_collator
)

print("🚀 Starting fine-tuning...")
trainer.train()

print("💾 Saving model...")
model.save_pretrained("model/multilingual_finetuned")
tokenizer.save_pretrained("model/multilingual_finetuned")
print("✅ Model saved successfully.")
