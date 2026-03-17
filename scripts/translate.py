from transformers import MarianMTModel, MarianTokenizer

model_name = "model/multilingual_finetuned"
print(f" Loading model from {model_name}...")

tokenizer = MarianTokenizer.from_pretrained(model_name)
model = MarianMTModel.from_pretrained(model_name)

def translate(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    translated = model.generate(**inputs)
    return tokenizer.decode(translated[0], skip_special_tokens=True)


examples = {
    "Nepali": "यहाँको मौसम सधैं सारो सुन्दर र शान्ति मेरो मनलाई शान्त बनाउँछ।",
    "Sinhala": "මට දැක්කාම හිතනවා අපි එකට යනවා කියලා ඒක අමුතුයි.",
}

for lang, sentence in examples.items():
    print(f"\n🌐 {lang}: {sentence}")
    print("➡️ English:", translate(sentence))
