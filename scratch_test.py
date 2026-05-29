from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

print("--- Loading T5 model and tokenizer manually ---")
tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")

prompt = (
    "Answer the question based only on the context provided. "
    "If the context does not contain the answer, say 'I don't know based on uploaded documents.'\n\n"
    "Context:\n"
    "The capital of France is Paris. It is known as the City of Light.\n\n"
    "Question:\n"
    "What is the capital of France?\n\n"
    "Answer:"
)

print("\n--- Generating Answer ---")
inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(**inputs, max_length=256)
answer = tokenizer.decode(outputs[0], skip_special_tokens=True)

print("Generated Answer:")
print(repr(answer))
