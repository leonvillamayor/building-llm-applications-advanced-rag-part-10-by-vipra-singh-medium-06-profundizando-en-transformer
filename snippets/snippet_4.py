from transformers import T5ForConditionalGeneration, AutoTokenizer

tok   = AutoTokenizer.from_pretrained("google/flan-t5-base")
model = T5ForConditionalGeneration.from_pretrained("google/flan-t5-base")

def rewrite(q: str) -> str:
    prompt = f"Rewrite the question to be more specific and search-friendly: {q}"
    out = model.generate(**tok(prompt, return_tensors="pt"), max_length=64)
    return tok.decode(out[0], skip_special_tokens=True)