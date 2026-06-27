from sentence_transformers import SentenceTransformer

model = SentenceTransformer("BAAI/bge-small-en-v1.5")
emb_chunks = model.encode(chunks, normalize_embeddings=True)
emb_query  = model.encode([query], normalize_embeddings=True)
scores = emb_query @ emb_chunks.T   # (1, N) similarity matrix