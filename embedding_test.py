from sentence_transformers import SentenceTransformer
model = SentenceTransformer("intfloat/multilingual-e5-small") 
query = "query: Mars'ın uyduları nelerdir?"
passages = ["passage: Mars has two small moons, Phobos and Deimos.",
           "passage: Earth's length of day is 23.9 hours.",
           "passage: Olympus Mons is the largest volcano in the solar system."]

query_vec = model.encode(query, normalize_embeddings=True)
passage_vec = model.encode(passages, normalize_embeddings=True)

print(f"Shape of query vector: {query_vec.shape}")
print(f"First 5 query values: {query_vec[:5]}")
for no, chunk in enumerate(passage_vec):
    print(f"Similarity {no}:  {query_vec @ chunk}")


