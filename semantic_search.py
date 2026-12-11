from read_resources import read_documents
from chunker import chunk_documents
import numpy as np
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv



def build_embeddings(chunks, model):
    passages = []
    for chunk in chunks:
        passage = "passage: " + (chunk['heading'] or "") + " " + chunk['text']
        passages.append(passage)

    embeddings = model.encode(passages, normalize_embeddings=True, show_progress_bar=True)
    return embeddings


def semantic_search(query, chunks, embeddings, model, top_k=3):
    result = []
    query_vec = model.encode(query, normalize_embeddings=True)
    scores = embeddings @ query_vec
    top_indices = np.argsort(scores)[::-1][:top_k]
    for i in top_indices:
        result.append((chunks[i], scores[i]))
    return result


if __name__ == "__main__":
    load_dotenv()
    model = SentenceTransformer("intfloat/multilingual-e5-small")
    #question = "Mars'ın uyduları nelerdir?"
    question = "How many moons does Mars have"
    query = f"query: {question}"
    chunks = chunk_documents(read_documents("Documents"),500)
    embeddings = np.load("embeddings.npy")
    search_results = semantic_search(query, chunks, embeddings, model)
    print(question)
    for chunk, point in search_results:
        print("*"*100)
        print(point, chunk['resource'], chunk['heading'], chunk['text'])
    print("="*100)
    c, p = search_results[0]
    print(p, c['resource'], c['heading'], c['text'])
    #embeddings = build_embeddings(chunks, model)
    # print(embeddings.shape)
    # np.save("embeddings.npy", embeddings)