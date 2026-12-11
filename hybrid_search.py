from read_resources import read_documents
from chunker import chunk_documents
from sentence_transformers import SentenceTransformer
import numpy as np
from dotenv import load_dotenv
import keyword_search as ks
from semantic_search import semantic_search

def hybrid_search(query, chunks, embeddings, model, top_k=3):
    result= {}
    keyword_search_result = ks.bm25_search(query, chunks, ks.all_tokens(chunks), ks.count_words(chunks), ks.avg_len(chunks), topk_k=50)
    semantic_search_result = semantic_search(semantic_query(query), chunks, embeddings, model, top_k=50)
    for rank, (chunk, point) in enumerate(keyword_search_result[:50], start=1):
        chunk_index = chunks.index(chunk)
        result[chunk_index] = result.get(chunk_index, 0) + 1 / (60 + rank)
        
    for rank, (chunk, point) in enumerate(semantic_search_result[:50], start=1):
        chunk_index = chunks.index(chunk)
        result[chunk_index] = result.get(chunk_index, 0) + 1 / (60 + rank)
        
    best = sorted(result.items(), key=lambda pair: pair[1], reverse=True)[:top_k]
    data = []
    for chunk_index, point in best:
        data.append((chunks[chunk_index], point))
    return data


def semantic_query(query):
    return f"query: {query}"

if __name__ == "__main__":
    load_dotenv()
    model = SentenceTransformer("intfloat/multilingual-e5-small")
    embeddings = np.load("embeddings.npy")
    SIZE = 500
    chunks = chunk_documents(read_documents("Documents"), SIZE)
    queries = ["Mars'ın uyduları nelerdir?", "How many moons does Mars have", "length of day on Earth"]
    all_tokens = ks.all_tokens(chunks)
    df = ks.count_words(chunks)
    avg_len = ks.avg_len(chunks) 

    for query in queries:
        print(query)
        print("="*100)
        results = {
            "bm25": ks.bm25_search(query, chunks, all_tokens, df, avg_len, topk_k=3),
            "semantic": semantic_search(semantic_query(query), chunks, embeddings, model, top_k=3),
            "hybrid": hybrid_search(query, chunks, embeddings, model),
        }
        for name, search_result in results.items():
            print(name)
            for no, (chunk, point) in enumerate(search_result, start = 1):
                print(f"  {no}. {round(float(point), 4)} {chunk['resource']} > {chunk['heading']} \n {chunk['text']}")
        print("="*100)
