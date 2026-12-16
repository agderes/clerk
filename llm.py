import requests
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import numpy as np
from read_resources import read_documents
from chunker import chunk_documents
from hybrid_search import hybrid_search


INSTRUCTIONS = """
    Use only the sources below. If the answer is not in them, say that the documents don't contain this information. 
    Cite the source you used for each piece of information as [1], [2].
    Answer in the same language as the question. Even if you don't know the answer when you say 
    """


OLLAMA_URL =  "http://localhost:11434/api/chat"


def ask_ollama(prompt, lan_model="gemma3:4b"):
    data = {
        "model": lan_model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
    }
    response = requests.post(OLLAMA_URL, json=data)
    
    response.raise_for_status()
    r = response.json()
    return r['message']['content']
    

def build_prompt(question, results):
    
    context = []
    for no, (chunk, _) in enumerate(results, start=1):
        context.append(f"[{no}] {chunk['resource']} > {chunk['heading']} \n {chunk['text']}")

    context = "\n\n".join(context)
    prompt = f"{INSTRUCTIONS} \n Sources: {context} \n Question:{question}"
    return prompt


if __name__ == "__main__":
    # print(answer)
    load_dotenv()
    SIZE = 500
    
    chunks = chunk_documents(read_documents("Documents"), SIZE)
    embeddings = np.load("embeddings.npy")
    model = SentenceTransformer("intfloat/multilingual-e5-small")
    
    

    while True:
        question = input("Ask me anything :) \n").strip()
        if not question:
            break
        if question == "q":
            break
        results = hybrid_search(question, chunks, embeddings, model)
        prompt = build_prompt(question, results)
        
        print("=" * 100)
        answer = ask_ollama(prompt)
        print(f"Answer: {answer}")
        print("Sources:")
        for no, (chunk, _) in enumerate(results, start=1):
            print(f"[{no}] {chunk['resource']} > {chunk['heading'] or ''}")