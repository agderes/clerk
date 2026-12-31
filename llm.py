import requests
import truststore
from dotenv import load_dotenv
import os
import re
import json
from sentence_transformers import SentenceTransformer
import numpy as np
from read_resources import read_documents
from chunker import chunk_documents
from hybrid_search import hybrid_search


truststore.inject_into_ssl()

NO_ANSWER = "NO_ANSWER"

INSTRUCTIONS = f"""
    Use only the sources below.
    If the answer is not in them, start your reply with {NO_ANSWER}, then tell the user clearly that
    the documents don't cover it in the same language as the question. Do not cite any source in that case.
    Cite each source separately, like [1][2], never like [1, 2].
    Answer in the same language as the question.
    """


OLLAMA_URL =  "http://localhost:11434/api/chat"
GROQ_URL="https://api.groq.com/openai/v1/chat/completions"



def stream_ollama(prompt, llm_model):
    data= {
        "model": llm_model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True
    }
    response = requests.post(OLLAMA_URL, json=data, stream=True)
    response.raise_for_status()
    r = response.iter_lines()
    for i in r:
        if i == b"":
            continue
        res = json.loads(i)
        yield res['message']['content']

def stream_groq(prompt, llm_model):
    api_key = os.getenv(PROVIDERS["groq"]["key_env"])
    data={
        "model": llm_model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True
        
    }
    response = requests.post(GROQ_URL, json=data, headers={"Authorization": f"Bearer {api_key}"}, timeout=60, stream=True)
    if not response.ok:
        print(response.text)
    response.raise_for_status()
    chunks = response.iter_lines()
    for line in chunks:
        line = line.decode("utf-8")
        if not line:
            continue
        line = line.removeprefix("data: ")

        if line == "[DONE]":
            break
        r = json.loads(line)
        t= r['choices'][0]['delta']
        text = t.get('content')
        if text:
            yield text


PROVIDERS = {
    "ollama": {"model_env": "OLLAMA_MODEL", "default": "gemma3:4b", "key_env": None, "ask": stream_ollama},
    "groq": {"model_env": "GROQ_MODEL", "default": "openai/gpt-oss-20b", "key_env": "GROQ_API_KEY", "ask": stream_groq}
}


def ask_llm(prompt, provider, llm_model):
    if provider not in list(PROVIDERS):
        raise ValueError(f"Unknown LLM provider: {provider}. Supported: {list(PROVIDERS)}")
    ask = PROVIDERS[provider]["ask"]
    return ask(prompt, llm_model)


def remove_footnotes(text):
    return re.sub(r"\[\w{1,3}\]", "", text)


def build_prompt(question, results):
    
    context = []
    for no, (chunk, _) in enumerate(results, start=1):
        context.append(f"[{no}] {chunk['resource']} > {remove_footnotes(chunk['heading'] or '')} \n {remove_footnotes(chunk['text'])}")

    context = "\n\n".join(context)
    prompt = f"{INSTRUCTIONS} \n Sources: {context} \n Question:{question}"
    return prompt


def is_refusal(answer):
    return NO_ANSWER in answer


def clean_answer(answer):
    return answer.replace(NO_ANSWER, "")


def find_citations(answer, source_count):
    cited = set()
    if is_refusal(answer):
        return cited

 
    answer = answer.replace("【", "[").replace("】", "]")

    for inside in re.findall(r"\[([\d,\s\-–]+)\]", answer):
        for part in re.split(r"[,\s]+", inside):
            numbers = re.findall(r"\d+", part)
            if len(numbers) == 2:
                start, end = int(numbers[0]), int(numbers[1])
                cited.update(range(start, end + 1))
            elif len(numbers) == 1:
                cited.add(int(numbers[0]))


    valid = set()
    for no in cited:
        if 1 <= no <= source_count:
            valid.add(no)
    return valid


if __name__ == "__main__":
    load_dotenv()
    llm_provider = os.getenv("LLM_PROVIDER", "ollama")
    if llm_provider not in PROVIDERS:
        raise ValueError(f"Unknown LLM provider: {llm_provider}. Supported: {list(PROVIDERS)}")

    settings = PROVIDERS[llm_provider]

    key_env = settings["key_env"]
    if key_env and not os.getenv(key_env):
        raise ValueError(f"{key_env} is missing in .env (needed for provider: {llm_provider})")

    llm_model = os.getenv(settings["model_env"], settings["default"])

    SIZE = 500
    
    chunks = chunk_documents(read_documents("Documents"), SIZE)
    embeddings = np.load("embeddings.npy")
    model = SentenceTransformer("intfloat/multilingual-e5-small")
    print(f"provider: {llm_provider}")
    print(f"model: {llm_model}")
    

    while True:
        question = input("Ask me anything :) \n").strip()
        if not question:
            break
        if question == "q":
            break
        results = hybrid_search(question, chunks, embeddings, model)
        prompt = build_prompt(question, results)
        
        print("=" * 100)
        answer = ""
        wait = ""
        hold = len(NO_ANSWER) - 1
        for piece in ask_llm(prompt, llm_provider, llm_model):
            answer += piece
            wait = clean_answer(wait + piece)
            print(wait[:-hold], end="", flush=True)
            wait = wait[-hold:]

        print(wait, end="", flush=True)
        print()

        cited = find_citations(answer, len(results))
        if cited:
            print("Sources:")
            for no, (chunk, _) in enumerate(results, start=1):
                if no in cited:
                    print(f"[{no}] {chunk['resource']} > {remove_footnotes(chunk['heading'] or '')}")
        