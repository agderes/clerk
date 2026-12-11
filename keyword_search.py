import re
import math
from collections import Counter
from read_resources import read_documents
from chunker import chunk_documents

def normalize(text):
    
    return text.replace("İ", "I").lower().replace("ı", "i")


def tokenize(text):
    result = []
    words =  re.findall(r"\w+", normalize(text))
    for word in words:
        result.append(word[:5])
    return result

def score(query_tokens, chunk_tokens):
    return sum(1 for token in query_tokens if token in chunk_tokens)


def bm25_score(query_tokens, chunks_tokens, df, n, avg_len, k1=1.5, b=0.75):
    total_score = 0
    for token in query_tokens:
        tf = chunks_tokens.count(token)
        if tf == 0:
            continue
        length_ratio = len(chunks_tokens) / avg_len
        denominator = tf + k1 * (1 - b + b * length_ratio)
        total_score += idf(token, df, n) * tf * (k1 + 1) / denominator
    return total_score


def search(query, chunks, top_k=3):
    query_tokens = tokenize(query)
    result = []
    for chunk in chunks:
        text = (chunk["heading"] or "") + " " + chunk["text"]
        chunk_tokens = tokenize(text)
        point = score(query_tokens, chunk_tokens)
        result.append((chunk, point))
    result.sort(key=lambda pair: pair[1], reverse=True)
    return result[:top_k]


def bm25_search(query, chunks, all_tokens, df, avg_len, topk_k=3):
    query_tokens = tokenize(query)
    result = []
    for i, chunk in enumerate(chunks):
        point = bm25_score(query_tokens, all_tokens[i], df, len(chunks), avg_len)
        result.append((chunk, point))
    result.sort(key=lambda pair: pair[1], reverse=True)
    return result[:topk_k]


def count_words(chunks):
    df = Counter()
    for chunk in chunks:
        text = (chunk['heading'] or "") + " " + chunk['text']
        df.update(set(tokenize(text)))

    return df

def avg_len(chunks):
    return sum(len(t) for t in all_tokens(chunks)) / len(chunks)


def all_tokens(chunks):
    return [tokenize((chunk['heading'] or "") + " " + chunk['text']) for chunk in chunks]


def idf(word, df,n):
    return math.log((n-df[word] + 0.5) / (df[word] + 0.5) + 1)

if __name__ == "__main__":
    SIZE = 500
    print(normalize("İSTANBUL, IŞIK ve Io"))
    # istanbul, işik ve io
    print(tokenize("Mars'ın uyduları: Phobos ve Deimos!"))
    # ['mars', 'in', 'uydul', 'phobo', 've', 'deimo']
    print(tokenize("Olympus Mons") == tokenize("olympus mons"))
    print(tokenize("İstanbul") == tokenize("istanbul")) 
    # True
    print(count_words([{"heading": None, "text": "mars is red mars"},
                   {"heading": None, "text": "mars is big"}]))
    # Counter({'mars': 2, 'is': 2, 'red': 1, 'big': 1})
    chunks = chunk_documents(read_documents("Documents"), SIZE)
    df = count_words(chunks)
    #all_tokens = [tokenize((c["heading"] or "") + " " + c["text"]) for c in chunks]
    #avg_len = sum(len(t) for t in all_tokens) / len(chunks)
    print(round(avg_len, 1))

    for question in ["Olympus Mons volcano", "length of day on Earth", "Mars'ın uyduları nelerdir?"]:
        print("=" * 80)
        print(question)
        print("--- simple")
        for chunk, points in search(question, chunks):
            print(points, chunk["resource"], "›", chunk["heading"], "|", chunk["text"][:50])
        print("--- bm25")
        for chunk, points in bm25_search(question, chunks, all_tokens(chunks), df, avg_len):
            print(round(points, 2), chunk["resource"], "›", chunk["heading"], "|", chunk["text"][:50])
    # query_tokens = tokenize("length of day on Earth")
    # for i, c in enumerate(chunks):
    #     if c["heading"] == "Length of Day":
    #         print(all_tokens[i], round(bm25_score(query_tokens, all_tokens[i], df, len(chunks), avg_len), 2))
# ['lengt', 'of', 'day', '23', '9', 'hours'] 15.47
    # for question in ["Olympus Mons volcano", "length of day on Earth", "Mars'ın uyduları nelerdir?"]:
    #     print("=" * 80)
    #     print(question)
    #     for chunk, points in search(question, chunks):
    #         print(points, chunk["resource"], "›", chunk["heading"], "|", chunk["text"][:60])