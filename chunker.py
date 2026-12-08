import re
from read_resources import read_documents


def split_fixed(text, size, overlap):
    text_len = len(text)
    step = size - overlap
    data = []
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    
    for start in range(0, text_len, step):
        get_chunk = text[start:start + size]
        data.append(get_chunk)
        if start + size >= text_len:
            break

    return data


def split_paragraphs(text):
    clean_lines = []
    for line in text.split("\n"):
        clean_lines.append(line.strip())
    
    clean_text = "\n".join(clean_lines)
   
    t_list = clean_text.split("\n\n")
    p_list = []
    for paragraph in t_list:
        paragraph = paragraph.strip()
        if paragraph:
            p_list.append(paragraph)
    return p_list

          
def pack_paragraphs(paragraphs, size, separator="\n\n"):
    chunks = []
    current = ""
    for paragraph in paragraphs:
        if current == "":
            candidate = paragraph
        else:
            candidate = current + separator + paragraph
        if len(candidate) <= size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = paragraph
       
    if current:
        chunks.append(current)
    return chunks


def split_sentences(text):
    clean_t_l = []
    clean_text = re.split(r"(?<=[.!?])\s+", text)
    for t in clean_text:
        t = t.strip()
        if t:
            clean_t_l.append(t)
    return clean_t_l


def chunk_text(text, size):
    paragraphs = split_paragraphs(text)
    chunks = []

    for paragraph in paragraphs:
        if len(paragraph) <= size:
            chunks.append(paragraph)
        else:
            pieces = []
            sentences = split_sentences(paragraph)
            for sentence in sentences:
                sentence = split_long_sentence(sentence, size)
                pieces.extend(sentence)
            chunks.extend(pack_paragraphs(pieces, size, " "))

    return pack_paragraphs(chunks,size)


def split_long_sentence(sentence, size):
    pieces = []
    if len(sentence) <= size:
        return [sentence]
    else:
        lines = sentence.split("\n")
        for line in lines:
            if len(line) <= size:
                pieces.append(line)
            else:
                fixed_sentences = split_fixed(line, size, 0)
                pieces.extend(fixed_sentences)

    return pack_paragraphs(pieces, size, "\n")


def is_heading(line):
    line = line.strip()
    return bool(line) and len(line) < 60 and not line.endswith((".", "!", "?"))


def split_sections(text):
    sections = []
    heading = None
    body = []
    for paragraph in split_paragraphs(text):
        first, _, rest = paragraph.partition("\n")
        if rest and is_heading(first):
            if body:
                sections.append({"heading": heading, "text": "\n\n".join(body)})
            heading = first
            body = [rest]
        else:
            body.append(paragraph)

    if body:
        sections.append({"heading": heading, "text": "\n\n".join(body)})
    return sections


def chunk_sections(text, size):
    chunks = []
    for section in split_sections(text):
        for piece in chunk_text(section["text"], size):
            chunks.append({"heading": section["heading"], "text": piece})
    return chunks


def chunk_documents(documents, size):
    data = []
    for doc in documents:
        text = doc["text"]
        chunks = chunk_sections(text, size)
        for no, chunked in enumerate(chunks, start = 1):
            data.append({"resource": doc['resource'], "page": doc['page'], "heading": chunked['heading'], "chunk": no, "text": chunked['text']})

    return data


def report(name, text, size):
    chunks = chunk_text(text, size)
    longest = max(len(c) for c in chunks)
    too_long = sum(1 for c in chunks if len(c) > size)
    print("*" * 100)
    print(name)
    print(f"Total chunks: {len(chunks)}")
    print(f"Longest chunk: {longest}")
    print(f"Chunks bigger than {size}: {too_long}")

if __name__ == "__main__":
    SIZE = 500
    docs = read_documents("Documents")

    print(split_long_sentence("abc\ndef\nghijklmnop", 7))  # ['abc\ndef', 'ghijklm', 'nop']
    print(is_heading("Moons"), is_heading("Mars has two moons."), is_heading(""))  # True False False

    for doc in docs:
        if doc["resource"] == "mars_facts.txt":
            report("Mars", doc["text"], SIZE)
            print("-" * 100)
            for section in split_sections(doc["text"]):
                print(section["heading"], "|", len(section["text"]))
            print("-" * 100)
            chunks = chunk_sections(doc["text"], SIZE)
            print(f"Chunks with headings: {len(chunks)}")
            for chunk in chunks[5:8]:
                print(f"[{chunk['heading']}] {chunk['text'][:60]!r}")
        if doc["resource"] == "jupiter_wiki.pdf" and doc["page"] == 1:
            report("Jupiter page 1", doc["text"], SIZE)

    
    print("=" * 100)
    chunks = chunk_documents(docs, SIZE)
    print(f"Total chunks: {len(chunks)}")

    longest = max(len(c['text']) for c in chunks)
    print(f"Longest chunk: {longest}")

    too_long = sum(1 for c in chunks if len(c['text']) > SIZE)
    print(f"Chunks bigger than {SIZE}: {too_long}")

    has_resource = all(c['resource'] for c in chunks)
    print(f"Every chunk has a resource: {has_resource}")

    no_heading = sum(1 for c in chunks if c['heading'] is None)
    print(f"Chunks without heading: {no_heading}")

    for c in chunks[:3]:
        print(f"{c['resource']} › {c['heading']} (chunk {c['chunk']}): {c['text'][:60]!r}")
        




