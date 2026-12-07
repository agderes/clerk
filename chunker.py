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

def chunk_documents(documents, size, overlap):
    data = []
    for doc in documents:
        text = doc["text"]
        chunks = split_fixed(text, size, overlap)
        for no, chunked in enumerate(chunks, start = 1):
            data.append({"resource": doc['resource'], "page": doc['page'], "chunk": no, "text": chunked})

    return data
          
            
if __name__ == "__main__":
    SIZE = 500
    OVERLAP = 50
    docs = read_documents("Documents")
    result = []
    for d in docs:
        if d['resource'] == "mars_facts.txt":
            p_c = split_paragraphs(d['text'])
            print(f"Paragraph count: {len(p_c)}")
            longest = max(len(p) for p in p_c)
            print(f"the longest paragraph is: {longest}")
            for p_no,pa in enumerate(p_c[:3], start = 1):
                print("="*60)
                print(p_no)
                print(pa)

    # for size in [200,500,1000]:
        # print("="*60)
        
        # SIZE = size
        # OVERLAP = size // 10
        # print(f"size: {SIZE} -  overlap: {OVERLAP}")
        # result = chunk_documents(docs, SIZE, OVERLAP)
        # print(f"Total chunks:{len(result)}")
        # avg = sum(len(chunk['text']) for chunk in result)/len(result)
        # print(f"Average chunk length: {avg:.1f}")
        # #preview first 3
        # for chunk in result[:3]:
        #     print(chunk['resource'], chunk['page'], chunk['chunk'], chunk['text'][:60])
         
        # print(f"last chunk: {result[0]['text'][-OVERLAP:]}")
        # print(f"second fisrt chunk: {result[1]['text'][:OVERLAP]}")
        # #overlap check
        # verify_overlap = result[0]['text'][-OVERLAP:] == result[1]['text'][:OVERLAP]
        # print(f"Overlap verification: {verify_overlap}")
        # #search keyword
        # for chunk in result:
        #     if "Olympus" in chunk['text']:
        #         print(f"olympus : {chunk['text']}")
        #         print(chunk['resource'], chunk['page'], chunk['chunk'])
        #         break
        # else:
        #     print("No keyword found")
        
   
        


