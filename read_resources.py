from pathlib import Path
from pypdf import PdfReader


def read_txt(file_path):
    
    file = Path(file_path)
    text = file.read_text(encoding="utf-8")
    return [{"resource": file.name, "page": None, "text": text}]


def read_pdf(file_path):
   
    file = Path(file_path)
    reader = PdfReader(file)
    records = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""  # image-only pages may give no text

        if not text.strip():
            print(f"WARNING: {file.name} p. {page_number}: no text (scanned page?)")
            continue

        records.append({"resource": file.name, "page": page_number, "text": text})

    return records


def read_documents(folder_path):
   
    folder = Path(folder_path)
    documents = []

    for file in sorted(folder.iterdir()):
        if not file.is_file():
            continue

        suffix = file.suffix.lower()  # ".PDF" and ".pdf" are treated the same

        if suffix == ".txt":
            records = read_txt(file)
        elif suffix == ".pdf":
            records = read_pdf(file)
        else:
            print(f"SKIPPED: {file.name} (unsupported file type)")
            continue

       
        documents.extend(records)

    return documents


def print_summary(documents):
    
    for doc in documents:
        page = f"p. {doc['page']}" if doc["page"] is not None else "-"
        preview = doc["text"][:100].replace("\n", " ")
        print(f"{doc['resource']:<20} {page:<7} {len(doc['text']):>7} chars | {preview}")


if __name__ == "__main__":
    documents = read_documents("Documents")
    print_summary(documents)
    print("-" * 60)
    print(f"Total records: {len(documents)}")
    print(f"Unique files : {len({doc['resource'] for doc in documents})}")
