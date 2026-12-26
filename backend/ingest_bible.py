
import json
from pathlib import Path

import chromadb
from ollama import embed

# Locate the Bible dataset
BASE_DIR = Path(__file__).resolve().parent.parent
BIBLE_DIR = BASE_DIR / "data" / "bible"

# Persistent ChromaDB storage
chroma_client = chromadb.PersistentClient(
    path=str(Path(__file__).parent / "chroma_db")
)

collection = chroma_client.get_or_create_collection(
    name="bible_verses"
)


def load_bible():
    documents = []
    metadatas = []
    ids = []

    chapter_files = sorted(
        BIBLE_DIR.glob("chapters/*/*.json"),
        key=lambda p: (int(p.parent.name), int(p.stem))
    )

    for file in chapter_files:
        with open(file, "r", encoding="utf-8") as f:
            chapter_data = json.load(f)

        for verse in chapter_data["verses"]:
            reference = (
                f'{verse["book_name"]} '
                f'{verse["chapter"]}:{verse["verse"]}'
            )

            documents.append(verse["text"])

            metadatas.append({
                "book": verse["book_name"],
                "chapter": verse["chapter"],
                "verse": verse["verse"],
                "reference": reference
            })

            ids.append(reference.replace(" ", "_"))

    print(f"Loaded {len(documents)} verses.")

    # Process in batches
    batch_size = 100

    for start in range(0, len(documents), batch_size):
        end = start + batch_size

        batch_documents = documents[start:end]

        embeddings = embed(
            model="nomic-embed-text",
            input=batch_documents
        )["embeddings"]

        collection.upsert(
            ids=ids[start:end],
            documents=batch_documents,
            metadatas=metadatas[start:end],
            embeddings=embeddings
        )

        print(f"Processed {min(end, len(documents))}/{len(documents)}")

    print("Bible ingestion completed!")


if __name__ == "__main__":
    load_bible()
