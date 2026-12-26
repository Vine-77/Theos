
import chromadb
from ollama import embed

# Connect to the existing ChromaDB database
client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = client.get_collection(
    name="bible_verses"
)


def retrieve_verses(question: str, limit: int = 5):

    # Convert the user's question into an embedding
    response = embed(
        model="nomic-embed-text",
        input=question
    )

    question_embedding = response["embeddings"][0]

    # Search for the most relevant Bible verses
    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=limit
    )

    verses = []

    for document, metadata in zip(
        results["documents"][0],
        results["metadatas"][0]
    ):
        verses.append({
            "reference": metadata["reference"],
            "text": document
        })
    for verse in verses:
        print(verse["reference"], "-", verse["text"])
    return verses
