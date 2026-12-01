
from pathlib import Path
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

# Location of the existing Lab 5 project
LAB5_DIR = Path(r"E:\University Ai Assistant\university-ai-assistant")

# Connect to the existing ChromaDB
DB_PATH = LAB5_DIR / "chroma_db"

print("Connecting to the Lab 5 vector database...")

embeddings = OllamaEmbeddings(
    model="qwen3-embedding:0.6b"
)

vectorstore = Chroma(
    collection_name="university_documents",
    embedding_function=embeddings,
    persist_directory=str(DB_PATH)
)

print("Database connection successful!")

# Search the existing university documents
question = "What information is available about the university award programme?"

results = vectorstore.similarity_search(question, k=3)

print(f"\nRetrieved {len(results)} document chunks:\n")

for i, document in enumerate(results, start=1):
    print(f"--- Result {i} ---")
    print("Source:", document.metadata.get("filename", "Unknown"))
    print("Page:", document.metadata.get("page", "Unknown"))
    print("Content:")
    print(document.page_content[:500])
    print()
