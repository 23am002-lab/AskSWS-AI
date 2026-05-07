from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "documents"
EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME",
    "sentence-transformers/all-MiniLM-L6-v2"
)
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "swsaites")
PINECONE_INDEX_HOST = os.getenv("PINECONE_INDEX_HOST")
PINECONE_NAMESPACE = os.getenv("PINECONE_NAMESPACE", "default")
PINECONE_CLOUD = os.getenv("PINECONE_CLOUD", "aws")
PINECONE_REGION = os.getenv("PINECONE_REGION", "us-east-1")
INDEX_DIMENSION = 384

def get_embedding_model() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)


def load_documents():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Document folder not found: {DATA_PATH}")

    documents = []

    for file_path in sorted(DATA_PATH.glob("*.pdf")):
        print(f"Loading {file_path.name}")

        loader = PyMuPDFLoader(str(file_path))
        docs = loader.load()

        for doc in docs:
            doc.metadata["source"] = file_path.name

        documents.extend(docs)

    return documents


def split_documents(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    return text_splitter.split_documents(documents)


def get_pinecone_index():
    api_key = os.getenv("PINECONE_API_KEY")

    if not api_key:
        raise ValueError("PINECONE_API_KEY is missing from the environment.")

    pinecone = Pinecone(api_key=api_key)

    if PINECONE_INDEX_HOST:
        return pinecone.Index(host=PINECONE_INDEX_HOST)

    index_names = pinecone.list_indexes()

    try:
        existing_indexes = index_names.names()
    except AttributeError:
        existing_indexes = [index.name for index in index_names]

    if PINECONE_INDEX_NAME not in existing_indexes:
        pinecone.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=INDEX_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(
                cloud=PINECONE_CLOUD,
                region=PINECONE_REGION
            )
        )

    return pinecone.Index(PINECONE_INDEX_NAME)


def ingest_documents():
    load_dotenv()

    documents = load_documents()

    if not documents:
        raise ValueError(f"No PDF files found in {DATA_PATH}")

    chunks = split_documents(documents)

    print(f"Created {len(chunks)} chunks")

    embedding_model = get_embedding_model()
    index = get_pinecone_index()

    if PINECONE_NAMESPACE:
        index.delete(delete_all=True, namespace=PINECONE_NAMESPACE)

    embeddings = embedding_model.embed_documents(
        [chunk.page_content for chunk in chunks]
    )

    vectors = []

    for position, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
        source = chunk.metadata.get("source", "unknown")
        page = chunk.metadata.get("page", chunk.metadata.get("page_number", ""))
        vector_id = f"{source}-{page}-{position}"

        vectors.append(
            (
                vector_id,
                embedding,
                {
                    "text": chunk.page_content,
                    "source": source,
                    "page": page,
                }
            )
        )

    if vectors:
        index.upsert(vectors=vectors, namespace=PINECONE_NAMESPACE)

    print(
        f"Embeddings stored successfully in Pinecone index '{PINECONE_INDEX_NAME}'."
    )


if __name__ == "__main__":
    ingest_documents()