from __future__ import annotations

import os

from dotenv import load_dotenv
from pinecone import Pinecone
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME",
    "sentence-transformers/all-MiniLM-L6-v2"
)
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "swsaites")
PINECONE_INDEX_HOST = os.getenv("PINECONE_INDEX_HOST")
PINECONE_NAMESPACE = os.getenv("PINECONE_NAMESPACE", "default")
TOP_K = int(os.getenv("TOP_K", "4"))

embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-1.5-flash"),
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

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
        raise ValueError(
            f"Pinecone index '{PINECONE_INDEX_NAME}' does not exist. Run ingest.py first."
        )

    return pinecone.Index(PINECONE_INDEX_NAME)


def retrieve_documents(query):
    index = get_pinecone_index()
    query_embedding = embedding_model.embed_query(query)
    result = index.query(
        vector=query_embedding,
        top_k=TOP_K,
        include_metadata=True,
        namespace=PINECONE_NAMESPACE
    )

    documents = []

    for match in result.matches or []:
        metadata = match.metadata or {}

        documents.append(
            {
                "text": metadata.get("text", ""),
                "source": metadata.get("source", "unknown"),
                "page": metadata.get("page", "")
            }
        )

    return documents


def ask_question(query):
    docs = retrieve_documents(query)

    if not docs:
        return {
            "answer": "I don't have that information in the company documents.",
            "sources": []
        }

    context = "\n\n".join([
        doc["text"] for doc in docs if doc["text"]
    ])

    sources = list(set([
        doc["source"]
        for doc in docs
        if doc["source"]
    ]))

    prompt = f"""
You are AskSWS AI.

Answer ONLY using the provided company documents.

If the answer is not found in the documents, say:
"I don't have that information in the company documents."

Company Documents Context:
{context}

Question:
{query}
"""

    response = llm.invoke(prompt)

    return {
        "answer": response.content.strip(),
        "sources": sources
    }