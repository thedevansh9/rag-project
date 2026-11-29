import argparse
import os
import re
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams
import requests


def clean_page_text(text: str) -> str:
    """Remove repetitive study tips and page footers to improve embedding accuracy."""
    text = re.sub(r"Study tip:.*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"DBMS \| 100 Important Questions and Answers.*", "", text)
    text = re.sub(r"Page \d+ of \d+", "", text)
    return text.strip()


def load_pdf_source(pdf_source: Path):
    if pdf_source.is_file():
        if pdf_source.suffix.lower() != ".pdf":
            raise ValueError(f"Not a PDF file: {pdf_source}")
        pdf_files = [pdf_source]
    elif pdf_source.is_dir():
        pdf_files = sorted(
            (
                path
                for path in pdf_source.rglob("*")
                if path.is_file() and path.suffix.lower() == ".pdf"
            ),
            key=lambda path: str(path).lower(),
        )
    else:
        raise FileNotFoundError(f"PDF source does not exist: {pdf_source}")

    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in: {pdf_source}")

    documents = []
    for pdf_path in pdf_files:
        print(f"Loading document: {pdf_path}")
        try:
            pdf_documents = PyPDFLoader(str(pdf_path)).load()
            for document in pdf_documents:
                document.page_content = clean_page_text(document.page_content)
                document.metadata["source_file"] = pdf_path.name
                document.metadata["source_path"] = str(pdf_path)
                # PyPDF uses 0-based page indexing; store 1-based page number
                document.metadata["page_num"] = document.metadata.get("page", 0) + 1
            documents.extend(pdf_documents)
        except Exception as exc:
            print(f"Skipping {pdf_path.name}: {exc}")

    if not documents:
        raise RuntimeError("No PDF pages could be loaded.")

    print(
        f"Loaded {len(documents)} Q&A pages from "
        f"{len(pdf_files)} PDF file(s)."
    )
    return documents


def build_rag_chain(documents, db_path: Path):
    print("Initializing FastEmbed and Qdrant...")
    embeddings = FastEmbedEmbeddings()
    
    # Persist Qdrant locally so you don't re-index 100 pages on every run
    client = QdrantClient(path=str(db_path))
    collection_name = "dbms_qa_collection"

    if not client.collection_exists(collection_name):
        print("Creating embeddings and indexing PDF pages into Qdrant...")
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=384, distance=Distance.COSINE),
        )
        vectorstore = QdrantVectorStore(
            client=client,
            collection_name=collection_name,
            embedding=embeddings,
        )
        # Index each page directly as 1 Q&A chunk (no text splitting needed)
        vectorstore.add_documents(documents)
        print("Indexing complete!")
    else:
        print("Loaded existing Qdrant index from disk.")
        vectorstore = QdrantVectorStore(
            client=client,
            collection_name=collection_name,
            embedding=embeddings,
        )

    llm = ChatNVIDIA(
        model="nvidia/nemotron-3.5-lightning-30b-a3b",
        nvidia_api_key=os.getenv("NVIDIA_API_KEY"),
        temperature=0.1,
        max_completion_tokens=1500,
    )
    llm._client.timeout = 180

    # Retrieve top 4 Q&A pages to handle comparison questions (e.g., "3NF vs BCNF")
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a DBMS study assistant. Answer the user's question accurately "
                "based ONLY on the provided Q&A context.\n"
                "- Always cite the source filename and Page number(s) used.\n"
                "- If the answer is not in the context, state that you don't know.\n\n"
                "Context:\n{context}",
            ),
            ("human", "{question}"),
        ]
    )
    rag_chain = prompt | llm | StrOutputParser()
    return retriever, rag_chain


def query_rag(question: str, retriever, rag_chain):
    print("\n" + "=" * 60)
    print(f"Query: {question}")
    print("=" * 60)

    retrieved_documents = retriever.invoke(question)
    print(f"\nRetrieved {len(retrieved_documents)} relevant Q&A page(s):")
    
    formatted_chunks = []
    for index, document in enumerate(retrieved_documents, start=1):
        source_file = document.metadata.get("source_file", "Unknown")
        page_num = document.metadata.get("page_num", "Unknown")
        preview = document.page_content.strip().replace("\n", " ")[:140]
        print(f" [{index}] {source_file} (Page {page_num}): {preview}...")
        
        # Include metadata in the context string sent to the LLM
        formatted_chunks.append(
            f"[Source: {source_file} | Page: {page_num}]\n{document.page_content}"
        )

    context = "\n\n---\n\n".join(formatted_chunks)
    print("\nGenerating response from NVIDIA LLM...")
    
    for attempt in range(1, 4):
        try:
            response = rag_chain.invoke(
                {"context": context, "question": question}
            )
            break
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
            if attempt == 3:
                raise RuntimeError(
                    "The NVIDIA API did not respond after 3 attempts. "
                    "Check your internet connection and API key."
                ) from exc
            print(f"API attempt {attempt} timed out; retrying...")
            time.sleep(5)
            
    print("\nAnswer:")
    print(response)
    print("=" * 60)
    return response


if __name__ == "__main__":
    script_dir = Path(__file__).resolve().parent
    project_dir = script_dir.parent
    load_dotenv(script_dir / ".env")
    load_dotenv(project_dir / ".env")
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Answer DBMS questions from PDF Q&A documents."
    )
    parser.add_argument(
        "pdf_source",
        nargs="?",
        default=str(script_dir),
        help="A PDF file or folder. Folders are searched recursively.",
    )
    parser.add_argument(
        "question",
        nargs="?",
        default=None,
        help="Question to ask. If omitted, enter questions interactively.",
    )
    parser.add_argument(
        "--reindex",
        action="store_true",
        help="Force rebuild the Qdrant vector database if you add new PDFs.",
    )
    args = parser.parse_args()

    if not os.getenv("NVIDIA_API_KEY"):
        parser.exit(
            2,
            "Error: NVIDIA_API_KEY is not set.\n"
            f"Add NVIDIA_API_KEY=your_key to {project_dir / '.env'} "
            "or set it as an environment variable.\n",
        )

    db_path = script_dir / "qdrant_db"
    if args.reindex and db_path.exists():
        import shutil
        shutil.rmtree(db_path)
        print("Cleared existing Qdrant index.")

    pdf_source = Path(args.pdf_source).expanduser().resolve()
    documents = load_pdf_source(pdf_source)
    retriever, rag_chain = build_rag_chain(documents, db_path)

    if args.question:
        query_rag(args.question, retriever, rag_chain)
    else:
        print("\nEnter a question (or 'exit' to quit).")
        while True:
            question = input("\nQuestion: ").strip()
            if question.lower() in {"exit", "quit"}:
                break
            if question:
                query_rag(question, retriever, rag_chain)
