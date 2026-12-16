import logging
import os
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer

BASE = Path(__file__).parent
load_dotenv(BASE / ".env")
logging.basicConfig(filename=BASE / "bot.log", level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
MAX_DISTANCE = 0.8  # higher = accept weaker matches
UNKNOWN = "Sorry, I couldn't find that in the internship documents. Please ask your mentor."
SYSTEM = f"""You are an intern support assistant. Answer only from the CONTEXT.
If the context does not contain the answer, reply exactly: {UNKNOWN}
If you use a SAMPLE source, say that it is sample information."""


def load_chunks():
    """One chunk per '## ' section."""
    chunks = []
    for path in sorted((BASE / "data").glob("*.md")):
        for section in path.read_text(encoding="utf-8").split("\n## ")[1:]:
            title, _, body = section.partition("\n")
            chunks.append({"text": f"{title}\n{body.strip()}",
                           "source": f"{path.name} > {title}"})
    return chunks


class Bot:
    def __init__(self):
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        db = chromadb.PersistentClient(path=str(BASE / "chroma_db"))
        # rebuild on start so edits to data/ are picked up
        if "docs" in [getattr(c, "name", c) for c in db.list_collections()]:
            db.delete_collection("docs")
        self.col = db.create_collection("docs", metadata={"hnsw:space": "cosine"})
        chunks = load_chunks()
        texts = [c["text"] for c in chunks]
        self.col.add(ids=[str(i) for i in range(len(chunks))], documents=texts,
                     embeddings=self.embedder.encode(texts).tolist(),
                     metadatas=[{"source": c["source"]} for c in chunks])

    def retrieve(self, query, k=3):
        res = self.col.query(
            query_embeddings=self.embedder.encode([query]).tolist(), n_results=k)
        return [(doc, meta["source"]) for doc, meta, dist in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0])
            if dist <= MAX_DISTANCE]

    def answer(self, question, history):
        """history: list of {'role', 'content'}. Returns (answer, sources)."""
        previous = [m["content"] for m in history if m["role"] == "user"][-1:]
        hits = self.retrieve(question)
        if not hits and previous:  # short follow-up such as "and after that?"
            hits = self.retrieve(f"{previous[0]} {question}")
        if not hits:
            logging.info("Out of scope: %s", question)
            return UNKNOWN, []
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is missing. Add it to the .env file.")
        context = "\n\n".join(f"[{source}]\n{doc}" for doc, source in hits)
        chat = "\n".join(f"{m['role']}: {m['content']}" for m in history[-4:])
        client = genai.Client(api_key=key)
        reply = client.models.generate_content(
            model=MODEL,
            contents=f"CONTEXT:\n{context}\n\nCHAT SO FAR:\n{chat}\n\nQUESTION: {question}",
            config=types.GenerateContentConfig(system_instruction=SYSTEM),
        ).text
        if not reply:
            raise RuntimeError("The model returned an empty reply.")
        sources = [] if reply.strip() == UNKNOWN else [s for _, s in hits]
        return reply, sources
