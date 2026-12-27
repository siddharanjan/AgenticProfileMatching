"""Resume adaptation of Milestone 2 BM25, Chroma and reciprocal rank fusion."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from rag.chunking import structure_chunks
from core.screening import normalize


def tokenize(text):
    return re.findall(r"[a-z0-9]+", normalize(text))


def reciprocal_rank_fusion(rankings, k=60):
    scores = {}
    for ranking in rankings:
        for rank, key in enumerate(dict.fromkeys(ranking), 1):
            scores[key] = scores.get(key, 0) + 1 / (k + rank)
    return scores


class ResumeIndex:
    embed_query = None

    def __init__(self, docs, sources=None):
        self.inventory = sorted(docs)
        self.chunks = {}
        for cid in self.inventory:
            source = (sources or {}).get(cid, cid)
            for chunk in structure_chunks(cid, docs[cid], source):
                self.chunks[chunk["chunk_id"]] = chunk
        if not self.chunks:
            raise ValueError("No searchable resume text")
        self.bm25 = BM25Okapi(
            [tokenize(c["text"]) or [""] for c in self.chunks.values()]
        )
        # Avoid negative weights for common skills in small collections.
        self.bm25.idf = {k: max(v, 0.001) for k, v in self.bm25.idf.items()}
        self.collection = None

    def enable_vectors(
        self, directory, embed, model, name="resume_profiles", embed_query=None
    ):
        import chromadb
        from chromadb.config import Settings

        if not name.startswith("resume_"):
            raise ValueError("Use a dedicated resume_ collection.")
        client = chromadb.PersistentClient(
            path=str(Path(directory).resolve()),
            settings=Settings(anonymized_telemetry=False),
        )
        # A new inventory or embedding model gets a separate collection.
        data = json.dumps([model, self.chunks], sort_keys=True).encode()
        fingerprint = hashlib.sha256(data).hexdigest()[:24]
        collection = client.get_or_create_collection(
            name=f"{name}_{fingerprint}",
            embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
            metadata={"embedding_model": model},
        )
        existing = set(collection.get(include=[])["ids"])
        pending = [c for key, c in self.chunks.items() if key not in existing]
        for start in range(0, len(pending), 96):
            batch = pending[start : start + 96]
            vectors = embed([c["section"] + "\n" + c["text"] for c in batch])
            collection.upsert(
                ids=[c["chunk_id"] for c in batch],
                embeddings=vectors,
                documents=[c["text"] for c in batch],
                metadatas=[{k: v for k, v in c.items() if k != "text"} for c in batch],
            )
        self.collection = collection
        self.embed = embed
        self.embed_query = embed_query or embed
        self.last_query = None

    def vector_ranking(self, question):
        if question != self.last_query:
            self.query_vectors = (self.embed_query or self.embed)([question])
            self.last_query = question
        found = self.collection.query(
            query_embeddings=self.query_vectors,
            n_results=len(self.chunks),
            include=["distances"],
        )
        distances = dict(zip(found["ids"][0], found["distances"][0], strict=True))
        if distances.keys() != self.chunks.keys():
            # Approximate search can miss neighbors in a cluster of duplicate vectors.
            # We need an exhaustive ranking for this small inventory. Reuse stored vectors.
            stored = self.collection.get(include=["embeddings"])
            vectors = np.asarray(stored["embeddings"], dtype=float)
            query = np.asarray(self.query_vectors[0], dtype=float)
            norms = np.linalg.norm(vectors, axis=1) * np.linalg.norm(query)
            similarity = np.divide(
                vectors @ query, norms, out=np.zeros_like(norms), where=norms > 0
            )
            distances = dict(zip(stored["ids"], 1 - similarity, strict=True))
        return sorted(
            self.chunks, key=lambda key: (round(float(distances[key]), 6), key)
        )

    def search(self, question):
        scores = self.bm25.get_scores(tokenize(question))
        keyword = sorted(zip(self.chunks, scores), key=lambda pair: -pair[1])
        rankings = [[key for key, score in keyword if score > 0]]
        if self.collection is not None and question.strip():
            rankings.append(self.vector_ranking(question))
        fused = reciprocal_rank_fusion(rankings)
        # First hit determines candidate order. Multiple chunks never earn extra votes.
        grouped = {}
        for key in sorted(fused, key=lambda k: (-fused[k], k)):
            cid = self.chunks[key]["candidate_id"]
            grouped.setdefault(cid, []).append(key)
        for cid in self.inventory:
            grouped.setdefault(cid, [])
        return grouped


def enable_cohere(index):
    import os

    import cohere

    from core.config import load_cohere_config

    load_cohere_config()  # Load local configuration and check credentials.
    client = cohere.ClientV2(api_key=os.getenv("COHERE_API_KEY"), timeout=30)
    model = "embed-v4.0"

    def embedder(input_type):
        def embed(texts):
            result = client.embed(
                model=model,
                texts=texts,
                input_type=input_type,
                embedding_types=["float"],
            )
            return result.embeddings.float_

        return embed

    index.enable_vectors(
        os.getenv("CHROMA_DIRECTORY", "./data/chroma"),
        embedder("search_document"),
        model,
        os.getenv("CHROMA_COLLECTION", "resume_profiles"),
        embed_query=embedder("search_query"),
    )
