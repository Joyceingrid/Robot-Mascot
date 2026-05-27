from embedding_cache import EmbeddingCache  # import

class RAGQueryEngine:
    def __init__(self, embedding_cache: EmbeddingCache, collection, client_llm):
        self.embedding_cache = embedding_cache
        self.collection = collection
        self.client_llm = client_llm

    def repondre(self, question: str, n_results: int = 3) -> str:
        query_embedding = self.embedding_cache.encoder([question])
        results = self.collection.query(
            query_embeddings=query_embedding, n_results=n_results
        )
        if not results["documents"][0]:
            return "Aucun document pertinent trouvé."

        contexte = "\n\n---\n\n".join([
            f"[Source : {meta['source']}]\n{doc}"
            for doc, meta in zip(results["documents"][0], results["metadatas"][0])
        ])
        prompt = f"""Réponds UNIQUEMENT sur ce contexte.
CONTEXTE : {contexte}
QUESTION : {question}
RÉPONSE :"""
        response = self.client_llm.chat.completions.create(
            model="local-model",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=512, temperature=0.3,
        )
        return response.choices[0].message.content