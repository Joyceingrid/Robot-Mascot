from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from embedding_cache import EmbeddingCache  # import depuis l'autre fichier

class Indexeur:
    def __init__(self, embedding_cache: EmbeddingCache, collection):
        self.embedding_cache = embedding_cache
        self.collection = collection
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=400, chunk_overlap=50
        )

    def deja_indexe(self) -> bool:
        return self.collection.count() > 0

    def indexer(self, docs: list, nom_fichier: str) -> int:
        chunks = self.splitter.split_documents(docs)
        textes = [c.page_content for c in chunks if c.page_content.strip()]
        if not textes:
            return 0
        embeddings = self.embedding_cache.encoder(textes)
        ids = [f"{Path(nom_fichier).stem}_{i}" for i in range(len(textes))]
        metadatas = [{"source": nom_fichier} for _ in textes]
        self.collection.add(
            documents=textes, embeddings=embeddings,
            ids=ids, metadatas=metadatas
        )
        return len(textes)