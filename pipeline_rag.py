import chromadb
from openai import OpenAI
from pathlib import Path

# imports depuis les autres fichiers
from embedding_cache import EmbeddingCache
from document_loader import DocumentLoader
from indexeur import Indexeur
from rag_query_engine import RAGQueryEngine

class PipelineRAG:
    def __init__(self, dossier: str):
        self.dossier = dossier
        self.embedding_cache = EmbeddingCache(
            "paraphrase-multilingual-MiniLM-L12-v2",
            "./cache_embeddings.json"
        )
        self.client_llm = OpenAI(base_url="http://localhost:1234/v1", api_key="lm-studio")
        chroma_client = chromadb.PersistentClient(path="./chroma_persistante")
        self.collection = chroma_client.get_or_create_collection("mes_documents")
        self.loader = DocumentLoader()
        self.indexeur = Indexeur(self.embedding_cache, self.collection)
        self.query_engine = RAGQueryEngine(self.embedding_cache, self.collection, self.client_llm)

    def indexer_dossier(self):
        if self.indexeur.deja_indexe():
            print(f"✅ Déjà indexé ({self.collection.count()} chunks).\n")
            return
        fichiers = [
            f for f in Path(self.dossier).rglob("*")
            if f.suffix.lower() in DocumentLoader.EXTENSIONS
        ]
        for fichier in fichiers:
            docs = self.loader.charger(str(fichier))
            if docs:
                n = self.indexeur.indexer(docs, fichier.name)
                print(f"✅ {fichier.name} — {n} chunks")

    def lancer(self):
        self.indexer_dossier()
        print("\nPosez vos questions ('quitter' pour arrêter)\n")
        while True:
            question = input("Vous : ").strip()
            if question.lower() in ("quitter", "exit"):
                break
            if question:
                print("\n💬", self.query_engine.repondre(question), "\n")