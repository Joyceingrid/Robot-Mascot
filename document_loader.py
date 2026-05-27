from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader

class DocumentLoader:
    EXTENSIONS = {
        ".pdf":  PyPDFLoader,
        ".txt":  TextLoader,
        ".docx": Docx2txtLoader,
    }

    def charger(self, chemin: str) -> list:
        ext = Path(chemin).suffix.lower()
        loader_class = self.EXTENSIONS.get(ext)
        if loader_class is None:
            return []
        try:
            return loader_class(chemin).load()
        except Exception as e:
            print(f"Erreur : {e}")
            return []