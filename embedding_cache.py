import os, json, hashlib
from sentence_transformers import SentenceTransformer

class EmbeddingCache:
    def __init__(self, model_name: str, cache_path: str):
        self.model = SentenceTransformer(model_name)
        self.cache_path = cache_path
        self.cache = self._charger()

    def _charger(self):
        if os.path.exists(self.cache_path):
            with open(self.cache_path, "r") as f:
                return json.load(f)
        return {}

    def _sauvegarder(self):
        with open(self.cache_path, "w") as f:
            json.dump(self.cache, f)

    def encoder(self, textes: list) -> list:
        resultats, nouveaux = [], {}
        for texte in textes:
            cle = hashlib.md5(texte.encode()).hexdigest()
            if cle in self.cache:
                resultats.append(self.cache[cle])
            else:
                emb = self.model.encode([texte]).tolist()[0]
                self.cache[cle] = emb
                nouveaux[cle] = emb
                resultats.append(emb)
        if nouveaux:
            self._sauvegarder()
        return resultats