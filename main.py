from pipeline_rag import PipelineRAG
import torch

if torch.cuda.is_available():
    print(f"✅ GPU disponible : {torch.cuda.get_device_name(0)}")
    print(f"   VRAM totale : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
else:
    print("❌ Pas de GPU détecté — le LLM tourne sur CPU")
if __name__ == "__main__":
    pipeline = PipelineRAG(dossier=r"C:\Users\ramis\Documents")
    pipeline.lancer()