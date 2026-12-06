# CV RAG Analyzer

Analyse la compatibilité entre un CV et une offre d'emploi grâce au RAG :
chaque verdict est justifié par un extrait du CV.

Projet en cours 

## Pipeline prévu
CV → parsing → chunks → embeddings → ChromaDB
Offre → exigences (LLM) → retrieval → jugement (LLM) → score
