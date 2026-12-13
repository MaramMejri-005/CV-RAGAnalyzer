from rag.llm import ask_json

print(ask_json('Réponds uniquement en JSON : {"message": "..."}', "Dis bonjour en une phrase."))
