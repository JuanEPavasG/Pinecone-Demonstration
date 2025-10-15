from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer

# Cargar modelo de embeddings optimizado para QA
model = SentenceTransformer("multi-qa-MiniLM-L6-cos-v1")

pc = Pinecone(api_key="pcsk_7RAUfs_UWznnFZodpASxLvMgh7BxpoGHjh3a3P8eMx22b5mT4XzzR4h4eSiB21qeL2qQPt")
index = pc.Index("ejemplo2-qa-index")

# Dataset: preguntas y respuestas (metadata)
#ejemplo para leyes
docs = [
    {"id": "art_1", "text": "Artículo 1. Todos los individuos nacen libres e iguales en dignidad y derechos."},
    {"id": "art_2", "text": "Artículo 2. La familia es la base fundamental de la sociedad."},
    {"id": "art_3", "text": "Artículo 3. Nadie podrá ser sometido a tortura ni a tratos crueles, inhumanos o degradantes."},
]

# # embeddings
# items = []
# for doc in docs:
#     vector = model.encode(doc["text"]).tolist()
#     items.append((doc["id"], vector, {"text": doc["text"]}))

# # Insertar
# index.upsert(vectors=items)
# print("Documentos QA insertados en Pinecone.")

# Consulta de ejemplo
#user_query = "¿Qué dice la constitución sobre tortura?"
user_query = "¿Qué dice la constitución sobre libertad?"
query_vector = model.encode(user_query).tolist()

results = index.query(
    vector=query_vector,
    top_k=2,
    include_metadata=True
)

print("\nResultados de la consulta:")
for match in results.matches:
    print(f"- {match.metadata['text']} (score: {match.score:.4f})")
    
    
#Datos para ejemplo de temas
#items.append((doc["id"], vector, {"text": doc["text"], "answer": doc["answer"]}))
#docs = [
#     {"id": "qa1", "text": "El curso de Sistemas Intensivos en Datos cubre Big Data y sistemas distribuidos.", "answer": "El curso trata sobre Big Data y sistemas distribuidos."},
#     {"id": "qa2", "text": "Pinecone es una base de datos de vectores para búsquedas semánticas rápidas.", "answer": "Pinecone sirve para búsquedas semánticas con vectores."},
#     {"id": "qa3", "text": "Sentence Transformers genera embeddings para tareas de NLP.", "answer": "Sentence Transformers convierte texto en embeddings útiles para NLP."},
# ]
# user_query = "¿Para qué sirve Pinecone?"

# results
#print(f"- {match.metadata['answer']} (score: {match.score:.4f})")