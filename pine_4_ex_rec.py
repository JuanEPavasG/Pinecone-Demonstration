from sentence_transformers import SentenceTransformer
from pinecone import Pinecone

# Conectar a Pinecone
pc = Pinecone(api_key="pcsk_7RAUfs_UWznnFZodpASxLvMgh7BxpoGHjh3a3P8eMx22b5mT4XzzR4h4eSiB21qeL2qQPt")
index = pc.Index("ejemplo1-rec-index")

# Cargar modelo de embeddings local (384 dimensiones)
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')


productos = [
    {"id": "prod1", "nombre": "Laptop", "descripcion": "Una laptop ligera ideal para trabajar y viajar", "precio": 3500},
    {"id": "prod2", "nombre": "Mouse", "descripcion": "Mouse inalámbrico con sensor óptico preciso", "precio": 50},
    {"id": "prod3", "nombre": "Monitor", "descripcion": "Monitor 24 pulgadas Full HD con gran calidad de imagen", "precio": 1200},
]

# Crear embeddings a partir de las descripciones
vectors = []
for p in productos:
    emb = model.encode(p["descripcion"]).tolist()
    vectors.append((p["id"], emb, {"nombre": p["nombre"], "precio": p["precio"], "descripcion": p["descripcion"]}))

# Insertar en el índice
index.upsert(vectors=vectors)
print("Productos insertados en Pinecone")

# Consulta del usuario
consulta = "quiero un portátil para viajar"

# Generar embedding de la consulta
consulta_emb = model.encode(consulta).tolist()

# Buscar en Pinecone
resultados = index.query(
    vector=consulta_emb,
    top_k=2,
    include_metadata=True
)
print("Resultados de la consulta:")
for match in resultados.matches:
    print(f"ID: {match.id}, Score: {match.score:.4f}, Metadata: {match.metadata}")