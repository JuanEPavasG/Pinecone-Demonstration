import pinecone

# Inicializar conexión
pc = pinecone.Pinecone(api_key="pcsk_7RAUfs_UWznnFZodpASxLvMgh7BxpoGHjh3a3P8eMx22b5mT4XzzR4h4eSiB21qeL2qQPt")

# Nombre del índice creado previamente
index_name = "productos-demo"

# Conectarse al índice
#index = pc.Index(index_name, host="https://productos-demo-scli5c1.svc.aped-4627-b74a.pinecone.io")
index = pc.Index(index_name)

print(f"Conectado al índice: {index_name}")

# -------------------------------
# Numeral 3: Insertar y consultar

# 3.1 Insertar datos de ejemplo (upsert)
# Cada item debe tener un 'id' único y un vector del tamaño correcto (dimension=8)
items = [
    ("prod1", [0.1, 0.2, 0.3, 0.0, 0.5, 0.6, 0.7, 0.8], {"nombre": "Laptop", "precio": 3500}),
    ("prod2", [0.2, 0.1, 0.4, 0.9, 0.3, 0.7, 0.8, 0.1], {"nombre": "Mouse", "precio": 50}),
    ("prod3", [0.9, 0.8, 0.1, 0.4, 0.2, 0.3, 0.5, 0.6], {"nombre": "Monitor", "precio": 1200}),
]

index.upsert(vectors=items)
print("Datos insertados en el índice.")

# 3.2 Consulta por similitud
query_vector = [0.1, 0.2, 0.25, 0.05, 0.45, 0.55, 0.65, 0.75]

results = index.query(
    vector=query_vector,
    top_k=1,       # devolver los 3 más cercanos
    include_metadata=True
)

# print("Resultados de la consulta:")
# for match in results.matches:
#     print(f"ID: {match.id}, Score: {match.score}, Metadata: {match.metadata}")
    
# 3.3 Actualizar un vector existente (upsert con el mismo ID)
index.upsert(vectors=[
    ("prod2", [0.15, 0.25, 0.35, 0.05, 0.55, 0.65, 0.75, 0.85], {"nombre": "Mouse Gamer", "precio": 150})
])
print("Vector de 'prod2' actualizado.")

# 3.4 Borrar un vector por ID
index.delete(ids=["prod3"])
print("Vector con ID 'prod3' eliminado.")

# 3.5 Consulta con filtros usando metadatos
# Ejemplo: traer productos cuyo precio sea mayor o igual a 1000
results_with_filter = index.query(
    vector=query_vector,
    top_k=3,
    include_metadata=True,
    filter={"precio": {"$gte": 1000}}
)

print("Resultados de la consulta con filtro (precio >= 1000):")
for match in results_with_filter.matches:
    print(f"ID: {match.id}, Score: {match.score}, Metadata: {match.metadata}")