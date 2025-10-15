import pinecone

# Inicializar Pinecone
pc = pinecone.Pinecone(api_key="pcsk_7RAUfs_UWznnFZodpASxLvMgh7BxpoGHjh3a3P8eMx22b5mT4XzzR4h4eSiB21qeL2qQPt")


index_name = "productos-demo"

if index_name not in pc.list_indexes().names():
    pc.create_index(
        name=index_name,
        dimension=8,          # num de dimensiones de  embeddings
        metric="cosine",      # métrica de similitud: cosine, dotproduct, euclidean
        spec=pinecone.ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        ),
        #model="text-embedding-3-small" # modelo de embeddings
    )
    print("Índice creado:", index_name)
else:
    print("El índice ya existe:", index_name)

# Conectarse al índice
index = pc.Index(index_name)
print("Conectado al índice:", index_name)