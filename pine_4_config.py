import pinecone
pc = pinecone.Pinecone(api_key="pcsk_7RAUfs_UWznnFZodpASxLvMgh7BxpoGHjh3a3P8eMx22b5mT4XzzR4h4eSiB21qeL2qQPt")

if "ejemplo1-rec-index" not in [i["name"] for i in pc.list_indexes()]:
    pc.create_index(
        name="ejemplo1-rec-index",
        dimension=384,
        metric="cosine",
        spec=pinecone.ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )
    print("Índice 1 creado")

if "ejemplo2-qa-index" not in [i["name"] for i in pc.list_indexes()]:
    pc.create_index(
        name="ejemplo2-qa-index",
        dimension=384,
        metric="cosine",
        spec=pinecone.ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )
    print("Índice 2 creado")