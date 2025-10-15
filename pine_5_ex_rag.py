import requests
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone
import json

# === 1. Obtener datos de la API ===
url = "https://api.quotable.io/quotes?limit=10"
response = requests.get(url, timeout=10, verify=False)

if response.status_code != 200:
    raise Exception(f"Error al consumir la API: {response.status_code}")

data = response.json().get("results", [])
if not data:
    raise Exception("No se recibieron quotes de la API.")

# === 2. Preparar embeddings ===
print("Cargando modelo de embeddings...")
model = SentenceTransformer("all-MiniLM-L6-v2")

pc = Pinecone(api_key="pcsk_7RAUfs_UWznnFZodpASxLvMgh7BxpoGHjh3a3P8eMx22b5mT4XzzR4h4eSiB21qeL2qQPt")
index = pc.Index("rag-index")

items = []
for quote in data:
    text = quote["content"]
    author = quote["author"]
    vector = model.encode(text).tolist()

    items.append((
        quote["_id"],
        vector,
        {"text": text, "author": author}
    ))

# === 3. Insertar en Pinecone ===
print(f"Insertando {len(items)} quotes en Pinecone...")
index.upsert(vectors=items)
print("✅ Quotes insertados correctamente en Pinecone.")

# === 4. Consulta de ejemplo ===
query = "¿Qué dice una frase sobre la imaginación o la creatividad?"
query_vector = model.encode(query).tolist()

results = index.query(
    vector=query_vector,
    top_k=3,
    include_metadata=True
)

print("\n=== Resultados de la consulta ===")
for match in results.matches:
    print(f"- {match['metadata']['text']} — {match['metadata']['author']} (score: {match['score']:.4f})")

# === 5. (Opcional) Enviar contexto a Ollama ===
context = "\n\n".join([m["metadata"]["text"] for m in results.matches])

prompt = (
    "Usa SOLO el contexto siguiente para responder la pregunta.\n\n"
    f"Pregunta: {query}\n\n"
    f"Contexto:\n{context}\n\n"
    "Respuesta breve y coherente:"
)

ollama_url = "http://localhost:11434/api/generate"
ollama_payload = {"model": "mistral:7b-instruct", "prompt": prompt}

try:
    print("\nEnviando contexto a Ollama...\n")
    r = requests.post(ollama_url, json=ollama_payload, stream=True, timeout=120)
    for line in r.iter_lines():
        if line:
            chunk = json.loads(line.decode("utf-8"))
            if "response" in chunk:
                print(chunk["response"], end="", flush=True)
    print("\n\n✅ Respuesta completada por Ollama.")
except Exception as e:
    print(f"\n⚠️ Error al conectar con Ollama: {e}")
