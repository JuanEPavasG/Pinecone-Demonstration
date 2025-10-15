import requests

url = "http://localhost:11434/api/generate"
payload = {
    "model": "mistral:7b-instruct",
    "prompt": "Dame un resumen breve sobre qué es la inteligencia artificial"
}

response = requests.post(url, json=payload, stream=True)

# Ollama envía la respuesta en streaming (líneas separadas)
for line in response.iter_lines():
    if line:
        data = line.decode("utf-8")
        print(data)
