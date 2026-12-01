from langchain_ollama import ChatOllama

# Connect to the local Ollama model
llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)

# Send a test message
response = llm.invoke("Introduce yourself in one sentence.")

print(response.content)