
import ast
import operator
import sqlite3
from pathlib import Path
from datetime import datetime

from langchain_core.tools import tool
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    ToolMessage
)
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma


# --------------------------------------------------
# 1. PROJECT PATHS AND DATABASE CONNECTION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

LAB5_DIR = Path(
    r"E:\University Ai Assistant\university-ai-assistant"
)

CHROMA_PATH = LAB5_DIR / "chroma_db"

MEMORY_DB = BASE_DIR / "agent_memory_part_c.db"


# --------------------------------------------------
# 2. MEMORY DATABASE
# --------------------------------------------------

def initialise_memory():

    with sqlite3.connect(MEMORY_DB) as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)


def save_memory(message):

    # Avoid storing questions as personal facts
    if "?" in message:
        return

    with sqlite3.connect(MEMORY_DB) as connection:

        connection.execute(
            """
            INSERT INTO memories (content, created_at)
            VALUES (?, ?)
            """,
            (
                message,
                datetime.now().isoformat(timespec="seconds")
            )
        )


# --------------------------------------------------
# 3. CALCULATOR TOOL
# --------------------------------------------------

OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv
}

UNARY_OPERATORS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg
}


def safe_calculate(node):

    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value

    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:

        left = safe_calculate(node.left)
        right = safe_calculate(node.right)

        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent is too large.")

        result = OPERATORS[type(node.op)](left, right)

        if isinstance(result, complex):
            raise ValueError("Complex results are not supported.")

        if isinstance(result, (int, float)) and abs(result) > 1e100:
            raise ValueError("Result is too large.")

        return result

    if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY_OPERATORS:

        return UNARY_OPERATORS[type(node.op)](
            safe_calculate(node.operand)
        )

    raise ValueError("Unsupported mathematical expression.")


@tool
def calculator(expression: str) -> str:
    """Calculate a mathematical expression using numbers and basic operators."""

    try:

        tree = ast.parse(expression, mode="eval")
        result = safe_calculate(tree.body)

        return f"Calculation result: {result}"

    except Exception as error:

        return f"Calculation error: {error}"


# --------------------------------------------------
# 4. MEMORY SEARCH TOOL
# --------------------------------------------------

@tool
def memory_search(query: str) -> str:
    """Search previously stored conversation memories for relevant information."""

    stop_words = {
        "what", "who", "when", "where", "why", "how",
        "is", "are", "was", "were", "the", "a", "an",
        "my", "me", "i", "you", "your", "do", "does",
        "did", "can", "could", "tell", "about"
    }

    keywords = {
        word.lower().strip(".,!?")
        for word in query.split()
        if word.lower().strip(".,!?") not in stop_words
    }

    if not keywords:
        return "No useful search keywords were provided."

    with sqlite3.connect(MEMORY_DB) as connection:

        rows = connection.execute(
            """
            SELECT content, created_at
            FROM memories
            ORDER BY id DESC
            LIMIT 100
            """
        ).fetchall()

    matches = []

    for content, created_at in rows:

        content_words = set(
            word.lower().strip(".,!?")
            for word in content.split()
        )

        if keywords.intersection(content_words):
            matches.append(content)

    if not matches:
        return "No relevant memories were found."

    return "Relevant memories:\n" + "\n".join(matches[:5])


# --------------------------------------------------
# 5. RAG SEARCH TOOL
# --------------------------------------------------

embeddings = OllamaEmbeddings(
    model="qwen3-embedding:0.6b"
)

vectorstore = Chroma(
    collection_name="university_documents",
    embedding_function=embeddings,
    persist_directory=str(CHROMA_PATH)
)


@tool
def rag_search(question: str) -> str:
    """Search NSBM university documents for information relevant to a question."""

    try:

        results = vectorstore.similarity_search(
            question,
            k=5
        )

        if not results:
            return "No relevant information was found in the university documents."

        retrieved_information = []

        for index, document in enumerate(results, start=1):

            filename = document.metadata.get(
                "filename", "Unknown document"
            )

            page = document.metadata.get(
                "page", "Unknown page"
            )

            content = document.page_content.strip()

            if len(content) < 50:
                continue

            retrieved_information.append(
                f"Source {index}:\n"
                f"Document: {filename}\n"
                f"Page: {page}\n"
                f"Content:\n{content}"
            )

        if not retrieved_information:
            return "No sufficiently detailed document content was retrieved."

        return "\n\n".join(retrieved_information)

    except Exception as error:

        return f"RAG search error: {error}"


# --------------------------------------------------
# 6. INITIALISE THE AI MODEL AND TOOLS
# --------------------------------------------------

model = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)

tools = [
    calculator,
    memory_search,
    rag_search
]

tools_by_name = {
    tool.name: tool
    for tool in tools
}

model_with_tools = model.bind_tools(tools)


# --------------------------------------------------
# 7. AGENT INSTRUCTIONS
# --------------------------------------------------

SYSTEM_PROMPT = """
You are an AI assistant with three tools:

1. Calculator:
   Use this tool for mathematical calculations.

2. Memory Search:
   Use this tool when the user asks about information
   from previous conversations or remembered facts.

3. RAG Search:
   Use this tool for questions about NSBM, university
   programmes, assessment briefs, academic regulations,
   and information contained in university documents.

IMPORTANT RULES:

- Use the appropriate tool when necessary.
- For university-specific questions, use RAG Search.
- Base university-document answers on retrieved content.
- Do not invent university policies or requirements.
- Mention the document name and page when available.
- If the documents do not contain the answer, say so.
- Use retrieved memory when answering questions about
  previously shared personal information.
- Use the Calculator tool instead of guessing calculations.
- Give clear and helpful answers.
"""


# --------------------------------------------------
# 8. AGENT CONVERSATION LOOP
# --------------------------------------------------

def run_agent():

    initialise_memory()

    messages = [
        SystemMessage(content=SYSTEM_PROMPT)
    ]

    print("\nRAG-Powered AI Agent")
    print("Tools: Calculator | Memory Search | RAG Search")
    print("Type 'exit' to stop.\n")

    while True:

        user_input = input("You: ").strip()

        if user_input.lower() == "exit":
            print("Agent: Goodbye!")
            break

        if not user_input:
            continue

        messages.append(
            HumanMessage(content=user_input)
        )

        try:

            for _ in range(6):

                response = model_with_tools.invoke(messages)

                messages.append(response)

                if not response.tool_calls:
                    break

                for tool_call in response.tool_calls:

                    tool_name = tool_call["name"]
                    tool_args = tool_call["args"]
                    tool_id = tool_call["id"]

                    print(f"\n[Using tool: {tool_name}]")

                    selected_tool = tools_by_name[tool_name]

                    tool_result = selected_tool.invoke(tool_args)

                    messages.append(
                        ToolMessage(
                            content=str(tool_result),
                            tool_call_id=tool_id
                        )
                    )

            else:
                raise RuntimeError("Maximum tool-call limit reached.")

            answer = response.content

            print(f"\nAgent: {answer}\n")

            save_memory(user_input)
            save_memory(answer)

        except Exception as error:

            print(f"\nAgent error: {error}\n")


# --------------------------------------------------
# 9. RUN THE AGENT
# --------------------------------------------------

if __name__ == "__main__":
    run_agent()
