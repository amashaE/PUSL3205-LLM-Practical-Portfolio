
import ast
import operator
import re
import sqlite3
from datetime import datetime
from pathlib import Path

from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain_ollama import ChatOllama


# ============================================================
# 1. DATABASE CONFIGURATION
# ============================================================

# Keep the database in the same folder as this Python file.
BASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = BASE_DIR / "agent_memory.db"


def initialize_database():
    """Create the SQLite database and memories table if they do not exist."""

    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                information TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

    print("SQLite memory database initialized.")


# ============================================================
# 2. SAVE INFORMATION TO MEMORY
# ============================================================

def save_memory(information):
    """Save a user's statement in the SQLite database."""

    information = information.strip()

    # Do not save empty messages or questions.
    if not information or "?" in information:
        return

    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.execute(
            """
            INSERT INTO memories (information, created_at)
            VALUES (?, ?)
            """,
            (information, current_time)
        )

    print("Information saved to memory.")


# ============================================================
# 3. CALCULATOR TOOL
# ============================================================

# Supported mathematical operations.
OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos
}


def evaluate_expression(node):
    """Safely evaluate a mathematical expression using AST."""

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value

        raise ValueError("Only numbers are allowed.")

    elif isinstance(node, ast.BinOp):
        operation = OPERATORS.get(type(node.op))

        if operation is None:
            raise ValueError("Unsupported mathematical operation.")

        left = evaluate_expression(node.left)
        right = evaluate_expression(node.right)

        # Prevent excessively large exponent calculations.
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent is too large.")

        return operation(left, right)

    elif isinstance(node, ast.UnaryOp):
        operation = OPERATORS.get(type(node.op))

        if operation is None:
            raise ValueError("Unsupported operation.")

        return operation(evaluate_expression(node.operand))

    else:
        raise ValueError("Invalid mathematical expression.")


@tool
def calculator(expression: str) -> str:
    """
    Perform mathematical calculations.
    Examples: 25 * 4, 100 / 5, (20 + 10) * 2.
    """

    try:
        parsed_expression = ast.parse(expression, mode="eval")
        result = evaluate_expression(parsed_expression.body)

        return f"Calculation result: {result}"

    except Exception as error:
        return f"Calculator error: {error}"


# ============================================================
# 4. MEMORY SEARCH TOOL
# ============================================================

@tool
def memory_search(query: str) -> str:
    """
    Search the SQLite memory database for previously stored
    information about the user.
    Use this tool when answering questions about earlier
    conversations or information the user has shared.
    """

    stop_words = {
        "what", "is", "my", "the", "a", "an", "i",
        "am", "are", "was", "were", "do", "does",
        "did", "me", "tell", "about", "please",
        "who", "when", "where", "how", "can",
        "you", "remember", "know", "have", "has"
    }

    # Extract meaningful keywords from the search query.
    words = re.findall(r"[a-zA-Z0-9]+", query.lower())

    keywords = [
        word for word in words
        if word not in stop_words
    ]

    if not keywords:
        return "No useful search keywords were found."

    # Build a parameterized SQL search.
    conditions = " OR ".join(
        ["LOWER(information) LIKE ?" for _ in keywords]
    )

    parameters = [f"%{word}%" for word in keywords]

    try:
        with sqlite3.connect(DATABASE_PATH) as connection:

            cursor = connection.execute(
                f"""
                SELECT information, created_at
                FROM memories
                WHERE ({conditions})
                AND information NOT LIKE '%?%'
                ORDER BY id DESC
                LIMIT 10
                """,
                parameters
            )

            results = cursor.fetchall()

        if not results:
            return "No relevant information was found in memory."

        formatted_results = []

        for information, created_at in results:
            formatted_results.append(
                f"Stored information: {information} "
                f"(Date: {created_at})"
            )

        return "\n".join(formatted_results)

    except Exception as error:
        return f"Memory search error: {error}"


# ============================================================
# 5. INITIALIZE THE AI MODEL AND TOOLS
# ============================================================

llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)

tools = [
    calculator,
    memory_search
]

# Make the tools available to the language model.
llm_with_tools = llm.bind_tools(tools)

# Create a dictionary to identify tools by name.
tool_dictionary = {
    tool.name: tool
    for tool in tools
}


# ============================================================
# 6. SYSTEM INSTRUCTIONS
# ============================================================

SYSTEM_PROMPT = """
You are an AI assistant with persistent memory stored in SQLite.

You have access to two tools:

1. Calculator
   - Use this tool for mathematical calculations.

2. Memory Search
   - Use this tool to retrieve information previously shared by
     the user.

IMPORTANT MEMORY RULES:

1. When the user asks about previously shared personal information,
   ALWAYS use the memory_search tool first.

2. Carefully examine ALL information returned by memory_search.

3. Stored questions are not necessarily facts.
   Look for factual statements that answer the user's question.

4. If the retrieved information clearly contains the answer,
   use that information directly.

5. Never say that you do not know something when the answer is
   clearly available in the retrieved memories.

6. Never invent or guess personal information.

7. If no relevant information is found, politely ask the user
   to provide the information.

EXAMPLE:

User: My name is Ama.

Later:

User: What is my name?

Memory Search returns:
Stored information: My name is Ama.

Correct response:
Your name is Ama.

Do not ignore information returned by the memory_search tool.
"""


# ============================================================
# 7. RUN THE AI AGENT
# ============================================================

def run_agent(question):
    """Process a user question and execute the required tools."""

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=question)
    ]

    max_iterations = 5

    for _ in range(max_iterations):

        response = llm_with_tools.invoke(messages)

        # Add the model response to the conversation.
        messages.append(response)

        # Check whether the model requested any tools.
        if not response.tool_calls:
            answer = response.content

            # Save the user's statement after processing the request.
            save_memory(question)

            return answer

        # Execute each requested tool.
        for tool_call in response.tool_calls:

            tool_name = tool_call["name"]
            tool_arguments = tool_call["args"]
            tool_call_id = tool_call["id"]

            if tool_name not in tool_dictionary:
                tool_result = f"Unknown tool: {tool_name}"

            else:
                selected_tool = tool_dictionary[tool_name]

                try:
                    tool_result = selected_tool.invoke(tool_arguments)

                except Exception as error:
                    tool_result = f"Tool execution error: {error}"

            print(f"\nTool used: {tool_name}")
            print(f"Tool result: {tool_result}")

            # Send the tool result back to the language model.
            messages.append(
                ToolMessage(
                    content=str(tool_result),
                    tool_call_id=tool_call_id
                )
            )

    return "The agent reached its maximum number of tool calls."


# ============================================================
# 8. MAIN PROGRAM
# ============================================================

def main():

    initialize_database()

    print("\n=============================================")
    print("       AI AGENT WITH SQLITE MEMORY")
    print("=============================================")

    print("\nAvailable tools:")
    print("1. Calculator")
    print("2. Memory Search")

    print("\nMemory is stored in agent_memory.db")
    print("Type 'exit' to stop the agent.\n")

    while True:

        question = input("You: ").strip()

        if question.lower() == "exit":
            print("\nAgent stopped. Your memories are saved.")
            break

        if not question:
            continue

        try:
            answer = run_agent(question)
            print(f"\nAgent: {answer}\n")

        except Exception as error:
            print(f"\nAgent error: {error}\n")


if __name__ == "__main__":
    main()
