
import ast
import operator
import time
import subprocess
import platform
import psutil

from datetime import datetime
from pathlib import Path

import pyautogui
import pygetwindow as gw
import pyperclip

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage


# ============================================================
# TOOL 1: CALCULATOR
# ============================================================

@tool
def calculator(expression: str) -> str:
    """Safely calculate a mathematical expression."""

    allowed_operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.Mod: operator.mod,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos
    }

    try:
        def calculate(node):
            if isinstance(node, ast.Constant):
                if isinstance(node.value, (int, float)):
                    return node.value

            elif isinstance(node, ast.BinOp):
                op_type = type(node.op)

                if op_type in allowed_operators:
                    return allowed_operators[op_type](
                        calculate(node.left),
                        calculate(node.right)
                    )

            elif isinstance(node, ast.UnaryOp):
                op_type = type(node.op)

                if op_type in allowed_operators:
                    return allowed_operators[op_type](
                        calculate(node.operand)
                    )

            raise ValueError("Unsupported mathematical expression.")

        tree = ast.parse(expression, mode="eval")
        result = calculate(tree.body)

        return f"Calculation result: {result}"

    except Exception as error:
        return f"Calculator error: {error}"


# ============================================================
# TOOL 2: DATE AND TIME
# ============================================================

@tool
def get_date_time() -> str:
    """Retrieve the current date and time."""

    current_time = datetime.now()

    return current_time.strftime(
        "Current date: %Y-%m-%d\nCurrent time: %I:%M:%S %p"
    )


# ============================================================
# TOOL 3: OPEN NOTEPAD
# ============================================================

@tool
def open_notepad(text: str) -> str:
    """Open Windows Notepad and write the provided text."""

    try:
        subprocess.Popen(["notepad.exe"])
        time.sleep(2)

        notepad_windows = gw.getWindowsWithTitle("Notepad")

        if notepad_windows:
            notepad_windows[0].activate()

        pyperclip.copy(text)
        pyautogui.hotkey("ctrl", "v")

        return "Notepad opened and text written successfully."

    except Exception as error:
        return f"Notepad error: {error}"


# ============================================================
# TOOL 4: FILE SEARCH
# ============================================================

@tool
def search_files(directory: str, pattern: str = "*") -> str:
    """
    Search for files by name or extension in a specified directory.
    Example pattern: *.pdf
    """

    try:
        folder = Path(directory)

        if not folder.exists():
            return f"Directory does not exist: {directory}"

        if not folder.is_dir():
            return f"Invalid directory: {directory}"

        matching_files = [
            str(file)
            for file in folder.rglob(pattern)
            if file.is_file()
        ]

        if not matching_files:
            return "No matching files found."

        output = "\n".join(matching_files)

        return (
            f"Found {len(matching_files)} matching file(s):\n"
            + output
        )

    except Exception as error:
        return f"File search error: {error}"


# ============================================================
# TOOL 5: FILE CREATION
# ============================================================

@tool
def create_file(directory: str, filename: str, content: str) -> str:
    """Create a text file with user-provided content."""

    try:
        folder = Path(directory)

        if not folder.exists():
            return f"Directory does not exist: {directory}"

        if not folder.is_dir():
            return f"Invalid directory: {directory}"

        if (
            not filename
            or filename in (".", "..")
            or Path(filename).name != filename
            or any(char in filename for char in ('/', '\\', ':'))
        ):
            return "Please provide a valid filename."

        if Path(filename).suffix.lower() != ".txt":
            return "Only .txt files are allowed."

        file_path = folder / filename

        if file_path.exists():
            return (
                f"File already exists. Nothing was overwritten: "
                f"{file_path}"
            )

        file_path.write_text(content, encoding="utf-8")

        return f"Successfully created file: {file_path}"

    except Exception as error:
        return f"File creation error: {error}"


# ============================================================
# TOOL 6: SYSTEM INFORMATION
# ============================================================

@tool
def get_system_information() -> str:
    """Retrieve operating system, processor and memory information."""

    try:
        system = platform.system()
        release = platform.release()
        version = platform.version()
        processor = platform.processor()

        physical_cores = psutil.cpu_count(logical=False)
        logical_cores = psutil.cpu_count(logical=True)

        memory = psutil.virtual_memory()

        total_memory = memory.total / (1024 ** 3)
        available_memory = memory.available / (1024 ** 3)

        return (
            "COMPUTER SYSTEM INFORMATION\n"
            "---------------------------\n"
            f"Operating System: {system}\n"
            f"OS Release: {release}\n"
            f"OS Version: {version}\n"
            f"Processor: {processor}\n"
            f"Physical CPU Cores: {physical_cores}\n"
            f"Logical CPU Cores: {logical_cores}\n"
            f"Total RAM: {total_memory:.2f} GB\n"
            f"Available RAM: {available_memory:.2f} GB"
        )

    except Exception as error:
        return f"System information error: {error}"


# ============================================================
# INITIALIZE THE LANGUAGE MODEL
# ============================================================

llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)


# ============================================================
# REGISTER ALL TOOLS
# ============================================================

tools = [
    calculator,
    get_date_time,
    open_notepad,
    search_files,
    create_file,
    get_system_information
]

llm_with_tools = llm.bind_tools(tools)

tool_map = {
    selected_tool.name: selected_tool
    for selected_tool in tools
}


# ============================================================
# AI AGENT EXECUTION FUNCTION
# ============================================================

def run_agent(question):

    messages = [
        HumanMessage(content=question)
    ]

    while True:

        response = llm_with_tools.invoke(messages)

        messages.append(response)

        if not response.tool_calls:
            return response.content

        for tool_call in response.tool_calls:

            tool_name = tool_call["name"]
            tool_args = tool_call["args"]

            print(f"\n[Using tool: {tool_name}]")

            selected_tool = tool_map.get(tool_name)

            if selected_tool is None:
                result = f"Unknown tool: {tool_name}"

            else:
                try:
                    result = selected_tool.invoke(tool_args)

                except Exception as error:
                    result = f"Tool execution error: {error}"

            print(result)

            messages.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=tool_call["id"]
                )
            )


# ============================================================
# MAIN PROGRAM
# ============================================================

if __name__ == "__main__":

    print("=" * 55)
    print("         MULTI-TOOL CALCULATOR AI AGENT")
    print("=" * 55)
    print("Model: llama3.2:3b")
    print("Available tools: 6")
    print("1. Calculator")
    print("2. Date and Time")
    print("3. Notepad")
    print("4. File Search")
    print("5. File Creation")
    print("6. System Information")
    print("\nType 'exit' to stop the agent.")
    print("=" * 55)

    while True:

        question = input("\nYou: ").strip()

        if question.lower() in ["exit", "quit", "bye"]:
            print("Agent: Goodbye!")
            break

        if not question:
            continue

        try:
            answer = run_agent(question)

            print("\nAgent:", answer)

        except Exception as error:
            print(f"\nAgent error: {error}")
