# PUSL 3205 – Lab Sheet 6: Building AI Agents with Multiple Tools

## Project Overview

This project demonstrates the development of AI agents using Large Language Models (LLMs), LangChain, and Ollama. It explores how an AI agent can interact with external tools, maintain persistent memory, retrieve information from a knowledge base, and perform real-world tasks through Google Calendar.

The project consists of four main parts:

- **Part A:** Calculator Agent with Multiple Tools
- **Part B:** AI Agent with Persistent Memory
- **Part C:** Retrieval-Augmented Generation (RAG) Agent
- **Part D:** Google Calendar AI Agent

The agents use the locally hosted `llama3.2:3b` model through Ollama. The RAG agent also uses `qwen3-embedding:0.6b` for generating embeddings.

## Technologies and Libraries

- Python 3.12
- Ollama
- Llama 3.2 (3B)
- Qwen3 Embedding (0.6B)
- LangChain
- LangChain Ollama
- LangChain Chroma
- ChromaDB
- SQLite
- Google Calendar API
- Google OAuth 2.0

## Project Structure

```text
PUSL3205-Lab06-AI-Agent/
│
├── calculator_agent.py
├── memory_agent.py
├── rag_agent.py
├── calendar_agent.py
├── calendar_ai_agent.py
│
├── test_ollama.py
├── test_rag_connection.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

Local files such as virtual environments, authentication credentials, tokens, and SQLite databases are not included in the GitHub repository.

---

# Part A – Building a Calculator Agent with Multiple Tools

## Objective

To develop an AI-powered calculator agent using an LLM and LangChain tools. The agent receives natural-language queries, identifies the appropriate tool, executes it, and returns the result.

## Implementation

The agent uses the locally running `llama3.2:3b` model through Ollama and registers six tools.

### Implemented Tools

| Tool | Functionality |
|---|---|
| Calculator | Evaluates mathematical expressions. |
| Date and Time | Retrieves the current date and time. |
| Notepad | Opens Windows Notepad and writes user-provided text. |
| File Search | Searches for files by name or extension in a specified directory. |
| File Creation | Creates text files with user-provided content. |
| System Information | Retrieves operating system, processor, CPU core, and memory information. |

The tools are registered with the language model using LangChain's `bind_tools()` functionality.

An agent execution loop handles tool calls, executes the selected functions, and returns the results to the user.

## Testing

The following queries were used to test the agent:

1. Calculate 25 × 4.
2. What is the date today?
3. Open Notepad and write Hello Students.
4. Find all PDF files in D:\MSC AI.
5. Create a file called test.txt in D:\MSC AI with Hello World.
6. Show my computer specifications.

All six tools were implemented and tested successfully.

---

# Part B – Building an AI Agent with Persistent Memory

## Objective

To develop an AI agent that can store information and retrieve previously stored information across different interactions, including after the application is restarted.

## Implementation

The memory agent uses:

- Ollama with the `llama3.2:3b` model.
- LangChain tools for agent functionality.
- SQLite for persistent storage.

The agent uses a local SQLite database (`agent_memory.db`) to store information.

### Main Functionalities

- Store information in persistent memory.
- Search for previously stored information.
- Retrieve stored information during later interactions.
- Perform calculations using the calculator tool.

Unlike temporary conversation context, the SQLite database allows stored information to remain available after the agent is closed and restarted.

## Testing

The memory agent was tested by storing information, retrieving it, restarting the application, and checking whether the previously stored information remained accessible.

The persistence test was successful.

---

# Part C – Building a Retrieval-Augmented Generation (RAG) Agent

## Objective

To integrate a Retrieval-Augmented Generation system with an AI agent so that it can answer questions using information retrieved from a university knowledge base.

## Implementation

This part extends the previous RAG project developed during Lab Sheet 5.

The agent connects to the existing ChromaDB collection named `university_documents` instead of creating a separate university knowledge base.

### Technologies

- Ollama
- `llama3.2:3b` for generating responses.
- `qwen3-embedding:0.6b` for generating embeddings.
- LangChain.
- ChromaDB for vector storage.
- SQLite for agent memory.

### Implemented Tools

| Tool | Functionality |
|---|---|
| RAG Search | Retrieves relevant information from the university knowledge base. |
| Memory Search | Retrieves previously stored information. |
| Calculator | Performs mathematical calculations. |

The agent uses retrieved document information as context when generating answers to university-related questions.

A separate SQLite database (`agent_memory_part_c.db`) is used for the Part C agent's memory.

## Testing

The RAG connection was tested using the existing Lab Sheet 5 ChromaDB collection.

The agent was tested to verify that it could:

- Connect to the existing vector database.
- Generate embeddings using Ollama.
- Retrieve relevant university information.
- Use retrieved information to generate answers.
- Access its memory and calculator tools.

The RAG connection and agent functionality were tested successfully.

---

# Part D – Building a Google Calendar AI Agent

## Objective

To extend the AI agent with tools that interact with Google Calendar, allowing users to check their daily schedule and create calendar events through natural-language instructions.

## Implementation

This part consists of two Python files:

- `calendar_agent.py` – Implements the Google Calendar tools and authentication.
- `calendar_ai_agent.py` – Integrates the Calendar tools with the Ollama language model.

The agent uses the `llama3.2:3b` model and LangChain tool-calling functionality.

### Google Calendar Authentication

Google Calendar API access was configured through Google Cloud Console.

The authentication process uses OAuth 2.0 Desktop Application credentials.

Configuration steps:

1. Create a Google Cloud project.
2. Enable the Google Calendar API.
3. Configure the OAuth consent screen.
4. Add the Google account as a test user.
5. Create OAuth 2.0 Desktop Application credentials.
6. Download the credentials JSON file.
7. Run the application and authorize access through the browser.

The authentication token is saved locally so that subsequent runs can reuse the authorization.

### Implemented Tools

| Tool | Functionality |
|---|---|
| Check Today's Schedule | Retrieves the user's calendar events scheduled for the current day. |
| Create Calendar Event | Creates a new Google Calendar event using the provided title, date, start time, end time, and optional description. |

Calendar operations use the Asia/Colombo time zone.

### Testing

The following tests were performed:

**Test 1 – Create an Event**

User query:

"Create an event called Data Science Study Session on 3 December 2026 from 10:00 AM to 11:00 AM."

The agent selected the `create_calendar_event` tool and successfully created the event.

**Test 2 – Check Today's Schedule**

User query:

"What is on my schedule today?"

The agent selected the `check_todays_schedule` tool and retrieved the current day's schedule.

Both Calendar tools were tested successfully.

---

# Installation and Setup

## 1. Install Python

Install Python 3.12 and ensure Python is available from PowerShell.

## 2. Install Ollama

Download and install Ollama from:

https://ollama.com/

## 3. Download the Required Models

Open PowerShell and run:

```powershell
ollama pull llama3.2:3b
ollama pull qwen3-embedding:0.6b
```

Check the installed models:

```powershell
ollama list
```

Make sure Ollama is running before starting the agents.

## 4. Clone or Download the Project

Download the repository from GitHub or clone it:

```powershell
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate into the project folder:

```powershell
cd PUSL3205-Lab06-AI-Agent
```

## 5. Create a Virtual Environment

```powershell
python -m venv lab6_env
```

Activate it:

```powershell
.\lab6_env\Scripts\Activate.ps1
```

## 6. Install Python Dependencies

```powershell
python -m pip install -r requirements.txt
```

## 7. Configure the RAG Database

The Part C agent requires access to the ChromaDB database created during Lab Sheet 5.

Ensure the existing `university_documents` collection is available and that the persistent database path configured in `rag_agent.py` points to the correct Lab Sheet 5 database location.

## 8. Configure Google Calendar

To use Part D, configure Google Calendar API and OAuth 2.0 Desktop credentials as described in the Part D section.

Place your downloaded OAuth credentials file in the project directory using the filename expected by `calendar_agent.py`:

`credentials.json`

The application creates `token.json` locally after successful authorization.

**Never upload either file to GitHub.**

---

# Running the Agents

Run each agent separately from the project directory.

### Part A – Calculator Agent

```powershell
python calculator_agent.py
```

### Part B – Memory Agent

```powershell
python memory_agent.py
```

### Part C – RAG Agent

```powershell
python rag_agent.py
```

### Part D – Google Calendar Agent

```powershell
python calendar_ai_agent.py
```

Use natural-language questions to interact with the agents. Type `exit` to close an agent where supported.

---

# Security and Important Notes

- Google OAuth credentials and authentication tokens must remain private.
- The `.gitignore` file excludes credential files, the virtual environment, Python cache files, and local SQLite databases.
- SQLite databases are created and maintained locally.
- The RAG agent requires the existing Lab Sheet 5 ChromaDB database.
- Ollama models must be downloaded separately; they are not included in the GitHub repository.
- Google Calendar functionality requires an authorized Google account and internet access.

# Conclusion

This project demonstrates how Large Language Models can be extended beyond text generation through tool integration, persistent memory, retrieval-augmented generation, and external API access.

Across Parts A–D, the project progresses from a basic calculator agent to more capable AI agents that can interact with local applications, store and retrieve information, access a university knowledge base, and manage Google Calendar events.

The implementation provides practical experience with LangChain, Ollama, Python, SQLite, ChromaDB, and Google APIs.
