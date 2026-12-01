# PUSL 3205 – Large Language Models and Generative AI
## Practical Assessment Portfolio

This repository contains the practical work completed for the **PUSL 3205 – Large Language Models and Generative AI** module.

The portfolio demonstrates practical experience with traditional machine learning, transformer architectures, LLM fine-tuning, Retrieval-Augmented Generation (RAG), hybrid information retrieval, and AI agents capable of using external tools.

The practicals were completed using Python, Google Colab, local LLM environments, and relevant machine learning and generative AI frameworks.

---

## Practical Labs

### Lab Sheet 01 – Sentiment Analysis Using Traditional Machine Learning

**Objective:** Explore traditional machine learning approaches for classifying text sentiment.

**Implementation:**
- Used the UCI Sentiment Labelled Sentences dataset containing Amazon, IMDb, and Yelp reviews.
- Combined 2,748 labelled reviews for analysis.
- Performed text preprocessing, including lowercasing, punctuation removal, and whitespace cleaning.
- Explored frequent positive and negative words.
- Applied Bag-of-Words feature extraction using `CountVectorizer`.
- Trained and evaluated Logistic Regression and Linear Support Vector Machine (SVM) classifiers.

**Results:**

| Metric | Logistic Regression | Linear SVM |
|---|---:|---:|
| Accuracy | 82.18% | 81.82% |
| Precision | 82.27% | 81.84% |
| Recall | 82.18% | 81.82% |
| F1-score | 82.17% | 81.82% |

**Key learning:** Understood the traditional text classification pipeline, including preprocessing, feature extraction, model training, and evaluation.

[View Lab Sheet 01](./Lab-01-Sentiment-Analysis/)

---

### Lab Sheet 02 – AI in Everyday Challenges

**Group Project:** Group 5 – The Busy Student

**Project:** NextUp AI – An AI-Powered Student Planner

**Objective:** Identify an everyday challenge and propose a practical solution using Large Language Models.

**Proposed solution:**

NextUp AI is a proposed intelligent student-planning assistant designed to help university students manage academic responsibilities and personal activities.

**Key features:**
- Organising academic tasks and deadlines.
- Generating structured weekly study schedules.
- Managing assignments and group-project responsibilities.
- Supporting balanced time management.
- Using LLM capabilities to convert academic information into actionable tasks.

**Project deliverables:**
- Activity outcomes document.
- Resource-efficient AI document.
- Discussion summary.
- Four application mockups.
- System workflow diagram.

**Key learning:** Explored how LLMs can support everyday problem-solving, product design, user requirements, and responsible AI development.

*Note: This practical presents a proposed product concept and design rather than a fully implemented application.*

[View Lab Sheet 02](./Lab-02-AI%20in%20everyday%20challenges/)

---

### Lab Sheet 03 – Developing a Tiny Transformer Language Model

**Objective:** Understand transformer architecture and implement a small language model for text generation.

**Implementation:**
- Used the TinyStories dataset, selecting 5,000 training stories.
- Implemented character-level tokenisation.
- Developed a decoder-only transformer architecture using PyTorch.
- Implemented token and positional embeddings, masked multi-head self-attention, feed-forward networks, residual connections, and layer normalisation.
- Trained the model for next-character prediction.
- Generated short stories using different text prompts.
- Compared the baseline model with a smaller architecture.

**Model comparison:**

| Configuration | Parameters | Validation Loss | Perplexity |
|---|---:|---:|---:|
| Baseline (4 layers, 4 heads) | 821,248 | 1.1284 | 3.09 |
| Smaller (2 layers, 2 heads) | 424,704 | 1.1994 | 3.32 |

**Key learning:** Gained practical understanding of transformer components, autoregressive language modelling, model training, perplexity, and text generation.

The generated stories demonstrated basic language patterns but also contained repetition and coherence limitations due to the model's small size and limited training.

[View Lab Sheet 03](./Lab-03-Developing%20a%20Tiny%20Transformer%20Language%20Model/)

---

### Lab Sheet 04 – Fine-Tuning an LLM Using LoRA/QLoRA

**Objective:** Adapt a pre-trained language model to a specific domain using parameter-efficient fine-tuning.

**Implementation:**
- Selected Qwen2.5-0.5B-Instruct as the base model.
- Developed a fictional TechNova Computers customer-support dataset containing 32 question-and-answer pairs.
- Used 4-bit NF4 quantisation with QLoRA.
- Applied LoRA adapters to fine-tune the model.
- Used Hugging Face Transformers, PEFT, TRL, and BitsAndBytes.
- Trained the model for six epochs using a Google Colab NVIDIA Tesla T4 GPU.

**Training details:**
- Total model parameters: 323,917,696.
- Trainable parameters: 8,798,208.
- Trainable parameter percentage: approximately 2.72%.
- Training samples: 25.
- Evaluation samples: 7.

**Evaluation observations:**

The lowest evaluation loss was achieved at epoch 2 (0.5336). Evaluation loss increased in subsequent epochs, suggesting possible overfitting.

The fine-tuned model produced relevant customer-support responses in some cases but also demonstrated factual inconsistencies. The small, fictional dataset limited its ability to generalise.

**Key learning:** Understood parameter-efficient fine-tuning, quantisation, LoRA adapters, training evaluation, and the limitations of fine-tuning with small datasets.

[View Lab Sheet 04](./Lab-04-Fine-Tuning%20an%20LLM%20using%20LoRA/)

---

### Lab Sheet 05 – Hybrid Retrieval and Reranking for a University RAG Assistant

**Objective:** Develop and evaluate a Retrieval-Augmented Generation system using hybrid information retrieval and reranking.

**Implementation:**
- Developed a university-document RAG assistant using PDF documents.
- Implemented dense vector retrieval using ChromaDB and Qwen3 Embedding 0.6B.
- Implemented keyword-based retrieval using BM25.
- Combined retrieval rankings using Reciprocal Rank Fusion (RRF).
- Applied a Cross-Encoder for reranking retrieved documents.
- Used Llama 3.2 3B through Ollama for answer generation.
- Compared baseline retrieval with hybrid retrieval.
- Evaluated retrieval performance and answer correctness using 12 questions.

**Evaluation results:**

| Metric | Baseline | Hybrid |
|---|---:|---:|
| Recall@5 before reranking | 1.000 | 1.000 |
| MRR before reranking | 0.667 | 0.715 |
| Recall@5 after reranking | 1.000 | 0.917 |
| MRR after reranking | 0.750 | 0.725 |
| Average retrieval latency | 0.347 s | 0.464 s |
| Average reranking latency | 0.780 s | 0.635 s |
| Average total latency | 1.126 s | 1.099 s |
| Answer correctness | 7/12 (58.3%) | 7/12 (58.3%) |

**Key findings:**

Hybrid retrieval improved MRR before reranking and reduced average reranking latency. However, the baseline achieved better Recall@5 and MRR after reranking. Both approaches achieved the same answer correctness.

Therefore, the evaluation did not demonstrate an overall improvement in answer correctness from hybrid retrieval.

**Key learning:** Developed an understanding of RAG pipelines, dense and sparse retrieval, ranking fusion, Cross-Encoder reranking, and retrieval evaluation.

[View Lab Sheet 05](./Lab-05-RAG%20architecture/)

---

### Lab Sheet 06 – Building a Tool-Using AI Agent with Ollama

**Objective:** Develop AI agents capable of interacting with tools, retaining information, retrieving knowledge, and performing external actions.

This practical consisted of four components.

**Part A – Calculator Agent with Multiple Tools**
- Developed a calculator agent using a local LLM.
- Integrated six tools, including calculator, date and time, notepad, file search, file creation, and system information.
- Implemented tool calling using LangChain's `bind_tools()` and an agent execution loop.
- Tested tool selection and execution.

**Part B – AI Agent with Persistent Memory**
- Implemented persistent memory using SQLite.
- Developed functionality to store and retrieve information across sessions.
- Verified that stored information remained available after restarting the application.

**Part C – RAG Agent**
- Integrated the existing university-document ChromaDB collection from Lab Sheet 05.
- Implemented RAG Search, Memory Search, and Calculator tools.
- Used a local LLM to generate responses based on retrieved university information.
- Tested the connection and retrieval functionality.

**Part D – Google Calendar AI Agent**
- Integrated the Google Calendar API using OAuth 2.0.
- Implemented tools to check the day's schedule and create calendar events.
- Configured the Asia/Colombo timezone.
- Successfully tested calendar event creation and schedule retrieval.

**Technologies:** Python, Ollama, Llama 3.2 3B, Qwen3 Embedding 0.6B, LangChain, ChromaDB, SQLite, and Google Calendar API.

**Key learning:** Explored AI agent architecture, tool calling, persistent memory, RAG integration, API integration, and practical automation.

[View Lab Sheet 06](./Lab-06-Building%20a%20Tool-Using%20AI%20Agent%20with%20Ollama/)

---

## Technologies and Tools

| Category | Technologies |
|---|---|
| Programming language | Python |
| Development environments | Google Colab, local development environment |
| Machine learning | Scikit-learn, PyTorch |
| NLP and LLMs | Hugging Face Transformers, Datasets |
| Fine-tuning | PEFT, LoRA, QLoRA, TRL, BitsAndBytes |
| Retrieval and RAG | LangChain, ChromaDB, BM25, Cross-Encoder, RRF |
| Local LLM execution | Ollama |
| AI agents | LangChain tool calling |
| Persistent storage | SQLite |
| Application development | Streamlit |
| External integrations | Google Calendar API, OAuth 2.0 |
| Visualisation | Matplotlib |
| Version control | Git and GitHub |

---

## Repository Structure

```text
PUSL3205-LLM-Practical-Portfolio/
│
├── README.md
│
├── Lab-01-Sentiment-Analysis/
│
├── Lab-02-AI in everyday challenges/
│
├── Lab-03-Developing a Tiny Transformer Language Model/
│
├── Lab-04-Fine-Tuning an LLM using LoRA/
│
├── Lab-05-RAG architecture/
│
└── Lab-06-Building a Tool-Using AI Agent with Ollama/
```

Each lab folder contains its corresponding practical work, implementation files, notebooks, documentation, and supporting resources where applicable.

---

## Learning Outcomes

Through these practical exercises, I gained experience in:

1. Applying traditional machine learning techniques to natural language processing tasks.
2. Identifying real-world challenges and designing LLM-based solutions.
3. Understanding and implementing transformer-based language models.
4. Fine-tuning pre-trained LLMs using parameter-efficient techniques.
5. Building RAG systems using dense retrieval, BM25, ranking fusion, and reranking.
6. Evaluating retrieval systems using metrics such as Recall@K and Mean Reciprocal Rank.
7. Developing AI agents with tool-calling capabilities and persistent memory.
8. Integrating external APIs to support real-world automation.
9. Analysing model performance, limitations, and trade-offs.
10. Using Git and GitHub to organise and document practical projects.

---

## Notes

- Practical implementations and evaluations are documented within their respective lab folders.
- Reported results reflect the experiments conducted for each practical.
- Some practicals are conceptual or experimental exercises rather than production-ready applications.
- Results should be interpreted within the limitations of the datasets, models, and evaluation settings used.

---

## Author

**BSc Data Science Student**

PUSL 3205 – Large Language Models and Generative AI

**GitHub:** [amashaE](https://github.com/amashaE)

