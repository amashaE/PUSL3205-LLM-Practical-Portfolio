# PUSL 3205 – Large Language Models and Generative AI
## Practical Assessment Portfolio

Welcome to my practical assessment portfolio for **PUSL 3205 – Large Language Models and Generative AI**.

This repository contains the work completed across six practical lab sheets, covering traditional machine learning, real-world applications of LLMs, Transformer architecture, parameter-efficient fine-tuning, Retrieval-Augmented Generation (RAG), and AI agents.

The practicals provided hands-on experience in developing, experimenting with, evaluating, and integrating machine-learning models and Large Language Models using Python and various AI frameworks.

---

## Table of Contents

1. [Portfolio Overview](#portfolio-overview)
2. [Lab Sheets](#lab-sheets)
3. [Technologies and Tools](#technologies-and-tools)
4. [Key Learning Outcomes](#key-learning-outcomes)
5. [Development Environment](#development-environment)
6. [Repository Structure](#repository-structure)

---

## Portfolio Overview

| Lab | Practical | Main Focus |
|---|---|---|
| 01 | Sentiment Analysis Using Traditional Machine Learning | Text preprocessing, Bag of Words and classification |
| 02 | AI in Everyday Challenges | LLM-based product design and responsible AI |
| 03 | Tiny Transformer Language Model | Transformer implementation and language modelling |
| 04 | Fine-Tuning an LLM using LoRA/QLoRA | Parameter-efficient fine-tuning |
| 05 | Hybrid Retrieval and Reranking for a University RAG Assistant | Hybrid information retrieval and RAG evaluation |
| 06 | Building AI Agents with Multiple Tools | Tool calling, persistent memory, RAG and API integration |

---

## Lab Sheets

### Lab Sheet 01 – Sentiment Analysis Using Traditional Machine Learning

**Objective:** Develop a sentiment classification system to identify positive and negative reviews using traditional machine-learning algorithms.

**Implementation:**
- Combined Amazon, IMDb and Yelp review datasets.
- Performed text preprocessing, including lowercasing, punctuation removal and whitespace cleaning.
- Explored frequent words in positive and negative reviews.
- Applied Bag of Words (BoW) using Scikit-learn's `CountVectorizer`.
- Trained Logistic Regression and Support Vector Machine (SVM) classifiers.
- Evaluated model performance using accuracy, precision, recall, F1-score and confusion matrices.
- Tested the trained models using new review sentences.

**Dataset:** UCI Sentiment Labelled Sentences Dataset – 2,748 reviews.

**Experimental Results:**

| Model | Accuracy | F1-score |
|---|---:|---:|
| Logistic Regression | 82.18% | 82.17% |
| SVM | 81.82% | 81.82% |

**Key Learning:** Text preprocessing, feature extraction, supervised classification and model evaluation.

[View Lab Sheet 01](./Lab-01-Sentiment-Analysis/)

---

### Lab Sheet 02 – AI in Everyday Challenges

**Project:** NextUp AI – An LLM-Powered Student Planner

**Group:** Group 5 – The Busy Student

**Objective:** Explore how Large Language Models can address everyday challenges through the design of an AI-powered product.

**Problem Addressed:**

University students often struggle to balance lectures, assignments, group projects, study sessions, extracurricular activities and personal commitments.

**Proposed Solution:**

NextUp AI is a proposed student-planning product that uses LLM capabilities to transform academic information into manageable tasks and balanced weekly schedules.

**Main Work Completed:**
- Identified a real-world student time-management problem.
- Developed a product concept and identified its target users.
- Proposed key features and potential LLM applications.
- Designed the system workflow.
- Created four application screen mock-ups and a system flowchart.
- Explored resource-efficient AI design to reduce unnecessary LLM processing and energy consumption.
- Documented product-design decisions and their rationale.

**Project Deliverables:**
- Activity Outcomes
- Resource-Efficient AI Design
- Discussion Summary
- Prototype Gallery

**Key Learning:** Applying LLM concepts to real-world problems, product design, workflow planning and responsible AI considerations.

[View Lab Sheet 02](./Lab-02-NextUp-AI/)

---

### Lab Sheet 03 – Tiny Transformer Language Model

**Objective:** Implement and train a small character-level Transformer language model using PyTorch.

**Dataset:** [TinyStories – Hugging Face](https://huggingface.co/datasets/roneneldan/TinyStories)

A subset of 5,000 training stories was used for the experiment.

**Implementation:**
- Loaded and preprocessed the TinyStories dataset.
- Applied character-level tokenization.
- Prepared input and target sequences for next-character prediction.
- Implemented token and positional embeddings.
- Built masked multi-head self-attention and feed-forward layers.
- Incorporated residual connections, layer normalization and dropout.
- Trained the model using cross-entropy loss and backpropagation.
- Generated text using different starting prompts.
- Compared baseline and smaller Transformer configurations.

**Baseline Model Configuration:**

| Parameter | Value |
|---|---:|
| Embedding dimension | 128 |
| Attention heads | 4 |
| Transformer layers | 4 |
| Block size | 128 |
| Trainable parameters | 821,248 |
| Training epochs | 5 |

**Experimental Results:**

| Model | Parameters | Validation Loss | Perplexity |
|---|---:|---:|---:|
| Baseline Transformer | 821,248 | 1.1284 | 3.09 |
| Smaller Transformer | 424,704 | 1.1994 | 3.32 |

The baseline model achieved better validation performance, while the smaller model required fewer parameters.

Generated stories demonstrated that the model learned basic language patterns, although grammatical errors, repetition and incoherent phrases remained.

**Key Learning:** Transformer architecture, self-attention, character-level language modelling, PyTorch training and evaluation using validation loss and perplexity.

[View Lab Sheet 03](./Lab-03-Tiny-Transformer/)

---

### Lab Sheet 04 – Fine-Tuning an LLM using LoRA/QLoRA

**Objective:** Fine-tune a pretrained instruction-following language model for a specific domain using parameter-efficient fine-tuning techniques.

**Project:** TechNova Computers – Domain-Specific Customer Support Assistant

**Base Model:** Qwen2.5-0.5B-Instruct

**Implementation:**
- Loaded a pretrained instruction-tuned language model.
- Created a custom dataset containing 32 question-and-answer pairs about a fictional computer shop.
- Configured 4-bit NF4 quantization using BitsAndBytes.
- Applied LoRA adapters to selected model layers.
- Fine-tuned the model using Hugging Face PEFT and TRL's `SFTTrainer`.
- Compared the original and fine-tuned model responses.
- Evaluated training and evaluation loss.

**Environment:**

| Component | Configuration |
|---|---|
| Platform | Google Colab |
| GPU | NVIDIA Tesla T4 |
| Quantization | 4-bit NF4 |
| Compute precision | FP16 |
| Fine-tuning method | QLoRA |

**Training Results:**

- Trainable parameters: 8,798,208
- Percentage of parameters reported as trainable: approximately 2.7162%
- Training epochs: 6
- Lowest evaluation loss: 0.5336 at epoch 3

Training loss generally decreased, but evaluation loss increased after epoch 2. This suggested possible overfitting.

The experiment also demonstrated that fine-tuning does not automatically guarantee factual accuracy or reliable generalisation, particularly when using a small training dataset.

**Key Learning:** Pretrained LLM configuration, quantization, LoRA adapters, QLoRA fine-tuning and model evaluation.

[View Lab Sheet 04](./Lab-04-QLoRA-Fine-Tuning/)

---

### Lab Sheet 05 – Hybrid Retrieval and Reranking for a University RAG Assistant

**Objective:** Enhance a Retrieval-Augmented Generation system by combining keyword-based and semantic retrieval with ranking and reranking techniques.

**Project:** University AI Assistant

**Implementation:**
- Developed a baseline vector-based RAG system.
- Implemented BM25 keyword retrieval.
- Combined BM25 and dense vector retrieval.
- Applied Reciprocal Rank Fusion (RRF) to combine retrieval rankings.
- Used Cross-Encoder reranking to reorder retrieved document chunks.
- Integrated the retrieval pipeline with an LLM for answer generation.
- Experimentally compared the hybrid system with the baseline system.

**Technologies:**

- Python 3.12
- Streamlit
- LangChain
- ChromaDB
- Qwen3 Embedding 0.6B
- BM25 (`rank-bm25`)
- Cross-Encoder
- Ollama
- Llama 3.2 3B

**Evaluation Methodology:**

The systems were evaluated using 12 questions based on university documents.

Metrics included:
- Recall@5
- Mean Reciprocal Rank (MRR)
- Human-assessed answer correctness
- Retrieval and reranking latency

**Experimental Results:**

| Metric | Baseline | Hybrid |
|---|---:|---:|
| Recall@5 before reranking | 1.000 | 1.000 |
| MRR before reranking | 0.667 | 0.715 |
| Recall@5 after reranking | 1.000 | 0.917 |
| MRR after reranking | 0.750 | 0.725 |
| Average total retrieval and reranking latency | 1.126 s | 1.099 s |
| Answer correctness | 58.3% | 58.3% |

**Observations:**

The hybrid approach achieved a higher MRR before reranking, indicating improved initial ranking performance in this experiment. However, the baseline system performed better on Recall@5 and MRR after reranking.

Both systems achieved the same answer correctness score. Therefore, the experiment did not establish an overall improvement in answer correctness through hybrid retrieval.

**Key Learning:** RAG architecture, semantic and keyword retrieval, Reciprocal Rank Fusion, Cross-Encoder reranking and experimental evaluation of retrieval systems.

[View Lab Sheet 05](./Lab-05-Hybrid-RAG/)

---

### Lab Sheet 06 – Building AI Agents with Multiple Tools

**Objective:** Develop AI agents capable of interacting with tools, maintaining persistent memory, retrieving external knowledge and performing tasks through APIs.

**LLM:** Llama 3.2 3B using Ollama

This practical consists of four main parts.

#### Part A – Calculator Agent with Multiple Tools

Developed an AI agent using LangChain tool calling and Ollama.

Implemented six tools:

- Calculator
- Date and Time
- Notepad
- File Search
- File Creation
- System Information

The agent interprets natural-language instructions, selects an appropriate tool, executes the operation and returns the result.

#### Part B – AI Agent with Persistent Memory

Developed an agent using SQLite to store and retrieve information across different interactions.

Implemented:
- Persistent information storage.
- Memory search and retrieval.
- Information access after application restart.
- Integration with the calculator tool.

#### Part C – Retrieval-Augmented Generation (RAG) Agent

Integrated a RAG system with an AI agent using the existing university knowledge base developed in Lab Sheet 05.

Implemented tools:
- RAG Search
- Memory Search
- Calculator

The agent retrieves relevant university information from ChromaDB and uses the retrieved context to generate responses.

#### Part D – Google Calendar AI Agent

Integrated Google Calendar API with an AI agent using OAuth 2.0 authentication.

Implemented tools:
- Check Today's Schedule
- Create Calendar Event

The agent can interpret natural-language calendar instructions, retrieve daily events and create calendar events using the Asia/Colombo time zone.

**Technologies:**

- Python 3.12
- Ollama
- Llama 3.2 3B
- Qwen3 Embedding 0.6B
- LangChain
- ChromaDB
- SQLite
- Google Calendar API
- Google OAuth 2.0

**Key Learning:** LLM tool calling, agent execution workflows, persistent memory, RAG integration and external API interaction.

[View Lab Sheet 06](./Lab-06-AI-Agents/)

---

## Technologies and Tools

The practicals introduced and applied a range of programming languages, frameworks, libraries and AI tools.

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Development Environment | Google Colab, Local Python Environment |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Traditional Machine Learning | Scikit-learn |
| Natural Language Processing | NLTK |
| Deep Learning | PyTorch |
| Dataset Management | Hugging Face Datasets |
| LLM Fine-Tuning | Transformers, PEFT, TRL, BitsAndBytes |
| Language Models | Qwen2.5, Llama 3.2 |
| Embeddings | Qwen3 Embedding |
| LLM Runtime | Ollama |
| RAG and Agent Framework | LangChain |
| Vector Database | ChromaDB |
| Keyword Retrieval | BM25 |
| Ranking and Reranking | Reciprocal Rank Fusion, Cross-Encoder |
| Persistent Storage | SQLite |
| Web Application | Streamlit |
| External API Integration | Google Calendar API, OAuth 2.0 |
| Version Control | Git and GitHub |

---

## Key Learning Outcomes

Across the six practicals, I gained hands-on experience in the following areas:

1. **Natural Language Processing:** Preprocessing text, exploring language patterns and performing sentiment classification.

2. **LLM Applications:** Identifying real-world problems that can be addressed using LLM-based solutions and designing AI-powered product concepts.

3. **Transformer Architecture:** Understanding embeddings, positional encoding, masked self-attention, multi-head attention and language-model training.

4. **LLM Fine-Tuning:** Applying quantization, LoRA and QLoRA to adapt pretrained language models for domain-specific tasks.

5. **Retrieval-Augmented Generation:** Developing RAG pipelines using document ingestion, embeddings, vector databases, hybrid retrieval and reranking.

6. **AI Agents:** Building agents that use tools, maintain persistent memory and interact with external services.

7. **Model Evaluation:** Applying suitable evaluation metrics, comparing experimental configurations and identifying model limitations.

8. **Responsible and Resource-Efficient AI:** Considering computational requirements, model efficiency, data quality and the limitations of generated outputs.

---

## Development Environment

Most practical implementations were developed using Python and Google Colab. Local development was also used for applications involving Ollama, ChromaDB, SQLite and Google Calendar integration.

**Main development tools:**
- Python 3.12
- Google Colab
- Visual Studio Code
- Git and GitHub
- Ollama

Some experiments used Google Colab GPU acceleration, while selected LLM and agent applications were executed locally using Ollama.

---

## Repository Structure

The repository is organised into six folders, one for each practical lab sheet.

```text
PUSL3205-LLM-Practical-Portfolio/
│
├── README.md
│
├── Lab-01-Sentiment-Analysis/
│   ├── README.md
│   ├── sentiment_analysis.ipynb
│   └── screenshots/
│
├── Lab-02-NextUp-AI/
│   ├── README.md
│   ├── activity-outcomes.pdf
│   ├── resource-efficient-ai.pdf
│   ├── discussion-summary.pdf
│   └── mockups/
│
├── Lab-03-Tiny-Transformer/
│   ├── README.md
│   ├── Lab_Sheet_3_Tiny_Transformer.ipynb
│   └── screenshots/
│
├── Lab-04-QLoRA-Fine-Tuning/
│   ├── README.md
│   ├── Lab_Sheet_04.ipynb
│   └── screenshots/
│
├── Lab-05-Hybrid-RAG/
│   ├── README.md
│   ├── app.py
│   ├── ingest.py
│   ├── rag_pipeline.py
│   ├── hybrid_rag_pipeline.py
│   ├── hybrid_retrieval.py
│   ├── evaluate_retrieval.py
│   ├── evaluate_answers.py
│   ├── architecture.md
│   └── requirements.txt
│
└── Lab-06-AI-Agents/
    ├── README.md
    ├── calculator_agent.py
    ├── memory_agent.py
    ├── rag_agent.py
    ├── calendar_agent.py
    ├── calendar_ai_agent.py
    └── requirements.txt
```



---

## Acknowledgement

These practicals were completed as part of the PUSL 3205 – Large Language Models and Generative AI module assessment.

The portfolio represents the practical implementation, experimentation and learning outcomes achieved across the six lab sheets.

