# Final Reflection – PUSL3205

## Large Language Models and Generative AI

## 1. Introduction

Throughout the PUSL3205 – Large Language Models and Generative AI module, I had the opportunity to explore different areas of Artificial Intelligence through six practical laboratory sessions.

These practical activities allowed me to move beyond theoretical understanding and gain hands-on experience with Machine Learning, Natural Language Processing, Large Language Models, Transformer architectures, fine-tuning, Retrieval-Augmented Generation (RAG), and AI agents.

At the beginning of this module, several of the concepts, frameworks, and technologies were unfamiliar to me. However, through completing the practical sessions, experimenting with different approaches, and troubleshooting implementation issues, I gradually developed a better understanding of how modern AI applications are developed and how their different components work together.

## 2. Learning Experience Throughout the Laboratory Sessions

### Lab 01 – Sentiment Analysis Using Traditional Machine Learning

The first laboratory introduced me to applying traditional Machine Learning techniques to a Natural Language Processing problem.

Using the UCI Sentiment Labelled Sentences dataset, I explored text preprocessing, exploratory data analysis, feature extraction using the Bag-of-Words approach, and sentiment classification using Logistic Regression and Linear Support Vector Machine (SVM).

I learned how textual information can be transformed into numerical features and used to train classification models. I also gained experience evaluating model performance using accuracy, precision, recall, F1-score, and confusion matrices.

Comparing the two classifiers helped me understand that different algorithms can produce slightly different results even when trained using the same dataset and features. Both models achieved approximately 82% accuracy in my experiment.

This practical strengthened my understanding of the traditional Machine Learning workflow and provided a foundation for the more advanced NLP concepts explored in the following laboratories.

### Lab 02 – AI in Everyday Challenges

This laboratory allowed me to explore how Large Language Models can be applied to practical everyday challenges through a group-based product design activity.

Our group selected the challenge of student time management and developed the concept of **NextUp AI**, an AI-powered student planner.

The proposed solution focused on helping university students organise academic responsibilities, assignments, group projects, study sessions, and personal activities. We explored its main features, target users, system workflow, and application interface through mockups.

This activity helped me understand that developing an AI-based solution involves more than selecting a model or implementing code. It also requires identifying a real problem, understanding user requirements, designing suitable features, and considering the practical usefulness of the proposed solution.

I also developed a better appreciation of the opportunities and limitations of using LLMs in everyday applications, including the importance of using computational resources efficiently.

### Lab 03 – Developing a Tiny Transformer Language Model

This laboratory was particularly valuable because it introduced me to the internal architecture of transformer-based language models.

Using PyTorch and the TinyStories dataset, I implemented a small character-level transformer language model for next-character prediction and text generation.

I explored important transformer components, including token and positional embeddings, masked multi-head self-attention, feed-forward networks, residual connections, layer normalisation, and dropout.

I also trained the model, monitored training and validation loss, and evaluated its performance using perplexity. In addition, I compared the baseline architecture with a smaller model containing fewer transformer layers and attention heads.

The comparison helped me understand the relationship between model size and performance. The baseline model achieved a validation perplexity of 3.09, while the smaller model achieved 3.32 with approximately half the number of parameters.

Generating short stories using different prompts also helped me observe the capabilities and limitations of a small language model. Although the model could produce basic story patterns, its outputs sometimes contained repetition and coherence problems.

Through this practical, I gained a deeper understanding of how language models learn patterns from training data and generate text based on previously learned representations.

### Lab 04 – Fine-Tuning an LLM Using LoRA/QLoRA

This laboratory introduced me to adapting an existing pre-trained language model for a specific domain instead of training a language model entirely from scratch.

I used Qwen2.5-0.5B-Instruct as the base model and developed a small fictional customer-support dataset for TechNova Computers.

I explored parameter-efficient fine-tuning using LoRA and QLoRA, including 4-bit NF4 quantisation, and implemented the training process using Hugging Face Transformers, PEFT, TRL, and BitsAndBytes.

One important concept I learned was that parameter-efficient fine-tuning allows a model to be adapted by training a relatively small number of additional parameters rather than updating the entire model.

I also gained experience monitoring training and evaluation loss across multiple epochs. The evaluation loss was lowest at epoch 2 and increased in subsequent epochs, suggesting possible overfitting.

This helped me understand the importance of evaluating fine-tuned models rather than assuming that additional training always improves performance. I also recognised how dataset size and quality can influence the reliability and generalisation of a fine-tuned model.

### Lab 05 – Hybrid Retrieval and Reranking for a University RAG Assistant

This laboratory introduced me to Retrieval-Augmented Generation and different approaches to information retrieval.

I worked on a University RAG Assistant that retrieves relevant information from university documents and uses a language model to generate context-based answers.

I explored document processing, text embeddings, vector databases, and dense vector retrieval using ChromaDB. I also implemented keyword-based retrieval using BM25.

An important part of this practical was experimenting with hybrid retrieval, where the results from dense and keyword-based retrieval were combined using Reciprocal Rank Fusion (RRF). I then applied a Cross-Encoder to rerank the retrieved documents.

I compared the hybrid retrieval approach with the baseline system using retrieval metrics such as Recall@5 and Mean Reciprocal Rank (MRR), as well as retrieval latency and answer correctness.

The evaluation showed that hybrid retrieval improved MRR before reranking. However, the baseline system achieved better Recall@5 and MRR after reranking, while both approaches achieved the same answer correctness of 58.3%.

This was an important learning experience because it demonstrated that adding more components to an AI system does not automatically improve its overall performance. Different approaches involve trade-offs, and their effectiveness must be determined through proper evaluation.

Through this laboratory, I developed a better understanding of RAG architecture, dense and sparse retrieval, ranking fusion, reranking, and the importance of evaluating AI-generated answers.

### Lab 06 – Building a Tool-Using AI Agent with Ollama

The final laboratory brought together several concepts explored throughout the module and introduced me to developing AI agents capable of interacting with external tools and services.

I completed the practical through four main components:

- **Part A – Calculator Agent with Multiple Tools:** Developed an agent capable of performing calculations, retrieving date and time information, interacting with Notepad, searching and creating files, and retrieving system information.
- **Part B – AI Agent with Persistent Memory:** Implemented SQLite-based persistent memory, allowing the agent to store and retrieve information across different sessions, including after restarting the application.
- **Part C – RAG Agent:** Integrated the university-document RAG functionality with an AI agent, allowing it to retrieve information from university documents using dedicated search tools.
- **Part D – Google Calendar AI Agent:** Integrated the Google Calendar API using OAuth 2.0 authentication. The agent was able to check daily schedules and create calendar events.

I used Ollama to run the local language model and LangChain to implement tool-calling functionality.

This laboratory helped me understand how an LLM can go beyond generating text by selecting and executing appropriate tools to complete practical tasks.

I also learned the importance of integrating different components, handling authentication, managing persistent information, and testing individual tools to ensure that the complete agent functions correctly.

## 3. Challenges Faced

Throughout the practical sessions, I encountered several challenges, particularly when setting up development environments, installing dependencies, understanding unfamiliar libraries, and troubleshooting implementation errors.

Some concepts, such as Transformer architecture, parameter-efficient fine-tuning, RAG pipelines, and agent tool calling, required additional time and experimentation before I could understand how they worked in practice.

I also experienced challenges when connecting different components within an application. For example, fine-tuning required configuring compatible libraries and computational resources. Developing the RAG assistant involved ensuring that document processing, retrieval, and answer generation worked together correctly. Similarly, integrating Google Calendar required OAuth authentication and appropriate API configuration.

Another challenge was evaluating the performance of different approaches. I learned that obtaining a working implementation is only one part of developing an AI system. It is equally important to evaluate its performance, identify limitations, and understand whether an alternative approach actually provides an improvement.

I gradually learned to approach these issues step by step by examining error messages, reviewing documentation, testing individual components, and making necessary corrections.

These experiences improved my debugging, independent learning, and problem-solving abilities.

## 4. Skills and Knowledge Developed

By completing the six practical laboratory sessions, I developed experience and improved my understanding in the following areas:

- Python programming for AI applications.
- Natural Language Processing and text classification.
- Text preprocessing and feature extraction.
- Machine Learning model development and evaluation.
- Transformer architecture and language model training.
- Parameter-efficient fine-tuning using LoRA and QLoRA.
- Quantisation and computational efficiency.
- Retrieval-Augmented Generation and document-based question answering.
- Dense and keyword-based information retrieval.
- Vector databases, ranking fusion, and reranking.
- AI agent development and tool calling using LangChain.
- Persistent memory implementation using SQLite.
- External API integration and OAuth authentication.
- Local LLM execution using Ollama.
- Project organisation and documentation using Git and GitHub.

In addition to technical knowledge, I improved my ability to learn unfamiliar technologies, investigate implementation problems, evaluate different approaches, and complete practical tasks through experimentation.

## 5. Overall Reflection

Looking back at the beginning of this module, I can recognise an improvement in my understanding of Large Language Models and their practical applications.

Initially, many of the concepts were unfamiliar, and implementing them independently seemed challenging. However, completing each laboratory helped me gradually build my knowledge, starting with traditional Machine Learning techniques and progressing towards transformer-based models, fine-tuning, RAG systems, and AI agents.

One of the most valuable lessons I learned is that developing an effective AI application requires more than understanding how a language model generates responses. It also involves data preparation, model selection, retrieval, memory management, tool integration, authentication, testing, and performance evaluation.

I particularly found the RAG and AI agent implementations valuable because they demonstrated how different technologies can be integrated into a single application to solve practical problems.

The practical experiments also taught me the importance of recognising limitations and interpreting results carefully. Not every advanced technique necessarily produces better outcomes, and proper evaluation is essential when making decisions about an AI system.

Maintaining this GitHub portfolio also helped me understand the importance of organising code, documenting implementations, and maintaining a record of practical development.

Overall, these laboratory sessions helped me become more familiar with the technologies and development approaches used in modern Generative AI applications.

## 6. Future Improvements

Although these practical sessions provided a valuable introduction to modern AI technologies, I recognise that there is still much more to explore and learn.

In the future, I would like to improve my knowledge and practical skills in the following areas:

- Exploring more advanced LLM architectures and model optimisation techniques.
- Experimenting with different fine-tuning approaches and larger, higher-quality datasets.
- Improving RAG retrieval performance, answer grounding, and evaluation methods.
- Exploring more reliable AI agent planning and tool-selection strategies.
- Learning to deploy AI applications for real-world users.
- Developing more efficient, scalable, and reliable AI systems.
- Applying the knowledge gained through these practical sessions to larger projects and real-world problems.

I also hope to continue strengthening my programming and software development skills so that I can build more complete AI applications independently.

## 7. Conclusion

Overall, completing the six laboratory sessions was a valuable learning experience that helped me explore the development of AI applications, starting from traditional Machine Learning approaches and progressing towards more advanced LLM-based systems.

The practical work improved my technical understanding, confidence in using AI development tools, and ability to investigate and solve implementation problems.

More importantly, it helped me understand how different AI technologies can be combined to develop practical solutions and why experimentation and evaluation are essential throughout the development process.

This portfolio represents not only the practical work completed for the module but also my learning progress and growing understanding of Generative AI and its applications.

I consider this experience an important foundation for continuing to develop my knowledge and practical skills in Data Science and Artificial Intelligence.

---

**Module:** PUSL3205 – Large Language Models and Generative AI  
**Portfolio:** Six Practical Laboratory Sessions  
**Repository:** [PUSL3205-LLM-Practical-Portfolio](https://github.com/amashaE/PUSL3205-LLM-Practical-Portfolio)
