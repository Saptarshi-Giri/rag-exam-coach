# RAG Exam Coach

A Retrieval-Augmented Generation (RAG) based intelligent exam assistant designed to provide accurate, context-aware explanations for competitive exam preparation (GATE, UPSC, GRE).

---

## Overview

RAG Exam Coach combines large language models with a curated knowledge base to ensure reliable and faithful responses. Unlike traditional AI assistants, it strictly grounds answers in verified study materials, minimizing hallucinations and improving conceptual clarity.

---

## Key Features

* **Knowledge-Grounded Responses**
  Ensures all outputs are derived from a predefined knowledge base

* **Retrieval-Augmented Generation (RAG)**
  Integrates semantic retrieval with LLM reasoning for accurate answers

* **Session-Aware Memory**
  Tracks user interactions within a session to provide contextual continuity

* **Dynamic Information Retrieval**
  Supports external search for up-to-date exam notifications and syllabus changes

---

## Architecture

The system follows a modular RAG pipeline:

1. Query Processing
2. Knowledge Retrieval (Vector/Structured KB)
3. Context Injection
4. LLM Response Generation
5. Memory Update

---

## Technology Stack

* **Language:** Python
* **LLM Integration:** Groq API / OpenAI-compatible APIs
* **Architecture:** Retrieval-Augmented Generation (RAG)
* **Environment:** Virtual Environment (venv)

---

## Project Structure

```bash
exam_coach/
├── app.py
├── graph.py
├── nodes.py
├── knowledge_base.py
├── state.py
├── requirements.txt
├── .gitignore
```

---

## Setup Instructions

### Clone Repository

```bash
git clone https://github.com/your-username/rag-exam-coach.git
cd rag-exam-coach
```

### Create Virtual Environment

```bash
python -m venv venv
venv\Scripts\activate   # Windows
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Configure Environment Variables

Create a `.env` file in the root directory:

```bash
GROQ_API_KEY=your_api_key_here
```

---

## Running the Application

```bash
python app.py
```

---

## Use Case

This project is intended for students preparing for competitive examinations who require:

* Accurate conceptual explanations
* Reliable, non-hallucinated responses
* Up-to-date exam-related information

---

## Security Considerations

* Sensitive credentials are managed via environment variables
* `.env` is excluded using `.gitignore`

---

## Future Enhancements

* Web-based interface (Streamlit / React)
* Personalized learning analytics
* Multi-user session handling
* Expanded subject coverage

---

## Author

**Saptarshi Giri**
GitHub: https://github.com/Saptarshi-Giri

---

## License

This project is licensed under the MIT License.
