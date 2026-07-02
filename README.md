# AI Language Models for Persuasive Counter-Arguments

**A comparative study of GPT-3.5, LLaMA 3.1, LLaMA 3 and Gemma 2 for generating persuasive counter-arguments, with and without Retrieval-Augmented Generation (RAG).**

*MSc Data Science Dissertation — University of Surrey*

---

## 📌 Overview

Can large language models generate persuasive, well-grounded counter-arguments — and how much does retrieval grounding improve them?

This project benchmarks four LLMs on counter-argument generation using debate data from **Kialo**, comparing each model's output in two settings:

1. **RAG pipeline** — responses grounded in retrieved debate evidence via a FAISS vector store
2. **Baseline (no retrieval)** — the same prompts sent directly to each model

Outputs are then evaluated for relevance and quality using cosine similarity and BLEU scores.

## 🔍 Key Findings

- **GPT-3.5** produced the most contextually relevant counter-arguments overall
- **Gemma 2 (9B)** offered the best computational efficiency, making it a strong choice where speed and cost matter
- Retrieval grounding (RAG) improved response quality by anchoring arguments in actual debate evidence rather than model priors

## 🏗️ Pipeline Architecture

```mermaid
flowchart LR
    A[Kialo debate dataset] --> B[Text splitting<br/>RecursiveCharacterTextSplitter<br/>chunk 800 / overlap 50]
    B --> C[OpenAI Embeddings]
    C --> D[FAISS vector store]
    D --> E[RetrievalQAWithSourcesChain]
    F[Prompt template<br/>counter-argument generation] --> E
    E --> G[GPT-3.5 / LLaMA 3.1 / LLaMA 3 / Gemma 2]
    G --> H[Evaluation<br/>cosine similarity · BLEU · argument mining]
```

**Steps:**
1. **Exploratory data analysis** — text-length distributions and LDA topic modelling (gensim) to understand the structure and themes of the debate corpus
2. **Chunking & embedding** — documents split into 800-character chunks (50 overlap) and embedded with OpenAI embeddings
3. **Vector indexing** — chunks stored in a FAISS index for similarity-based retrieval
4. **Generation** — each model prompted via LangChain, both through `RetrievalQAWithSourcesChain` (RAG) and a plain `LLMChain` (baseline)
5. **Argument mining** — an LLM-based chain used to extract and analyse the argumentative structure of generated responses
6. **Evaluation** — cosine similarity between generated text and source evidence, plus BLEU scoring against references

## 🤖 Models Compared

| Model | Provider / Runtime | Notes |
|---|---|---|
| GPT-3.5 (`gpt-3.5-turbo-instruct`) | OpenAI API | Most contextually relevant outputs |
| LLaMA 3.1 (8B Instant) | Groq LPU | Fast open-weight baseline |
| LLaMA 3 (8B, tool-use preview) | Groq LPU | |
| Gemma 2 (9B-IT) | Groq LPU | Best computational efficiency |

Open-weight models were served via **Groq's LPU inference API** for low-latency generation.

## 🛠️ Tech Stack

**Python** · **LangChain** · **FAISS** · **OpenAI API** · **Groq API** · pandas · scikit-learn · NLTK · gensim (LDA) · Matplotlib / Plotly

## 📂 Repository Structure

| File | Description |
|---|---|
| `A_Comparative_Study_of_AI_Language_Models_in_Generating_Persuasive_Counter_Arguments_.ipynb` | Main notebook: RAG pipeline, model comparison and evaluation |
| `a_comparative_study_of_ai_language_models_in_generating_persuasive_counter_arguments_.py` | Script version of the main pipeline |
| `data_analysis_dataset.py` | Exploratory data analysis: text statistics and LDA topic modelling of the debate corpus |

## ▶️ Running the Project

1. Install dependencies:
   ```bash
   pip install langchain langchain-community langchain-openai langchain-groq faiss-cpu openai groq nltk gensim scikit-learn pandas matplotlib plotly
   ```
2. Set your API keys as environment variables:
   ```bash
   export OPENAI_API_KEY="your-key"
   export GROQ_API_KEY="your-key"
   ```
3. Open the notebook and run the cells in order, or run the script version.

> ⚠️ API keys are read from environment variables and are never hard-coded.

## 🎓 About

This work was completed as my MSc Data Science dissertation at the University of Surrey. It reflects my interest in how retrieval grounding, prompt design and model choice affect the quality of AI-generated arguments — and how to evaluate LLM outputs quantitatively.

**Simran Singh**
📧 simransinghuk0606@gmail.com · [LinkedIn](https://www.linkedin.com/in/simransingh1996/) · [GitHub](https://github.com/Simran0606)
