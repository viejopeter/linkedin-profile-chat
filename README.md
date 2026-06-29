# linkedin-profile-chat

An AI-powered Q&A chatbot application that allows you to semantically query and analyze LinkedIn profiles locally. 

This project implements a Retrieval-Augmented Generation (RAG) pipeline using **LlamaIndex** to process LinkedIn profiles, **Ollama** to run models locally, and **Gradio** to provide an interactive web browser interface.

---

## Exactly How It Works

1. **Profile Data Ingestion:** The app fetches a profile JSON containing structured fields (work experience, education, skills, headline).
2. **Text Narrative Structuring:** The raw JSON is processed and rewritten into a clean, human-readable resume-like text block to optimize the context space for the LLM.
3. **Semantic Chunking:** The formatted profile is segmented into overlapping text chunks of up to 500 tokens using LlamaIndex's `SentenceSplitter`.
4. **Vector Embedding:** Each text chunk is sent to a local **Ollama** embedding model (`nomic-embed-text`) which outputs a numerical vector representing its meaning.
5. **Database Indexing:** The chunks and vectors are indexed in a local `VectorStoreIndex`.
6. **Query & Retrieval (RAG):** When you ask a question (e.g., *"Where did Leon study?"*), the query is converted into a vector, and the database retrieves the top 5 most similar text chunks.
7. **LLM Generation:** The retrieved text chunks are injected into a strict prompt template alongside your question, and a local LLM (`gemma4:e2b` or `qwen3.5:0.8b`) generates a factual answer.

---

## Default Example Data (What We Query)

By default, the application runs in **Mock Mode** using a pre-saved profile of **Leon Katsnelson** (Director & CTO of IBM Skills Network). 

**Where the Mock Data Comes From:** 
Rather than packaging a large JSON file locally, the application downloads the mock profile data dynamically via an HTTP GET request from a public **IBM Cloud Object Storage S3 bucket** (the URL is configured in `config.py` as `MOCK_DATA_URL`). This makes it easy to run tests immediately without needing an API key or local files.

When you boot the application, it reads this profile and uses the local LLM to generate the following **3 Initial Insights**:
1. **Foundational Education:** Leon Katsnelson holds an Honours BSc in Computer Science from York University, completed between 1982 and 1985.
2. **Entrepreneurial Philosophy:** He is described as a serial Intrepreneur who focuses on value creation using technology rather than technology itself, acting as a "Definite Optimist."
3. **Broad Technical Expertise:** His professional focus spans AI, Database systems, Big Data, Data Science, and Cloud Computing, with a long history of product management and technical leadership roles at IBM.

Once loaded, you can ask the chatbot specific questions about his career, such as:
* *You:* "Did Leon work with DB2?"
* *Bot:* "Yes, Leon Katsnelson worked at IBM as a Program Director responsible for the competitive positioning and business strategy of DB2 database products."

---

## Models & Tech Stack

This application is built entirely on local AI tools, ensuring your profile queries do not leave your machine:
- **Embedding Model:** `nomic-embed-text:latest` (8192 token context window, ideal for chunking resumes).
- **Default LLM:** `gemma4:e2b` (Google Gemma 2 2B instruct model, lightweight and fast for local execution).
- **Alternative LLM:** `qwen3.5:0.8b` (Qwen 2.5 0.8B instruct model, extremely fast for low-resource environments).
- **Framework:** `LlamaIndex` (for document parsing, vector indexing, and RAG retrieval).
- **Frontend UI:** `Gradio` (for the browser-based chat layout).

---

## Prerequisites

Ensure you have **Python 3.11+** installed, then:

1. Download and run **[Ollama](https://ollama.com/)** in the background.
2. Pull the required models to your local machine:
   ```bash
   # Pull the embedding model
   ollama pull nomic-embed-text:latest

   # Pull the default LLM
   ollama pull gemma4:e2b

   # (Optional) Pull the fast alternative LLM
   ollama pull qwen3.5:0.8b
   ```

---

## Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/viejopeter/linkedin-profile-chat.git
   cd linkedin-profile-chat
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install the dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Add ProxyCurl API Key (Optional):**
   If you want to query live profile URLs instead of using the mock data, open `config.py` and replace `PROXYCURL_API_KEY` with your Nubela ProxyCurl key:
   ```python
   PROXYCURL_API_KEY = "your-proxycurl-key-here"
   ```

---

## How to Run

### 1. Interactive Command Line Interface (CLI)
You can run the application directly in your terminal:
```bash
# Start with the default mock profile
python main.py --mock

# Start with a live LinkedIn profile URL (requires a ProxyCurl API key in config.py)
python main.py --url "https://www.linkedin.com/in/username/"
```
Type your questions at the `You:` prompt, and type `exit` to quit.

### 2. Web Interface (Browser)
To launch the responsive Gradio web interface:
```bash
python app.py
```
Open the URL shown in the terminal (usually `http://127.0.0.1:5000`) in your browser. 
- **Tab 1 ("Process LinkedIn Profile"):** Select your LLM model, toggle mock/live mode, and click **Process Profile** to build the index and view the 3 interesting facts.
- **Tab 2 ("Chat"):** Type questions and chat conversationally about the loaded profile.

---

## Project Structure

* `config.py` - Holds model, server, and RAG configuration parameters.
* `app.py` - Sets up the Gradio Blocks layout, tab routing, and session state.
* `main.py` - Argument parser and script execution for CLI runs.
* `modules/`
  * `data_extraction.py` - Handles S3 mock downloads and Nubela ProxyCurl API requests.
  * `data_processing.py` - Implements the text cleaner, chunk splitter, and vector database indexer.
  * `llm_interface.py` - Manages LLM connections to local Ollama.
  * `query_engine.py` - Creates the RAG search retriever and prompt-completion engine.

---

## License
Licensed under the MIT License. See the LICENSE file for details.