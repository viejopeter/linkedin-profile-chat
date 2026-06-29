"""Configuration settings for the linkedin-profile-chat.

This file holds all the parameter settings, models, API keys, and prompt templates.
Keeping them here allows you to tweak the system's behavior without editing the actual logic code.
"""

# --- OLLAMA SETTINGS ---
# The URL where your local Ollama instance is running. 
# Defaults to localhost (port 11434).
OLLAMA_BASE_URL = "http://localhost:11434"

# --- MODEL SETTINGS ---
# The local LLM model used to answer questions and summarize details.
LLM_MODEL_ID = "gemma4:e2b"

# The local embedding model used to transform text into numerical vectors.
# This allows us to perform semantic search on the profile.
EMBEDDING_MODEL_ID = "nomic-embed-text:latest"

# --- PROXYCURL API SETTINGS ---
# The API key required to scrape live LinkedIn profiles via the ProxyCurl service.
PROXYCURL_API_KEY = ""  # Replace with your actual key if scraping live URLs

# --- MOCK DATA ---
# A fallback URL containing a sample LinkedIn profile JSON file so you can test 
# the application immediately without an API key or live internet scraping.
MOCK_DATA_URL = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/ZRe59Y_NJyn3hZgnF1iFYA/linkedin-profile-data.json"

# --- QUERY & LLM PARAMETERS ---
# How many of the most relevant chunks of text we should pull from the vector database.
SIMILARITY_TOP_K = 5

# Control how creative/random the LLM is. 
# 0.0 makes the model fully deterministic and factual, ideal for Q&A.
TEMPERATURE = 0.0

# Limit on the number of tokens the LLM can generate in its response.
MAX_NEW_TOKENS = 500

# Minimum number of tokens the LLM should generate.
MIN_NEW_TOKENS = 1

# Additional generation settings (top_k and top_p are used to control diversity)
TOP_K = 50
TOP_P = 1

# --- CHUNKING SETTINGS ---
# The maximum size (in tokens) of each text node after splitting the profile data.
CHUNK_SIZE = 500

# --- LLM PROMPT TEMPLATES ---
# Prompts control the instructions we give to the LLM. LlamaIndex will fill in 
# {context_str} with profile details and {query_str} with the question/request.

# Template used when the application generates the initial 3 interesting facts.
INITIAL_FACTS_TEMPLATE = """
You are an AI assistant that provides detailed answers based on the provided context.

Context information is below:

{context_str}

Based on the context provided, answer the question: {query_str}

Answer in detail, using only the information provided in the context.
"""

# Template used during the conversational chat with the user.
# Crucially, it instructs the model to say "I don't know..." if information is missing.
USER_QUESTION_TEMPLATE = """
You are an AI assistant that provides detailed answers to questions based on the provided context.

Context information is below:

{context_str}

Question: {query_str}

Answer in full details, using only the information provided in the context. If the answer is not available in the context, say "I don't know. The information is not available on the LinkedIn page."
"""
