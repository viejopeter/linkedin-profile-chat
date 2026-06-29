"""Module for interfacing with local Ollama LLMs and Embeddings.

This module acts as the bridge between LlamaIndex and your local Ollama server.
It sets up the models that do the heavy lifting:
- Embeddings (turns text into numbers)
- LLM (understands and generates text responses)
"""

import logging

# LlamaIndex Ollama connector classes
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama

import config

logger = logging.getLogger(__name__)

def create_ollama_embedding() -> OllamaEmbedding:
    """Creates an Ollama Embedding model for vector representation.
    
    What it does: Connects to the local Ollama instance and loads the 
    specified embedding model (e.g. nomic-embed-text) which will convert 
    each text chunk into a vector of floats.
    """
    ollama_embedding = OllamaEmbedding(
        model_name=config.EMBEDDING_MODEL_ID,
        base_url=config.OLLAMA_BASE_URL,
    )
    logger.info(f"Created Ollama Embedding model: {config.EMBEDDING_MODEL_ID}")
    return ollama_embedding


def create_ollama_llm(
    temperature: float = config.TEMPERATURE,
    max_new_tokens: int = config.MAX_NEW_TOKENS,
    decoding_method: str = "sample"
) -> Ollama:
    """Creates an Ollama LLM connection for generating responses.
    
    Parameters:
        temperature: Controls randomness. Low temperature (0.0) means the 
                     model will always choose the most likely words, yielding 
                     more stable/factual answers.
        max_new_tokens: The absolute limit of words/tokens to generate.
        decoding_method: Choose "greedy" (strict, no randomness) or "sample".
    """
    # Ollama uses temperature=0 for strict/greedy decoding
    temp = 0.0 if decoding_method == "greedy" else temperature
    
    ollama_llm = Ollama(
        model=config.LLM_MODEL_ID,
        base_url=config.OLLAMA_BASE_URL,
        temperature=temp,
        request_timeout=120.0, # Long timeout in case model takes a while to boot locally
    )
    logger.info(f"Created Ollama LLM model: {config.LLM_MODEL_ID}")
    return ollama_llm


def change_llm_model(new_model_id: str) -> None:
    """Changes the active LLM model ID in configuration dynamically.
    
    Allows swapping between different local models (e.g., swapping from 
    Gemma to Qwen) in the Gradio web application interface.
    """
    global config
    config.LLM_MODEL_ID = new_model_id
    logger.info(f"Changed LLM model to: {new_model_id}")

