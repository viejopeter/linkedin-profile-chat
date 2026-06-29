"""Module for querying indexed LinkedIn profile data.

This module contains the logic to query our vector database index using the LLM.
It has two functions:
1. One to automatically generate 3 initial facts when a profile is first loaded.
2. One to answer any custom conversational questions typed by the user.
"""

import logging
from typing import Any

# LlamaIndex helper for creating structured prompt templates
from llama_index.core import VectorStoreIndex, PromptTemplate

from modules.llm_interface import create_ollama_llm
import config

logger = logging.getLogger(__name__)

def generate_initial_facts(index: VectorStoreIndex) -> str:
    """Generates interesting facts about the person's career or education.
    
    How it works:
    1. Instantiates a local Ollama LLM.
    2. Builds a LlamaIndex PromptTemplate using the facts template in config.py.
    3. Assembles a Query Engine that automatically fetches the most relevant profile chunks
       and feeds them to the LLM to get a summary response.
    """
    try:
        # Step 1: Create a local LLM instance
        ollama_llm = create_ollama_llm(
            temperature=0.0,
            max_new_tokens=500,
            decoding_method="sample"
        )
        
        # Step 2: Build the prompt template
        facts_prompt = PromptTemplate(template=config.INITIAL_FACTS_TEMPLATE)
        
        # Step 3: Create the query engine
        # LlamaIndex coordinates retrieving similarity chunks and plugging them into the prompt.
        query_engine = index.as_query_engine(
            streaming=False,
            similarity_top_k=config.SIMILARITY_TOP_K,
            llm=ollama_llm,
            text_qa_template=facts_prompt
        )
        
        # Step 4: Run the query and return the text response
        query = "Provide three interesting facts about this person's career or education."
        response = query_engine.query(query)
        
        return response.response
    except Exception as e:
        logger.error(f"Error in generate_initial_facts: {e}")
        return "Failed to generate initial facts."


def answer_user_query(index: VectorStoreIndex, user_query: str) -> Any:
    """Answers a custom question using the vector database and the LLM.
    
    How it works:
    1. Performs semantic search using a Retriever to find the top K nodes/chunks 
       most similar to the user's question.
    2. Joins those chunks together into a single "context" block.
    3. Feeds that context + the user's question into the LLM using our strict prompt template.
    """
    try:
        # Step 1: Setup a local LLM with strict settings (greedy decoding) so it doesn't hallucinate
        ollama_llm = create_ollama_llm(
            temperature=0.0,
            max_new_tokens=250,
            decoding_method="greedy"
        )
        
        # Step 2: Build the QA prompt template
        question_prompt = PromptTemplate(template=config.USER_QUESTION_TEMPLATE)
        
        # Step 3: Retrieve relevant text chunks (RAG retrieval step)
        base_retriever = index.as_retriever(similarity_top_k=config.SIMILARITY_TOP_K)
        source_nodes = base_retriever.retrieve(user_query)
        
        # Step 4: (Optional) Print retrieved text blocks to logs for debugging
        context_str = "\n\n".join([node.node.get_text() for node in source_nodes])
        
        # Step 5: Build the query engine and execute the question
        query_engine = index.as_query_engine(
            streaming=False,
            similarity_top_k=config.SIMILARITY_TOP_K,
            llm=ollama_llm,
            text_qa_template=question_prompt
        )
        
        answer = query_engine.query(user_query)
        return answer
    except Exception as e:
        logger.error(f"Error in answer_user_query: {e}")
        return "Failed to get an answer."

