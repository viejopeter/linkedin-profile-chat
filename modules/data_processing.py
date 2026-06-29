"""Module for processing LinkedIn profile data.

This module prepares the raw JSON data for the LLM by:
1. Converting JSON key-value pairs into a clean text narrative.
2. Segmenting (chunking) the text into smaller nodes so search results are precise.
3. Loading the chunks into a vector database (VectorStoreIndex) for semantic search.
"""

import logging
from typing import Dict, List, Any, Optional

# LlamaIndex classes for document representations and index structures
from llama_index.core import Document, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter

# Import the function that instantiates the embedding model
from modules.llm_interface import create_ollama_embedding
import config

logger = logging.getLogger(__name__)

def format_profile_to_text(profile_data: Dict[str, Any]) -> str:
    """Formats raw LinkedIn profile dict into a clean, human-readable text.
    
    Why this is done: Raw JSON is often cluttered with structure syntax (braces, quotes, nulls)
    which wastes LLM context window space. Converting to a structured text block
    helps the LLM read it easily like a resume.
    """
    lines = []
    
    # 1. Full name extraction
    full_name = profile_data.get('full_name') or f"{profile_data.get('first_name', '')} {profile_data.get('last_name', '')}".strip()
    if full_name:
        lines.append(f"Name: {full_name}")
    
    # 2. Headline and Basic Details
    headline = profile_data.get('headline')
    if headline:
        lines.append(f"Headline: {headline}")
        
    occupation = profile_data.get('occupation')
    if occupation:
        lines.append(f"Occupation: {occupation}")
        
    summary = profile_data.get('summary')
    if summary:
        lines.append(f"Summary: {summary}")
        
    location = ", ".join(filter(None, [profile_data.get('city'), profile_data.get('state'), profile_data.get('country_full_name')]))
    if location:
        lines.append(f"Location: {location}")
        
    # 3. Work Experience Section
    experiences = profile_data.get('experiences', [])
    if experiences:
        lines.append("\nWork Experience:")
        for exp in experiences:
            title = exp.get('title')
            company = exp.get('company')
            loc = exp.get('location')
            desc = exp.get('description')
            
            starts = exp.get('starts_at') or {}
            ends = exp.get('ends_at') or {}
            start_str = f"{starts.get('month', '')}/{starts.get('year', '')}" if starts.get('year') else "Unknown"
            end_str = f"{ends.get('month', '')}/{ends.get('year', '')}" if ends.get('year') else "Present"
            
            exp_str = f"- {title} at {company} ({start_str} to {end_str})"
            if loc:
                exp_str += f" - Location: {loc}"
            lines.append(exp_str)
            if desc:
                # Indent descriptions so the LLM recognizes they belong to this specific job
                desc_lines = desc.strip().split('\n')
                for dl in desc_lines:
                    if dl.strip():
                        lines.append(f"  {dl.strip()}")
                        
    # 4. Education Section
    education = profile_data.get('education', [])
    if education:
        lines.append("\nEducation:")
        for edu in education:
            school = edu.get('school')
            degree = edu.get('degree_name')
            field = edu.get('field_of_study')
            
            starts = edu.get('starts_at') or {}
            ends = edu.get('ends_at') or {}
            start_str = str(starts.get('year', ''))
            end_str = str(ends.get('year', ''))
            date_range = f" ({start_str} - {end_str})" if start_str or end_str else ""
            
            edu_str = f"- {school}"
            if degree or field:
                edu_str += f": {degree or ''} in {field or ''}".strip(": ")
            edu_str += date_range
            lines.append(edu_str)
            
    # 5. Skills Section
    skills = profile_data.get('skills', [])
    if skills:
        lines.append(f"\nSkills: {', '.join(skills)}")
        
    # 6. Languages Section
    languages = profile_data.get('languages', [])
    if languages:
        lines.append(f"\nLanguages: {', '.join(languages)}")
        
    return "\n".join(lines)


def split_profile_data(profile_data: Dict[str, Any]) -> List:
    """Splits the LinkedIn profile JSON data into smaller document chunks (nodes).
    
    Why: Embedding a single massive text block makes search queries inaccurate.
    We split it into smaller overlapping pieces (chunks) so that when you query,
    we only retrieve the most relevant sections of the profile.
    """
    try:
        # Step 1: Format JSON dictionary into one readable string
        profile_text = format_profile_to_text(profile_data)

        # Step 2: Wrap the string inside LlamaIndex's Document object
        document = Document(text=profile_text)

        # Step 3: Instantiate a SentenceSplitter (uses chunk_size from config)
        splitter = SentenceSplitter(chunk_size=config.CHUNK_SIZE)
        
        # Step 4: Parse the document into nodes (individual text chunks)
        nodes = splitter.get_nodes_from_documents([document])
        
        logger.info(f"Created {len(nodes)} nodes from profile data")
        return nodes
    except Exception as e:
        logger.error(f"Error in split_profile_data: {e}")
        return []


def create_vector_database(nodes: List) -> Optional[VectorStoreIndex]:
    """Stores the document chunks (nodes) in a vector database index.
    
    What it does:
    1. Instantiates the embedding model (nomic-embed-text).
    2. Sends each text node to the embedding model to generate numerical vectors.
    3. Bundles nodes and vectors together inside a searchable VectorStoreIndex.
    """
    try:
        # Get the configured local embedding model
        embedding_model = create_ollama_embedding()

        # Build the searchable index structure
        index = VectorStoreIndex(
            nodes=nodes,
            embed_model=embedding_model,
            show_progress=True # Show progress bar during generation in terminal
        )
        
        logger.info("Vector database created successfully")
        return index
    except Exception as e:
        logger.error(f"Error in create_vector_database: {e}")
        return None


def verify_embeddings(index: VectorStoreIndex) -> bool:
    """Verify that all nodes in the database index have valid embedding vectors.
    
    Why: Sometimes embedding requests to Ollama fail or return None. This function
    validates that the vector database is fully populated and ready for query.
    """
    try:
        # Access internal storage context and indices
        vector_store = index._storage_context.vector_store
        node_ids = list(index.index_struct.nodes_dict.keys())
        missing_embeddings = False

        # Check each indexed chunk ID to ensure an embedding exists
        for node_id in node_ids:
            embedding = vector_store.get(node_id)
            if embedding is None:
                logger.warning(f"Node ID {node_id} has a None embedding.")
                missing_embeddings = True
            else:
                logger.debug(f"Node ID {node_id} has a valid embedding.")
        
        if missing_embeddings:
            logger.warning("Some node embeddings are missing")
            return False
        else:
            logger.info("All node embeddings are valid")
            return True
    except Exception as e:
        logger.error(f"Error in verify_embeddings: {e}")
        return False
