"""Gradio web interface for the linkedin-profile-chat.

This file provides a Web User Interface (Web UI) using Gradio.
It allows users to:
1. Load and process profile data (using mock or real URL) via a nice forms tab.
2. Select a specific local LLM model from a dropdown menu.
3. Conversate with the loaded profile in a dedicated Chat tab.
"""

import sys
import logging
import uuid
import gradio as gr

# Import modules from our project
from modules.data_extraction import extract_linkedin_profile
from modules.data_processing import split_profile_data, create_vector_database, verify_embeddings
from modules.llm_interface import change_llm_model
from modules.query_engine import generate_initial_facts, answer_user_query
import config

# Setup clean terminal logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(stream=sys.stdout)
    ]
)

logger = logging.getLogger(__name__)

# --- SESSION STORAGE ---
# Since multiple users or tabs can connect to Gradio, we store active database 
# indexes in this dictionary, mapped to unique random UUIDs (session_id).
active_indices = {}


def process_profile(linkedin_url: str, api_key: str, use_mock: bool, selected_model: str):
    """Processes a LinkedIn profile and stores its index in memory under a session ID.
    
    Returns:
        Initial facts generated about the profile, and the unique session ID.
    """
    # Validation step: Require URL and key if mock mode is turned off
    if not use_mock:
        if not linkedin_url:
            return "Please enter a LinkedIn profile URL or select 'Use Mock Data'.", None
        if not api_key:
            return "Please enter a ProxyCurl API key or select 'Use Mock Data'.", None

    try:
        # Dynamically change the Ollama model in config if selected
        if selected_model:
            change_llm_model(selected_model)
            
        # Step 1: Extract profile details
        profile_data = extract_linkedin_profile(linkedin_url, api_key, mock=use_mock)
        if not profile_data:
            return "Failed to retrieve profile data. Check logs for details.", None
            
        # Step 2: Chunk the data
        nodes = split_profile_data(profile_data)
        if not nodes:
            return "Failed to parse profile data.", None
            
        # Step 3: Index in vector database
        vectordb_index = create_vector_database(nodes)
        if not vectordb_index:
            return "Failed to create vector database index.", None
            
        # Step 4: Verify embeddings
        verify_embeddings(vectordb_index)
        
        # Step 5: Generate interesting insights
        initial_facts = generate_initial_facts(vectordb_index)
        
        # Step 6: Create a unique session ID, store the index, and return facts
        session_id = str(uuid.uuid4())
        active_indices[session_id] = vectordb_index
        
        return initial_facts, session_id
        
    except Exception as e:
        logger.error(f"Error in process_profile: {e}")
        return f"Error occurred: {str(e)}", None


def chat_with_profile(session_id: str, user_query: str, chat_history: list):
    """Retrieves the active index for a session and queries it with the user's question.
    
    Returns:
        Updated list of chat history containing [user_message, bot_response] pairs.
    """
    # Error checking: Ensure a profile has been processed
    if not session_id:
        return chat_history + [[user_query, "No profile loaded. Please process a LinkedIn profile first."]]
    
    if session_id not in active_indices:
        return chat_history + [[user_query, "Session expired. Please process the LinkedIn profile again."]]
    
    if not user_query.strip():
        return chat_history
    
    try:
        # Get the database index linked to this session
        index = active_indices[session_id]
        
        # Ask the RAG query engine to answer the question
        response = answer_user_query(index, user_query)
        
        # Append query/response pair to history for display in the Gradio Chatbot
        return chat_history + [[user_query, response.response.strip()]]
    
    except Exception as e:
        logger.error(f"Error in chat_with_profile: {e}")
        return chat_history + [[user_query, f"Error: {str(e)}"]]


def create_gradio_interface():
    """Builds and wires the visual layout of the Gradio application."""
    
    # Supported local Ollama model IDs
    available_models = [
        "gemma4:e2b",
        "qwen3.5:0.8b"
    ]
    
    # gr.Blocks defines our custom layouts and blocks
    with gr.Blocks(title="linkedin-profile-chat") as demo:
        gr.Markdown("# linkedin-profile-chat")
        gr.Markdown("Analyze and chat about LinkedIn profiles (Running Locally with Ollama)")
        
        # --- TAB 1: Profile Loader ---
        with gr.Tab("Process LinkedIn Profile"):
            with gr.Row():
                with gr.Column():
                    linkedin_url = gr.Textbox(
                        label="LinkedIn Profile URL",
                        placeholder="https://www.linkedin.com/in/username/"
                    )
                    api_key = gr.Textbox(
                        label="ProxyCurl API Key (Leave empty to use mock data)",
                        placeholder="Your ProxyCurl API Key",
                        type="password",
                        value=config.PROXYCURL_API_KEY
                    )
                    use_mock = gr.Checkbox(label="Use Mock Data", value=True)
                    model_dropdown = gr.Dropdown(
                        choices=available_models,
                        label="Select LLM Model",
                        value=config.LLM_MODEL_ID
                    )
                    process_btn = gr.Button("Process Profile")
                
                with gr.Column():
                    result_text = gr.Textbox(label="Initial Facts", lines=10)
                    session_id = gr.Textbox(label="Session ID", visible=False) # Hidden session state
            
            # Wire up button click event handler
            process_btn.click(
                fn=process_profile,
                inputs=[linkedin_url, api_key, use_mock, model_dropdown],
                outputs=[result_text, session_id]
            )
        
        # --- TAB 2: Conversational Chat ---
        with gr.Tab("Chat"):
            gr.Markdown("Chat with the processed LinkedIn profile")
            
            chatbot = gr.Chatbot(height=500)
            chat_input = gr.Textbox(
                label="Ask a question about the profile",
                placeholder="What is this person's current job title?"
            )
            
            chat_btn = gr.Button("Send")
            
            # Action handles for clicking Send or pressing Enter
            chat_btn.click(
                fn=chat_with_profile,
                inputs=[session_id, chat_input, chatbot],
                outputs=[chatbot]
            )
            
            chat_input.submit(
                fn=chat_with_profile,
                inputs=[session_id, chat_input, chatbot],
                outputs=[chatbot]
            )
    
    return demo


if __name__ == "__main__":
    # Create the block demo and launch server on port 5000
    demo = create_gradio_interface()
    demo.launch(
        server_name="127.0.0.1",  
        server_port=5000,
        share=False
    )

