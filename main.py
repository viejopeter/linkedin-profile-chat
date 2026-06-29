"""Main script for running the linkedin-profile-chat in the terminal.

This file serves as the Command Line Interface (CLI) launcher. It sets up 
command-line argument parsing, guides the processing workflow, and starts 
the terminal-based chatbot interaction.
"""

import sys
import time
import logging
import argparse

# Import our custom modules
from modules.data_extraction import extract_linkedin_profile
from modules.data_processing import split_profile_data, create_vector_database, verify_embeddings
from modules.query_engine import generate_initial_facts, answer_user_query
from typing import Optional
import config

# Set up clean logging to display information clearly in the terminal
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(stream=sys.stdout)
    ]
)

logger = logging.getLogger(__name__)

def process_linkedin(linkedin_url: str, api_key: Optional[str] = None, mock: bool = False) -> None:
    """Processes a LinkedIn URL: extracts data, indexes it, and launches the chat loop.

    Steps:
    1. Extract profile data (mock JSON or live API).
    2. Format and split the profile text into nodes (chunks).
    3. Generate vectors/embeddings and store them in the VectorStoreIndex.
    4. Validate embeddings.
    5. Output initial facts to the user.
    6. Launch the terminal-based Q&A chat.
    """
    try:
        # Step 1: Extract the profile data
        profile_data = extract_linkedin_profile(linkedin_url, api_key, mock=mock)
        
        if not profile_data:
            logger.error("Failed to retrieve profile data.")
            return
        
        # Step 2: Split the data into nodes/chunks
        nodes = split_profile_data(profile_data)
        
        # Step 3: Store chunks and generate embeddings in a vector database index
        vectordb_index = create_vector_database(nodes)
        
        if not vectordb_index:
            logger.error("Failed to create vector database.")
            return
        
        # Step 4: Verify that all node embeddings generated correctly
        if not verify_embeddings(vectordb_index):
            logger.warning("Some embeddings may be missing or invalid.")
        
        # Step 5: Generate and display the 3 initial interesting facts
        initial_facts = generate_initial_facts(vectordb_index)
        
        print("\nHere are 3 interesting facts about this person:")
        print(initial_facts)
        
        # Step 6: Start the interactive chatbot interface loop
        chatbot_interface(vectordb_index)
        
    except Exception as e:
        logger.error(f"Error occurred: {str(e)}")


def chatbot_interface(index) -> None:
    """Provides a simple terminal-based chatbot loop for user Q&A.
    
    Continues to prompt the user until they type 'exit', 'quit', or 'bye'.
    """
    print("\nYou can now ask more in-depth questions about this person. Type 'exit', 'quit', or 'bye' to quit.")
    
    while True:
        # Get question from user
        user_query = input("You: ")
        
        # Check for termination keyword
        if user_query.lower() in ['exit', 'quit', 'bye']:
            print("Bot: Goodbye!")
            break
        
        # Display typing simulation
        print("Bot is typing...", end='')
        sys.stdout.flush()
        time.sleep(1)
        print('\r', end='')
        
        # Query the index and print the response
        response = answer_user_query(index, user_query)
        print(f"Bot: {response.response.strip()}\n")


def main() -> None:
    """Main execution function. Sets up command line arguments and runs processing."""
    
    # 1. Define command line arguments
    parser = argparse.ArgumentParser(description='linkedin-profile-chat - LinkedIn Profile Analyzer')
    parser.add_argument('--url', type=str, help='LinkedIn profile URL')
    parser.add_argument('--api-key', type=str, help='ProxyCurl API key')
    parser.add_argument('--mock', action='store_true', help='Use mock data instead of API')
    parser.add_argument('--model', type=str, help='LLM model to use (e.g., "gemma4:e2b")')
    
    args = parser.parse_args()
    
    # 2. If CLI args aren't provided, ask the user interactively
    linkedin_url = args.url or input("Enter LinkedIn profile URL (or press Enter to use mock data): ")
    use_mock = args.mock or not linkedin_url
    
    # 3. Allow dynamically overriding the default LLM model
    if args.model:
        from modules.llm_interface import change_llm_model
        change_llm_model(args.model)
    
    # 4. Fetch the ProxyCurl API key from config or CLI or interactive input
    api_key = args.api_key or config.PROXYCURL_API_KEY
    if not use_mock and not api_key:
        api_key = input("Enter ProxyCurl API key: ")
    
    # 5. Use the default mock profile URL if running mock mode without url input
    if use_mock and not linkedin_url:
        linkedin_url = "https://www.linkedin.com/in/leonkatsnelson/"
    
    # 6. Execute processing pipeline
    process_linkedin(linkedin_url, api_key, mock=use_mock)

if __name__ == "__main__":
    main()