"""Module for extracting LinkedIn profile data.

This module is responsible for fetching the raw profile JSON data. 
To make development easy and cheap, it supports both a "Mock Mode" 
(fetching a pre-saved profile online) and "Live Mode" (using the ProxyCurl API).
"""

import requests
import logging
from typing import Dict, Optional, Any

import config

# Initialize logging for troubleshooting
logger = logging.getLogger(__name__)

def extract_linkedin_profile(
    linkedin_profile_url: str, 
    api_key: Optional[str] = None, 
    mock: bool = False
) -> Dict[str, Any]:
    """Extract LinkedIn profile data using ProxyCurl API or a mock JSON file.
    
    Args:
        linkedin_profile_url: The URL of the target LinkedIn profile.
        api_key: The ProxyCurl API key (only needed for live fetching).
        mock: Boolean flag. If True, bypasses the live API and loads sample profile data.
    
    Returns:
        A dictionary representation of the LinkedIn profile fields.
    """
    
    # --- MOCK MODE ---
    # If mock is True, we fetch a pre-defined JSON file from our course S3 storage.
    # This prevents using real API credits during development.
    if mock:
        logger.info(f"Loading mock LinkedIn profile data from {config.MOCK_DATA_URL}")
        try:
            # Send an HTTP GET request to download the mock JSON file
            response = requests.get(config.MOCK_DATA_URL)
            response.raise_for_status() # Raise an exception for HTTP errors (4xx or 5xx)
            
            profile_data = response.json() # Parse response body as JSON
            return profile_data
        except Exception as e:
            logger.error(f"Error fetching mock profile data: {e}")
            return {}
            
    # --- LIVE MODE ---
    # If mock is False, we require a ProxyCurl API key to pull live profile details.
    if not api_key:
        logger.error("ProxyCurl API key is required when mock is False.")
        return {}
        
    # Setup HTTP Headers with Authorization Token
    headers = {'Authorization': 'Bearer ' + api_key}
    
    # Target endpoint URL for Nubela ProxyCurl LinkedIn API
    api_endpoint = 'https://nubela.co/proxycurl/api/v2/linkedin'
    
    # Define query parameters to send with the GET request
    params = {
        'url': linkedin_profile_url,
        'fallback_to_cache': 'on-demand', # Use cached data if available, otherwise fetch live
        'use_cache': 'if-present',
    }
    
    logger.info(f"Extracting LinkedIn profile data for {linkedin_profile_url} using ProxyCurl API")
    try:
        # Perform the HTTP GET request to ProxyCurl
        response = requests.get(api_endpoint, params=params, headers=headers)
        response.raise_for_status()
        profile_data = response.json()
        
        # --- DATA CLEANING ---
        # Strip out empty fields (None, empty strings, empty lists) 
        # so we don't feed useless empty information into our vector database index.
        clean_data = {}
        for key, value in profile_data.items():
            if value not in [None, "", [], {}]:
                clean_data[key] = value
        return clean_data
        
    except Exception as e:
        logger.error(f"Error fetching live profile data from ProxyCurl: {e}")
        return {}