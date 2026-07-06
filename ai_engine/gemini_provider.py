import os
import logging
from dotenv import load_dotenv
from google import genai
from google.genai import errors
from typing import Optional
from ai_engine.base_provider import AIEngineProvider
from utils.context import AnalysisContext
from ai_engine.prompt_builder import PromptBuilder

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

class GeminiProvider(AIEngineProvider):
    def __init__(self, model: str = "gemini-2.5-flash"):
        self.model = model
        self.client = self._get_client()

    def _get_client(self) -> genai.Client:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            logger.error("GEMINI_API_KEY is not set.")
            raise ValueError("GEMINI_API_KEY environment variable is required.")
        
        try:
            return genai.Client()
        except Exception as e:
            logger.error(f"Failed to initialize Gemini client: {e}")
            raise RuntimeError(f"Client initialization failed: {e}") from e

    def generate(self, prompt: str, context: Optional[AnalysisContext] = None) -> str:
        if not prompt or not isinstance(prompt, str):
            raise ValueError("Prompt must be a non-empty string.")

        # Centralized Prompt Builder Logic
        if prompt == "dataset" and context:
            actual_prompt = PromptBuilder.build_dataset_prompt(context)
        elif prompt == "eda" and context:
            actual_prompt = PromptBuilder.build_eda_prompt(context)
        elif prompt == "ml" and context:
            actual_prompt = PromptBuilder.build_ml_prompt(context)
        else:
            actual_prompt = prompt # fallback

        try:
            logger.info(f"Sending prompt to Gemini ({self.model})...")
            response = self.client.models.generate_content(
                model=self.model,
                contents=actual_prompt,
            )
            
            if response.text is not None:
                return response.text
            else:
                logger.warning("Received an empty text response from Gemini.")
                return ""
                
        except errors.APIError as e:
            logger.error(f"API Error from Gemini: {e}")
            raise RuntimeError(f"Failed to get response from Gemini API: {e}") from e
        except Exception as e:
            logger.error(f"Unexpected error while calling Gemini: {e}")
            raise RuntimeError(f"An unexpected error occurred: {e}") from e
