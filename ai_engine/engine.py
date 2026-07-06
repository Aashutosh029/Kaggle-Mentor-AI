import os
import logging
from ai_engine.gemini_provider import GeminiProvider
from ai_engine.ollama_provider import OllamaProvider
from ai_engine.local_provider import LocalProvider
from typing import Optional
from utils.context import AnalysisContext

logger = logging.getLogger(__name__)

class AIEngine:
    """
    The AIEngine context class that routes requests to the appropriate AI Provider Strategy.
    Dynamically fetches configuration from Streamlit session state if available.
    """
    def __init__(self):
        # We don't initialize the provider once; we fetch it dynamically in get_provider()
        self._cache = {}

    def get_provider(self):
        try:
            # Try to get configuration from Streamlit session state
            import streamlit as st
            
            # Read provider mode
            if "persistent_ai_provider" in st.session_state:
                mode = st.session_state["persistent_ai_provider"].lower()
            else:
                mode = os.getenv("AI_MODE", "gemini").lower()
                
            # Initialize appropriate provider based on mode
            if mode == "ollama":
                model = st.session_state.get("persistent_ollama_model", "gemma3:4b")
                logger.info(f"Initializing AIEngine in OLLAMA mode (model: {model}).")
                return OllamaProvider(model=model)
                
            elif mode == "local":
                logger.info("Initializing AIEngine in LOCAL mode.")
                return LocalProvider()
                
            else:
                # Default is Gemini
                model = st.session_state.get("persistent_gemini_model", "gemini-2.5-flash")
                logger.info(f"Initializing AIEngine in GEMINI mode (model: {model}).")
                return GeminiProvider(model=model)
                
        except (ImportError, RuntimeError):
            # Fallback if not running in Streamlit or script run context is missing
            mode = os.getenv("AI_MODE", "gemini").lower()
            if mode == "ollama":
                return OllamaProvider()
            elif mode == "local":
                return LocalProvider()
            else:
                return GeminiProvider()

    def _generate_cache_key(self, provider, prompt: str, context: Optional[AnalysisContext]) -> str:
        import hashlib
        provider_name = provider.__class__.__name__
        model = getattr(provider, 'model', 'default')
        context_str = ""
        if context:
            # We hash a small representation of the dataset to avoid large string conversions
            shape = context.dataset_profile.get("dataset_shape", "") if context.dataset_profile else ""
            cols = len(context.dataset_profile.get("column_names", [])) if context.dataset_profile else 0
            context_str = f"shape:{shape}_cols:{cols}"
            
        raw_key = f"{provider_name}_{model}_{prompt}_{context_str}"
        return hashlib.md5(raw_key.encode('utf-8')).hexdigest()

    def generate(self, prompt: str, context: Optional[AnalysisContext] = None) -> str:
        """
        Routes the generation request to the active provider with caching.
        Falls back to Local Rule-Based Provider in case of any failures.
        """
        provider = self.get_provider()
        cache_key = self._generate_cache_key(provider, prompt, context)
        
        if cache_key in self._cache:
            logger.info(f"Returning cached response for prompt: {prompt}")
            return self._cache[cache_key]
            
        try:
            response = provider.generate(prompt, context=context)
            if response:
                self._cache[cache_key] = response
            return response
        except Exception as e:
            logger.error(f"Active AI provider ({provider.__class__.__name__}) failed: {e}. Falling back to Local Rule-Based Engine.")
            
            # Record fallback in context metadata if available
            if context:
                context.metadata["ai_provider_failed"] = True
                context.metadata["ai_provider_error"] = str(e)
                
            try:
                from ai_engine.local_provider import LocalProvider
                local_provider = LocalProvider()
                fallback_response = local_provider.generate(prompt, context=context)
                
                # Append warning badge in output markdown
                warning_header = "> [!WARNING]\n> **AI Provider Offline**: Could not connect to Gemini/Ollama. Using Local Rule-Based Engine fallback insights.\n\n"
                return warning_header + fallback_response
            except Exception as e_fallback:
                logger.exception(f"Local fallback also failed: {e_fallback}")
                return "AI summary is temporarily unavailable. Please try again or clear the session from Settings."

# Instantiate a global instance to be imported by other modules
engine = AIEngine()
