import logging
from typing import Optional
from ollama import Client
from ai_engine.base_provider import AIEngineProvider
from utils.context import AnalysisContext
from ai_engine.prompt_builder import PromptBuilder

logger = logging.getLogger(__name__)

class OllamaProvider(AIEngineProvider):
    """
    Ollama AI Provider Strategy.
    Connects to a local Ollama server to generate responses using open-source models.
    """
    def __init__(self, model: str = "llama3", base_url: str = "http://localhost:11434"):
        """
        Initializes the Ollama provider.

        Args:
            model (str): The name of the Ollama model to use (e.g., 'llama3', 'mistral').
            base_url (str): The base URL of the local Ollama instance.
        """
        self.model = model
        self.base_url = base_url
        self.client = self._get_client()

    def _get_client(self) -> Client:
        """
        Initializes and returns the official Ollama Python client.
        """
        try:
            return Client(host=self.base_url)
        except Exception as e:
            logger.error(f"Failed to initialize Ollama client: {e}")
            raise RuntimeError(f"Ollama client initialization failed: {e}") from e

    def generate(self, prompt: str, context: Optional[AnalysisContext] = None) -> str:
        """
        Generates a response from the Ollama model based on the provided prompt, using streaming, retries, and token counting.
        """
        import time
        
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

        prompt_tokens_est = len(actual_prompt) // 4
        
        # UI Progress Notification
        try:
            import streamlit as st
            try:
                st.toast(f"Ollama ({self.model}) is thinking... (~{prompt_tokens_est} prompt tokens)", icon="⏳")
            except: pass
        except ImportError: pass

        logger.info(f"Sending prompt to Ollama ({self.model}) at {self.base_url}. Est. Prompt tokens: {prompt_tokens_est}")
        
        start_time = time.time()
        max_retries = 2
        
        for attempt in range(max_retries + 1):
            try:
                response_stream = self.client.chat(
                    model=self.model,
                    messages=[{'role': 'user', 'content': actual_prompt}],
                    options={
                        'num_predict': 200,
                        'temperature': 0.2,
                        'top_p': 0.8
                    },
                    stream=True
                )
                
                content = ""
                chunk_count = 0
                for chunk in response_stream:
                    if 'message' in chunk and 'content' in chunk['message']:
                        content += chunk['message']['content']
                        chunk_count += 1
                        
                        # Show incremental progress
                        if chunk_count % 100 == 0:
                            try:
                                import streamlit as st
                                st.toast(f"Ollama generating... (~{len(content)//4} tokens so far)", icon="⏳")
                            except: pass
                            
                ollama_response_time = time.time() - start_time
                response_tokens_est = len(content) // 4
                
                logger.info(f"Ollama inference finished in {ollama_response_time:.2f}s. Est. Response tokens: {response_tokens_est}")
                
                metrics = (
                    f"\n\n---\n"
                    f"*⏱️ Inference Time: {ollama_response_time:.2f}s | "
                    f"📝 Prompt Tokens: ~{prompt_tokens_est} | "
                    f"💬 Response Tokens: ~{response_tokens_est}*"
                )
                
                return content + metrics
                
            except Exception as e:
                logger.warning(f"Ollama attempt {attempt + 1} failed: {e}")
                if attempt == max_retries:
                    logger.error("Ollama max retries reached.")
                    return f"Ollama generation failed after {max_retries + 1} attempts. Please switch to Local Mode or Gemini."
                time.sleep(2)
