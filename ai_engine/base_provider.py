from abc import ABC, abstractmethod
from typing import Optional
from utils.context import AnalysisContext

class AIEngineProvider(ABC):
    """
    Abstract base class for AI Engine strategies.
    All providers (Gemini, Ollama, Local) must implement the generate method.
    """
    @abstractmethod
    def generate(self, prompt: str, context: Optional[AnalysisContext] = None) -> str:
        """
        Generates a response based on the prompt and optional structured context.
        """
        pass
