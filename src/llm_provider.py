"""
Task-Centric LLM Provider Architecture

This module defines a unified interface for different LLM providers, allowing
seamless switching between models and providers without changing agent logic.

Key concepts:
- LLMProvider: Abstract base class for all LLM integrations
- NormalizedResponse: Standard response format across all providers
- TaskContext: Metadata about the task being executed
"""

from dataclasses import dataclass, asdict
from typing import Dict, Any, List, Optional, Protocol, Literal
from abc import ABC, abstractmethod
import time
from enum import Enum


TaskType = Literal[
    "voting",
    "arbitration",
    "planning",
    "context_retrieval",
    "evidence_gating",
    "fusion",
    "deliberation",
    "custom"
]


class ProviderType(Enum):
    """Supported LLM providers."""
    DEEPSEEK = "deepseek"
    GEMINI = "gemini"
    KIMI = "kimi"
    OPENAI = "openai"
    CUSTOM = "custom"


@dataclass
class UsageMetrics:
    """Unified usage metrics across providers."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    
    def __post_init__(self):
        if self.total_tokens == 0 and (self.prompt_tokens > 0 or self.completion_tokens > 0):
            self.total_tokens = self.prompt_tokens + self.completion_tokens


@dataclass
class NormalizedResponse:
    """
    Standard response format from any LLM provider.
    
    This ensures that orquestrators and agents don't depend on provider-specific
    response formats. All providers normalize to this schema.
    """
    
    text: str
    """The main response text from the LLM."""
    
    model: str
    """Model identifier (e.g., 'deepseek-chat', 'gemini-pro', 'kimi-standard')."""
    
    provider: ProviderType
    """The provider type (DeepSeek, Gemini, Kimi, etc.)."""
    
    latency_ms: float
    """Response time in milliseconds."""
    
    usage: UsageMetrics
    """Token usage metrics."""
    
    task: TaskType
    """Task type this response was generated for."""
    
    success: bool = True
    """Whether the request succeeded."""
    
    error: Optional[str] = None
    """Error message if request failed."""
    
    metadata: Dict[str, Any] = None
    """Provider-specific metadata (finish_reason, safety_ratings, etc.)."""
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        data = asdict(self)
        data['provider'] = self.provider.value
        data['usage'] = asdict(self.usage)
        return data


@dataclass
class TaskContext:
    """Metadata about the task being executed."""
    
    task_type: TaskType
    """Type of task (voting, arbitration, planning, etc.)."""
    
    role: Optional[str] = None
    """Specialized role for this task (e.g., 'literal_verifier', 'arbiter')."""
    
    agent_index: Optional[int] = None
    """Index of this agent (for multi-agent scenarios)."""
    
    claim: Optional[str] = None
    """The claim being fact-checked (if applicable)."""
    
    metadata: Dict[str, Any] = None
    """Additional contextual metadata."""
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class LLMProvider(ABC):
    """
    Abstract base class for LLM providers.
    
    All concrete implementations must:
    1. Accept messages and invoke the LLM
    2. Normalize responses to NormalizedResponse
    3. Handle errors gracefully
    4. Track usage metrics
    5. Measure latency
    """
    
    def __init__(self, model: str, provider: ProviderType):
        self.model = model
        self.provider = provider
    
    @abstractmethod
    def invoke(
        self,
        messages: List[Dict[str, str]],
        task: TaskContext,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> NormalizedResponse:
        """
        Invoke the LLM with messages.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            task: TaskContext with metadata about the task
            temperature: Sampling temperature (0.0-2.0)
            top_p: Nucleus sampling parameter
            max_tokens: Maximum tokens in response
            **kwargs: Provider-specific parameters
            
        Returns:
            NormalizedResponse with unified format
        """
        pass
    
    @abstractmethod
    def invoke_system_user(
        self,
        system_prompt: str,
        user_prompt: str,
        task: TaskContext,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> NormalizedResponse:
        """
        Convenience method: invoke with system and user prompts.
        
        Args:
            system_prompt: System prompt
            user_prompt: User message
            task: TaskContext with metadata
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            max_tokens: Maximum tokens
            **kwargs: Provider-specific parameters
            
        Returns:
            NormalizedResponse
        """
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        return self.invoke(messages, task, temperature, top_p, max_tokens, **kwargs)
    
    @staticmethod
    def _measure_latency(func):
        """Decorator to measure latency of function execution."""
        def wrapper(*args, **kwargs):
            start = time.time()
            result = func(*args, **kwargs)
            latency_ms = (time.time() - start) * 1000
            return result, latency_ms
        return wrapper


class LLMProviderFactory(ABC):
    """Factory for creating LLM provider instances."""
    
    @staticmethod
    @abstractmethod
    def create(
        model: str,
        provider_config: Dict[str, Any]
    ) -> LLMProvider:
        """
        Create a provider instance.
        
        Args:
            model: Model identifier
            provider_config: Configuration dict for the provider
            
        Returns:
            LLMProvider instance
        """
        pass
