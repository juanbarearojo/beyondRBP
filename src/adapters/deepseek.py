"""
DeepSeek LLM Provider Adapter

Wraps DeepSeekClient to conform to LLMProvider interface.
Handles normalization of DeepSeek responses to standard format.
"""

from typing import Dict, Any, List, Optional
import time
import json

from src.llm_provider import (
    LLMProvider,
    NormalizedResponse,
    TaskContext,
    ProviderType,
    UsageMetrics,
    LLMProviderFactory
)
from src.core import DeepSeekClient, extract_json


class DeepSeekProvider(LLMProvider):
    """
    DeepSeek provider adapter.
    
    Wraps the existing DeepSeekClient to provide the unified LLMProvider interface.
    """
    
    def __init__(
        self,
        model: str = "deepseek-chat",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize DeepSeek provider.
        
        Args:
            model: Model identifier (default: 'deepseek-chat')
            api_key: DeepSeek API key (uses env var if not provided)
            base_url: DeepSeek API base URL
            **kwargs: Additional arguments for DeepSeekClient
        """
        super().__init__(model, ProviderType.DEEPSEEK)
        self.client = DeepSeekClient(
            model=model,
            api_key=api_key,
            base_url=base_url,
            **kwargs
        )
    
    def invoke(
        self,
        messages: List[Dict[str, str]],
        task: TaskContext,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: Optional[int] = None,
        retries: int = 2,
        **kwargs
    ) -> NormalizedResponse:
        """
        Invoke DeepSeek with messages.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            task: TaskContext with metadata
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            max_tokens: Maximum tokens in response
            retries: Number of retries on failure
            **kwargs: Additional provider-specific parameters
            
        Returns:
            NormalizedResponse with DeepSeek response normalized
        """
        start_time = time.time()
        
        try:
            # Extract system and user prompts from messages
            system_prompt = None
            user_prompt = None
            
            for msg in messages:
                if msg.get("role") == "system":
                    system_prompt = msg.get("content", "")
                elif msg.get("role") == "user":
                    user_prompt = msg.get("content", "")
            
            if system_prompt is None or user_prompt is None:
                raise ValueError("Messages must include system and user prompts")
            
            # Call DeepSeekClient
            response_text = self.client.chat(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                retries=retries,
                **kwargs
            )
            
            latency_ms = (time.time() - start_time) * 1000
            
            # Extract usage metrics from response if available
            usage = UsageMetrics()
            # Note: DeepSeekClient doesn't return usage metrics explicitly
            # This would need to be enhanced in core.py to include them
            
            return NormalizedResponse(
                text=response_text,
                model=self.model,
                provider=ProviderType.DEEPSEEK,
                latency_ms=latency_ms,
                usage=usage,
                task=task.task_type,
                success=True,
                metadata={
                    "role": task.role,
                    "agent_index": task.agent_index,
                }
            )
        
        except Exception as e:
            latency_ms = (time.time() - start_time) * 1000
            return NormalizedResponse(
                text="",
                model=self.model,
                provider=ProviderType.DEEPSEEK,
                latency_ms=latency_ms,
                usage=UsageMetrics(),
                task=task.task_type,
                success=False,
                error=str(e),
                metadata={"exception_type": type(e).__name__}
            )
    
    def invoke_system_user(
        self,
        system_prompt: str,
        user_prompt: str,
        task: TaskContext,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: Optional[int] = None,
        retries: int = 2,
        **kwargs
    ) -> NormalizedResponse:
        """
        Invoke with system and user prompts.
        
        Args:
            system_prompt: System prompt
            user_prompt: User message
            task: TaskContext with metadata
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            max_tokens: Maximum tokens
            retries: Retries on failure
            **kwargs: Additional parameters
            
        Returns:
            NormalizedResponse
        """
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        return self.invoke(
            messages=messages,
            task=task,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            retries=retries,
            **kwargs
        )


class DeepSeekProviderFactory(LLMProviderFactory):
    """Factory for creating DeepSeek provider instances."""
    
    @staticmethod
    def create(
        model: str,
        provider_config: Dict[str, Any]
    ) -> DeepSeekProvider:
        """
        Create a DeepSeek provider instance.
        
        Args:
            model: Model identifier
            provider_config: Configuration dict with api_key, base_url, etc.
            
        Returns:
            DeepSeekProvider instance
        """
        return DeepSeekProvider(
            model=model,
            api_key=provider_config.get("api_key"),
            base_url=provider_config.get("base_url"),
            **provider_config.get("kwargs", {})
        )
