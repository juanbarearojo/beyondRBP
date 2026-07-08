"""
LLM Router: Task-Centric LLM Routing Architecture

This module implements an intelligent router that:
1. Loads task-to-model mappings from configuration (YAML/JSON/env)
2. Supports single-model and multi-model modes
3. Routes requests to appropriate LLM providers
4. Handles fallbacks when providers fail
5. Maintains statistics on provider performance
"""

from typing import Dict, Any, List, Optional, Callable
from pathlib import Path
import json
import os
from enum import Enum
import logging

import yaml

from src.llm_provider import (
    LLMProvider,
    NormalizedResponse,
    TaskContext,
    TaskType,
    ProviderType
)
from src.adapters.deepseek import DeepSeekProvider, DeepSeekProviderFactory
from src.adapters.gemini import GeminiProvider, GeminiProviderFactory
from src.adapters.kimi import KimiProvider, KimiProviderFactory


logger = logging.getLogger(__name__)


class RoutingMode(Enum):
    """LLM routing modes."""
    SINGLE_MODEL = "single_model"
    MULTI_MODEL = "multi_model"


class LLMRouter:
    """
    Intelligent router for task-centric LLM selection.
    
    Features:
    - Single-model mode: all tasks use one model (easy switching)
    - Multi-model mode: different tasks use different models (optimized)
    - Configuration-driven (YAML/JSON/env)
    - Provider abstraction (DeepSeek, Gemini, Kimi, etc.)
    - Graceful degradation with fallbacks
    - Performance tracking per provider
    """
    
    def __init__(
        self,
        config_path: Optional[str] = None,
        config_dict: Optional[Dict[str, Any]] = None,
        default_model: str = "deepseek-chat",
        default_provider: str = "deepseek"
    ):
        """
        Initialize LLM Router.
        
        Args:
            config_path: Path to YAML/JSON config file
            config_dict: Configuration dict (takes precedence over config_path)
            default_model: Default model if config not provided
            default_provider: Default provider if config not provided
        """
        self.default_model = default_model
        self.default_provider = default_provider
        
        # Load configuration
        self.config = self._load_config(config_path, config_dict)
        
        # Determine routing mode
        self.mode = RoutingMode(
            self.config.get("mode", "single_model")
        )
        
        # Initialize providers
        self.providers: Dict[str, Dict[str, LLMProvider]] = {}
        self._init_providers()
        
        # Statistics
        self.call_stats: Dict[str, int] = {}
    
    @staticmethod
    def _load_config(
        config_path: Optional[str],
        config_dict: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Load configuration from file or dict."""
        # Priority: config_dict > config_path > defaults
        if config_dict is not None:
            return config_dict
        
        if config_path is not None:
            config_path = Path(config_path)
            if not config_path.exists():
                logger.warning(f"Config file not found: {config_path}, using defaults")
                return {}
            
            if config_path.suffix.lower() in ['.yaml', '.yml']:
                with open(config_path, 'r', encoding='utf-8') as f:
                    return yaml.safe_load(f) or {}
            elif config_path.suffix.lower() == '.json':
                with open(config_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
        
        return {}
    
    def _init_providers(self):
        """Initialize LLM providers from config."""
        providers_config = self.config.get("providers", {})
        
        for provider_name, provider_config in providers_config.items():
            if provider_name not in self.providers:
                self.providers[provider_name] = {}
            
            for model_name, model_config in provider_config.items():
                try:
                    provider = self._create_provider(
                        provider_name,
                        model_name,
                        model_config
                    )
                    
                    if provider is not None:
                        self.providers[provider_name][model_name] = provider
                        logger.info(f"Initialized {provider_name}/{model_name}")
                
                except Exception as e:
                    logger.error(f"Failed to init {provider_name}/{model_name}: {e}")
    
    @staticmethod
    def _create_provider(
        provider_name: str,
        model_name: str,
        model_config: Dict[str, Any]
    ) -> Optional[LLMProvider]:
        """Create a provider instance."""
        try:
            if provider_name.lower() == "deepseek":
                return DeepSeekProviderFactory.create(model_name, model_config)
            elif provider_name.lower() == "gemini":
                return GeminiProviderFactory.create(model_name, model_config)
            elif provider_name.lower() == "kimi":
                return KimiProviderFactory.create(model_name, model_config)
            else:
                logger.warning(f"Unknown provider: {provider_name}")
                return None
        
        except Exception as e:
            logger.error(f"Error creating {provider_name}/{model_name}: {e}")
            return None
    
    def get_provider_for_task(self, task: TaskContext) -> LLMProvider:
        """
        Get the appropriate LLM provider for a task.
        
        Args:
            task: TaskContext with task_type and role
            
        Returns:
            LLMProvider instance
            
        Raises:
            ValueError: If no suitable provider found
        """
        if self.mode == RoutingMode.SINGLE_MODEL:
            return self._get_single_model_provider()
        else:
            return self._get_multi_model_provider(task)
    
    def _get_single_model_provider(self) -> LLMProvider:
        """Get provider for single-model mode (all tasks use same model)."""
        single_config = self.config.get("single_model", {})
        provider_name = single_config.get("provider", self.default_provider)
        model_name = single_config.get("model", self.default_model)
        
        if provider_name in self.providers and model_name in self.providers[provider_name]:
            return self.providers[provider_name][model_name]
        
        # Fallback: create on-the-fly
        return self._create_default_provider()
    
    def _get_multi_model_provider(self, task: TaskContext) -> LLMProvider:
        """Get provider for multi-model mode (task-specific routing)."""
        task_mappings = self.config.get("tasks", {})
        task_config = task_mappings.get(task.task_type.value, None)
        
        if task_config is None:
            # Fallback to default for unknown task types
            logger.warning(f"No mapping for task {task.task_type}, using default")
            return self._get_single_model_provider()
        
        provider_name = task_config.get("provider", self.default_provider)
        model_name = task_config.get("model", self.default_model)
        
        if provider_name in self.providers and model_name in self.providers[provider_name]:
            return self.providers[provider_name][model_name]
        
        # Fallback
        logger.warning(f"Provider {provider_name}/{model_name} not found, using default")
        return self._create_default_provider()
    
    def _create_default_provider(self) -> LLMProvider:
        """Create default provider on-the-fly."""
        if self.default_provider == "deepseek":
            return DeepSeekProvider(model=self.default_model)
        elif self.default_provider == "gemini":
            return GeminiProvider(model=self.default_model)
        elif self.default_provider == "kimi":
            return KimiProvider(model=self.default_model)
        else:
            raise ValueError(f"Unknown default provider: {self.default_provider}")
    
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
        Route and invoke LLM for a task.
        
        Args:
            messages: Message list with 'role' and 'content'
            task: TaskContext with metadata
            temperature: Sampling temperature
            top_p: Nucleus sampling
            max_tokens: Max tokens in response
            **kwargs: Provider-specific parameters
            
        Returns:
            NormalizedResponse from selected provider
        """
        provider = self.get_provider_for_task(task)
        
        # Track statistics
        provider_key = f"{provider.provider.value}/{provider.model}"
        self.call_stats[provider_key] = self.call_stats.get(provider_key, 0) + 1
        
        return provider.invoke(
            messages=messages,
            task=task,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            **kwargs
        )
    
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
            task: TaskContext
            temperature: Sampling temperature
            top_p: Nucleus sampling
            max_tokens: Max tokens
            **kwargs: Provider-specific parameters
            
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
            **kwargs
        )
    
    def get_stats(self) -> Dict[str, Any]:
        """Get routing statistics."""
        return {
            "mode": self.mode.value,
            "call_stats": self.call_stats,
            "total_calls": sum(self.call_stats.values()),
            "available_providers": list(self.providers.keys()),
            "models_per_provider": {
                provider: list(models.keys())
                for provider, models in self.providers.items()
            }
        }
    
    def print_config(self):
        """Print current configuration."""
        print("\n" + "=" * 80)
        print("LLM ROUTER CONFIGURATION")
        print("=" * 80)
        print(f"\nMode: {self.mode.value}")
        
        if self.mode == RoutingMode.SINGLE_MODEL:
            single = self.config.get("single_model", {})
            print(f"  Provider: {single.get('provider', self.default_provider)}")
            print(f"  Model: {single.get('model', self.default_model)}")
        else:
            print("\nTask-to-Model Mappings:")
            for task, config in self.config.get("tasks", {}).items():
                print(f"  {task:25s} -> {config['provider']:12s} / {config['model']}")
        
        print("\n" + "=" * 80 + "\n")
