"""
Core Integration: Adding LLMRouter Support While Maintaining Backward Compatibility

This module shows how to extend the existing src/core.py to support LLMRouter
without breaking existing code that uses DeepSeekClient directly.
"""

from typing import Optional, List, Dict, Any
import os
from src.llm_router import LLMRouter
from src.llm_provider import TaskContext, TaskType


class DeepSeekClientWithRouting:
    """
    Enhanced DeepSeekClient that supports both old and new interfaces.
    
    This is a drop-in replacement for the existing DeepSeekClient that:
    1. Maintains backward compatibility (existing code still works)
    2. Adds LLMRouter support for new code
    3. Can be configured via environment variables
    """
    
    def __init__(
        self,
        config_path: Optional[str] = None,
        use_router: bool = False,
        **kwargs
    ):
        """
        Initialize enhanced DeepSeekClient.
        
        Args:
            config_path: Path to LLM routing config
            use_router: Whether to use LLMRouter (default: False for backward compatibility)
            **kwargs: Arguments for underlying client
        """
        self.use_router = use_router or os.getenv("USE_LLM_ROUTER", "").lower() == "true"
        
        if self.use_router:
            # New mode: use LLMRouter
            self.router = LLMRouter(
                config_path=config_path or os.getenv("LLM_ROUTING_CONFIG")
            )
        else:
            # Old mode: use DeepSeekClient directly
            from src.core import DeepSeekClient
            self.client = DeepSeekClient(**kwargs)
            self.router = None
    
    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: Optional[int] = None,
        retries: int = 2,
        task_type: TaskType = TaskType.voting,
        role: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Call LLM and return text response.
        
        This method maintains backward compatibility while supporting routing.
        
        Args:
            system_prompt: System prompt
            user_prompt: User message
            temperature: Sampling temperature
            top_p: Nucleus sampling
            max_tokens: Max tokens
            retries: Retries on failure
            task_type: Task type for routing (NEW)
            role: Role for task context (NEW)
            **kwargs: Provider-specific parameters
            
        Returns:
            Response text (same as old DeepSeekClient)
        """
        
        if self.use_router:
            # NEW: Use LLMRouter
            task = TaskContext(
                task_type=task_type,
                role=role
            )
            
            response = self.router.invoke_system_user(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                task=task,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                retries=retries,
                **kwargs
            )
            
            if not response.success:
                raise Exception(f"LLM call failed: {response.error}")
            
            return response.text
        
        else:
            # OLD: Use DeepSeekClient directly
            return self.client.chat(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                retries=retries,
                **kwargs
            )
    
    def chat_with_metadata(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: Optional[int] = None,
        retries: int = 2,
        task_type: TaskType = TaskType.voting,
        role: Optional[str] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Call LLM and return response with metadata.
        
        This is a new method that returns full NormalizedResponse data.
        
        Args:
            system_prompt: System prompt
            user_prompt: User message
            temperature: Sampling temperature
            top_p: Nucleus sampling
            max_tokens: Max tokens
            retries: Retries on failure
            task_type: Task type for routing
            role: Role for task context
            **kwargs: Provider-specific parameters
            
        Returns:
            Dict with:
                - text: Response text
                - model: Model used
                - provider: Provider used
                - latency_ms: Response latency
                - success: Whether call succeeded
                - error: Error message if any
        """
        
        if not self.use_router:
            raise NotImplementedError(
                "chat_with_metadata requires use_router=True or USE_LLM_ROUTER=true env var"
            )
        
        task = TaskContext(
            task_type=task_type,
            role=role
        )
        
        response = self.router.invoke_system_user(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            task=task,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            retries=retries,
            **kwargs
        )
        
        return response.to_dict()


def patch_existing_strategies():
    """
    Utility function to patch existing strategy classes to use routing.
    
    This shows how to update existing strategy code to benefit from routing
    without rewriting the whole class.
    
    Example:
        # OLD strategy code
        class VotingStrategy:
            def __init__(self):
                self.client = DeepSeekClient()
        
        # After applying this patch:
        class VotingStrategy:
            def __init__(self, config_path="config/llm_routing_config.yaml"):
                self.client = DeepSeekClientWithRouting(
                    config_path=config_path,
                    use_router=True
                )
        
        # All existing code still works!
    """
    
    pass  # See examples/llm_routing_examples.py for usage


# ============================================================================
# Minimal Example: Using Enhanced Client
# ============================================================================

def example_enhanced_client():
    """Minimal example showing how to use the enhanced client."""
    
    # OLD WAY (still works):
    client = DeepSeekClientWithRouting(use_router=False)
    response = client.chat(
        system_prompt="You are a fact-checker",
        user_prompt="Check: Climate change is real"
    )
    print("OLD WAY:", response[:50], "...")
    
    # NEW WAY (with routing):
    client = DeepSeekClientWithRouting(
        config_path="config/llm_routing_single_model.yaml",
        use_router=True
    )
    response = client.chat(
        system_prompt="You are a fact-checker",
        user_prompt="Check: Climate change is real",
        task_type=TaskType.voting,
        role="literal_verifier"
    )
    print("NEW WAY:", response[:50], "...")
    
    # NEW WAY WITH METADATA:
    metadata = client.chat_with_metadata(
        system_prompt="You are a fact-checker",
        user_prompt="Check: Climate change is real",
        task_type=TaskType.voting
    )
    print(f"Model used: {metadata['model']}")
    print(f"Latency: {metadata['latency_ms']}ms")
    print(f"Provider: {metadata['provider']}")


# ============================================================================
# Strategy Integration Example
# ============================================================================

class IntegratedVotingStrategy:
    """
    Example showing how to update an existing strategy to use routing.
    
    This maintains backward compatibility while supporting the new router.
    """
    
    def __init__(
        self,
        config_path: Optional[str] = None,
        use_router: bool = False
    ):
        """
        Initialize strategy with optional routing support.
        
        Args:
            config_path: Path to LLM routing config
            use_router: Whether to use LLMRouter
        """
        self.client = DeepSeekClientWithRouting(
            config_path=config_path,
            use_router=use_router
        )
        self.use_router = use_router
    
    def predict(self, example: Dict[str, Any]) -> str:
        """Regular prediction (backward compatible)."""
        
        response = self.client.chat(
            system_prompt="You are a voting agent",
            user_prompt=f"Vote on: {example['claim']}"
        )
        
        return response
    
    def predict_with_metadata(self, example: Dict[str, Any]) -> Dict[str, Any]:
        """Prediction with metadata tracking (new feature)."""
        
        if not self.use_router:
            raise NotImplementedError("Enable use_router=True to use this method")
        
        metadata = self.client.chat_with_metadata(
            system_prompt="You are a voting agent",
            user_prompt=f"Vote on: {example['claim']}",
            task_type=TaskType.voting,
            role="voter"
        )
        
        return {
            "prediction": metadata["text"],
            "model": metadata["model"],
            "provider": metadata["provider"],
            "latency_ms": metadata["latency_ms"]
        }


if __name__ == "__main__":
    print("=" * 80)
    print("Core Integration Examples")
    print("=" * 80 + "\n")
    
    try:
        example_enhanced_client()
    except Exception as e:
        print(f"Error (expected without API key): {e}\n")
    
    print("\nIntegration example shows:")
    print("1. Backward compatibility (OLD code still works)")
    print("2. NEW routing features (with metadata)")
    print("3. Config-driven switching")
    print("4. Minimal code changes needed")
