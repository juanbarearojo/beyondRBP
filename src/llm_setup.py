"""
Simplified LLM Provider Setup

Instead of complex YAML configs, use a single environment variable:
    export LLM_PROVIDER=deepseek    # or gemini, kimi
    export LLM_MODEL=deepseek-chat  # optional, auto-defaults

Then use:
    from src.llm_setup import get_llm_client
    client = get_llm_client()
"""

import os
from typing import Optional, Any
import logging
import json
import requests
from pathlib import Path

# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================

def configure_logging(log_file: str = "experiment.log", console_level: int = logging.INFO, file_level: int = logging.DEBUG):
    """
    Configure logging to:
    - Write detailed logs to file (DEBUG level)
    - Show only important info in console (INFO level)
    - Suppress verbose HTTP logs from httpx library
    
    Args:
        log_file: Path to log file
        console_level: Logging level for console output (default: INFO)
        file_level: Logging level for file output (default: DEBUG)
    """
    
    # Root logger configuration
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)  # Capture everything
    
    # Remove existing handlers to avoid duplicates
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
    
    # ─────────────────────────────────────────────────────────
    # File Handler: Capture ALL logs (DEBUG level)
    # ─────────────────────────────────────────────────────────
    file_handler = logging.FileHandler(log_file, mode='w', encoding='utf-8')
    file_handler.setLevel(file_level)
    file_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(file_formatter)
    root_logger.addHandler(file_handler)
    
    # ─────────────────────────────────────────────────────────
    # Console Handler: Show only important messages (INFO+ level)
    # ─────────────────────────────────────────────────────────
    console_handler = logging.StreamHandler()
    console_handler.setLevel(console_level)
    console_formatter = logging.Formatter(
        '%(message)s'  # Simplified format for console
    )
    console_handler.setFormatter(console_formatter)
    root_logger.addHandler(console_handler)
    
    # ─────────────────────────────────────────────────────────
    # Suppress verbose HTTP logs
    # ─────────────────────────────────────────────────────────
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("google").setLevel(logging.WARNING)
    
    return root_logger


# Setup logging
logger = logging.getLogger(__name__)


# Global counter for LLM calls
LLM_CALL_COUNT = 0

def increment_llm_call_count():
    """Increment the global LLM call counter."""
    global LLM_CALL_COUNT
    LLM_CALL_COUNT += 1

def get_llm_call_count() -> int:
    """Get the current LLM call count."""
    return LLM_CALL_COUNT


# Default models per provider
PROVIDER_MODELS = {
    "deepseek": "deepseek-chat",
    "gemini": "gemini-2.0-flash",
    "kimi": "kimi-k2.5",  # Explicitly use k2.5, not moonshot-v1 aliases
    "openai": "gpt-4o",
}

# Default API bases
PROVIDER_APIS = {
    "deepseek": "https://api.deepseek.com",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/models",
    "kimi": "https://api.moonshot.ai/v1",  # ← CRITICAL: Must be .ai not .cn
    "openai": "https://api.openai.com/v1",
}


# ============================================================================
# ADAPTER CLASSES - Normalize different provider APIs to unified interface
# ============================================================================

class KimiClientAdapter:
    """
    Adapter for Kimi/Moonshot K2.5 using direct HTTP calls.
    Uses HTTP requests directly to avoid SDK limitations with custom parameters.
    
    IMPORTANT: Kimi K2.5 configuration:
    - Model: kimi-k2.5 (explicit, no aliases)
    - Thinking: disabled for speed and compatibility
    - Max tokens: 1000 (fact-checking structured responses)
    - Uses direct HTTP calls to support all Moonshot-specific parameters
    """
    def __init__(self, api_key: str, model: str, base_url: str = "https://api.moonshot.ai/v1", temperature: float = 0.0):
        self.api_key = api_key.strip()
        self.model = model
        self.base_url = base_url
        self.endpoint = f"{base_url}/chat/completions"
        
        # Validate API key
        if not self.api_key:
            logger.error("ERROR: No API key provided!")
            raise ValueError("Kimi client initialization failed: missing API key")
        
        # Warn if not using k2.5
        if "k2.5" not in model.lower():
            logger.warning(f"⚠️  Model {model} is not kimi-k2.5 - consider using kimi-k2.5 for best results")
        
        logger.info(f"✓ Initialized KimiClientAdapter with model={model}")
        logger.info(f"  • API endpoint: {self.endpoint}")
        logger.info(f"  • Model: {model}")
        logger.info(f"  • Thinking mode: DISABLED (for deterministic, fast responses)")
        logger.info(f"  • Max tokens: 1000 (fact-checking structured responses)")
        logger.info(f"  • API key is set (length: {len(self.api_key)})")
    
    def chat(self, system_prompt: str, user_prompt: str, retries: int = 2) -> str:
        """
        Call Kimi API via direct HTTP request.
        
        Args:
            system_prompt: System message
            user_prompt: User message
            retries: Number of retries on failure
            
        Returns:
            String response from API
        """
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        
        # Build request payload with K2.5 specific parameters
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "thinking": {"type": "disabled"},  # Disable thinking for speed
            "max_tokens": 1000,  # Reasonable limit for fact-checking
        }
        
        for attempt in range(retries):
            try:
                increment_llm_call_count()
                logger.info(f"KimiClientAdapter.chat() call #{LLM_CALL_COUNT} (attempt {attempt+1}/{retries})")
                logger.debug(f"  System: {system_prompt[:100]}...")
                logger.debug(f"  User: {user_prompt[:100]}...")
                logger.debug(f"  Endpoint: {self.endpoint}")
                logger.debug(f"  Model: {self.model}")
                logger.debug(f"  Thinking: disabled")
                logger.debug(f"  Max tokens: 1000")
                
                # Make HTTP request
                response = requests.post(
                    self.endpoint,
                    headers=headers,
                    json=payload,
                    timeout=30,
                )
                
                # Check for HTTP errors
                if response.status_code == 401:
                    error_data = response.json() if response.text else {}
                    error_msg = error_data.get("error", {}).get("message", "Invalid Authentication")
                    logger.error(f"  ❌ 401 Authentication Error: {error_msg}")
                    logger.error(f"    Check: API key is valid and not expired")
                    logger.error(f"    Check: Endpoint is correct: {self.endpoint}")
                    raise ValueError(f"401 Unauthorized: {error_msg}")
                
                response.raise_for_status()
                
                # Parse response
                data = response.json()
                
                # Extract message content
                if "choices" in data and len(data["choices"]) > 0:
                    content = data["choices"][0].get("message", {}).get("content", "")
                    if content:
                        logger.info(f"  ✓ Response received: {len(content)} chars")
                        return content
                    else:
                        raise ValueError("Empty response content from API")
                else:
                    raise ValueError(f"Invalid response structure: {data}")
                
            except requests.exceptions.Timeout:
                logger.error(f"  Attempt {attempt+1} failed: Request timeout (30s)")
                if attempt == retries - 1:
                    raise
                    
            except requests.exceptions.RequestException as e:
                error_msg = str(e)
                logger.error(f"  Attempt {attempt+1} failed: {type(e).__name__}: {error_msg}")
                
                if "401" in error_msg or "Unauthorized" in error_msg:
                    logger.error("  → 401 Error: Check MOONSHOT_API_KEY")
                    logger.error(f"    Key length: {len(self.api_key)}")
                
                if attempt == retries - 1:
                    logger.error(f"  All {retries} retries exhausted for KimiClientAdapter.chat()")
                    raise
                    
            except Exception as e:
                error_msg = str(e)
                logger.error(f"  Attempt {attempt+1} failed: {type(e).__name__}: {error_msg}")
                
                if attempt == retries - 1:
                    logger.error(f"  All {retries} retries exhausted for KimiClientAdapter.chat()")
                    raise
        
        return ""


class GeminiClientAdapter:
    """
    Adapter that wraps Google Generative AI client.
    Provides a unified .chat() interface matching DeepSeekClient.
    """
    def __init__(self, genai_model, temperature: float = 0.0):
        self.model = genai_model
        self.temperature = temperature
        logger.info(f"Initialized GeminiClientAdapter with temperature={temperature}")
    
    def chat(self, system_prompt: str, user_prompt: str, retries: int = 2) -> str:
        """
        Call Gemini API with unified interface.
        
        Args:
            system_prompt: System message
            user_prompt: User message
            retries: Number of retries on failure
            
        Returns:
            String response from API
        """
        for attempt in range(retries):
            try:
                increment_llm_call_count()
                logger.info(f"GeminiClientAdapter.chat() call #{LLM_CALL_COUNT} (attempt {attempt+1}/{retries})")
                logger.debug(f"  System: {system_prompt[:100]}...")
                logger.debug(f"  User: {user_prompt[:100]}...")
                
                # Gemini uses different API - combine system and user into one message
                full_prompt = f"{system_prompt}\n\n{user_prompt}"
                response = self.model.generate_content(
                    full_prompt,
                    generation_config={
                        "temperature": self.temperature,
                    }
                )
                
                result = response.text
                logger.info(f"  Response received: {len(result)} chars")
                return result
                
            except Exception as e:
                logger.error(f"  Attempt {attempt+1} failed: {type(e).__name__}: {str(e)}")
                if attempt == retries - 1:
                    logger.error(f"  All {retries} retries exhausted for GeminiClientAdapter.chat()")
                    raise
        
        return ""


def get_llm_client(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    temperature: float = 0.0,
    **kwargs
) -> Any:
    """
    Get an LLM client instantly.
    
    Priority order:
    1. Function parameters
    2. Environment variables (LLM_PROVIDER, LLM_MODEL, etc.)
    3. Defaults from PROVIDER_MODELS
    
    Example:
        # Using env vars
        export LLM_PROVIDER=kimi
        export LLM_MODEL=moonshot-v1-128k
        export LLM_API_KEY=sk-...
        client = get_llm_client()
        
        # Override env vars with params
        client = get_llm_client(provider="gemini", api_key="AIza...")
        
        # One-liner:
        client = get_llm_client(provider="deepseek", model="deepseek-chat")
    """
    
    # Step 1: Determine provider (param > env > default)
    if provider is None:
        provider = os.getenv("LLM_PROVIDER", "deepseek").lower()
    provider = provider.lower()
    
    # Validate provider
    if provider not in PROVIDER_MODELS:
        raise ValueError(
            f"Unknown provider: {provider}\n"
            f"Supported: {', '.join(PROVIDER_MODELS.keys())}"
        )
    
    # Step 2: Determine model (param > env > default)
    if model is None:
        model = os.getenv("LLM_MODEL", PROVIDER_MODELS[provider])
    
    # Step 3: Determine API key (param > env > specific env var)
    if api_key is None:
        # Try generic LLM_API_KEY first, then provider-specific
        api_key = os.getenv("LLM_API_KEY") or os.getenv(f"{provider.upper()}_API_KEY")
        
        # Special case: Kimi/Moonshot can also be MOONSHOT_API_KEY
        if not api_key and provider == "kimi":
            api_key = os.getenv("MOONSHOT_API_KEY")
            if api_key:
                logger.info(f"✓ Found MOONSHOT_API_KEY from environment (length: {len(api_key)})")
        
        # Explicit validation: API key must exist and be non-empty
        if not api_key:
            raise ValueError(
                f"No API key for {provider}!\n"
                f"Set: export LLM_API_KEY=... or {provider.upper()}_API_KEY=...\n"
                f"For Kimi: export MOONSHOT_API_KEY=sk-..."
            )
        
        # Validate API key format and length
        api_key = api_key.strip()
        if len(api_key) < 10:
            raise ValueError(
                f"Invalid API key for {provider}: too short (length {len(api_key)})\n"
                f"Valid API keys are typically 48+ characters"
            )
        
        logger.info(f"✓ API key loaded for {provider} (length: {len(api_key)})")
    
    # Step 4: Determine API base (param > env > default)
    if api_base is None:
        api_base = os.getenv("LLM_API_BASE", PROVIDER_APIS.get(provider))
    
    # Step 5: Create and return appropriate client
    logger.info(f"Creating LLM client: provider={provider}, model={model}, temperature={temperature}")
    
    if provider == "deepseek":
        from src.core import DeepSeekClient
        client = DeepSeekClient(
            api_key=api_key,
            model=model,
            base_url=api_base,
            temperature=temperature,
            **kwargs
        )
        logger.info("DeepSeekClient created successfully")
        return client
    
    elif provider == "gemini":
        try:
            import google.generativeai as genai
        except ImportError:
            raise ImportError(
                "Google Generative AI not installed!\n"
                "Install with: pip install google-generativeai"
            )
        genai.configure(api_key=api_key)
        genai_model = genai.GenerativeModel(model)
        adapter = GeminiClientAdapter(genai_model, temperature=temperature)
        logger.info("Gemini client wrapped in GeminiClientAdapter successfully")
        return adapter
    
    elif provider == "kimi":
        # Validate API key before creating client
        if not api_key or len(api_key.strip()) == 0:
            raise ValueError(
                "MOONSHOT_API_KEY is empty or None!\n"
                "Make sure the environment variable is set: export MOONSHOT_API_KEY=sk-..."
            )
        
        logger.info(f"Creating Kimi K2.5 client with direct HTTP API:")
        logger.info(f"  • API endpoint: {api_base}/chat/completions")
        logger.info(f"  • Model: {model}")
        logger.info(f"  • API key length: {len(api_key.strip())}")
        logger.info(f"  • API key starts with: {api_key.strip()[:10]}...")
        
        adapter = KimiClientAdapter(
            api_key=api_key.strip(),
            model=model,
            base_url=api_base,
            temperature=temperature,
        )
        logger.info("✓ Kimi client initialized successfully (using direct HTTP calls)")
        return adapter
    
    elif provider == "openai":
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError(
                "OpenAI client not installed!\n"
                "Install with: pip install openai"
            )
        client = OpenAI(api_key=api_key)
        logger.info("OpenAI client created successfully")
        return client
    
    else:
        raise ValueError(f"Unsupported provider: {provider}")


def get_provider_info(provider: Optional[str] = None) -> dict:
    """Get info about a provider."""
    if provider is None:
        provider = os.getenv("LLM_PROVIDER", "deepseek").lower()
    provider = provider.lower()
    
    if provider not in PROVIDER_MODELS:
        raise ValueError(f"Unknown provider: {provider}")
    
    return {
        "provider": provider,
        "default_model": PROVIDER_MODELS[provider],
        "api_url": PROVIDER_APIS.get(provider),
        "supports": _get_provider_features(provider),
    }


def _get_provider_features(provider: str) -> dict:
    """Get feature matrix for each provider."""
    features = {
        "deepseek": {
            "max_tokens": 8000,
            "temperature": True,
            "top_p": True,
            "streaming": True,
            "vision": False,
            "function_calling": True,
        },
        "gemini": {
            "max_tokens": 32000,
            "temperature": True,
            "top_p": True,
            "streaming": True,
            "vision": True,
            "function_calling": True,
        },
        "kimi": {
            "max_tokens": 128000,
            "temperature": True,
            "top_p": True,
            "streaming": True,
            "vision": False,
            "function_calling": False,
        },
        "openai": {
            "max_tokens": 4096,
            "temperature": True,
            "top_p": True,
            "streaming": True,
            "vision": True,
            "function_calling": True,
        },
    }
    return features.get(provider, {})


def list_providers() -> dict:
    """List all available providers and their defaults."""
    return {
        provider: {
            "model": PROVIDER_MODELS[provider],
            "api": PROVIDER_APIS.get(provider),
        }
        for provider in PROVIDER_MODELS.keys()
    }


def print_setup_help():
    """Print setup instructions."""
    print("\n" + "=" * 70)
    print("LLM PROVIDER SETUP")
    print("=" * 70)
    print("\nQuick Start:")
    print("  export LLM_PROVIDER=deepseek  # or gemini, kimi, openai")
    print("  export LLM_API_KEY=sk-...")
    print("\nThen in Python:")
    print("  from src.llm_setup import get_llm_client")
    print("  client = get_llm_client()")
    print("\n" + "-" * 70)
    print("Available Providers:")
    print("-" * 70)
    for provider, model in PROVIDER_MODELS.items():
        api = PROVIDER_APIS.get(provider, "unknown")
        print(f"  • {provider:12} → {model:30} ({api})")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    print_setup_help()
    print("Available providers:")
    for p, m in list_providers().items():
        print(f"  {p}: {m}")
