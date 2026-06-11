"""
Embedder client creation module

Responsible for creating Embedder client instances based on configuration.
"""

from graphiti_core.embedder.client import EmbedderClient
from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
from openai import AsyncOpenAI

from config import EmbedderCompatConfig


def _openai_embedder_config(config: EmbedderCompatConfig) -> OpenAIEmbedderConfig:
    return OpenAIEmbedderConfig(
        api_key=config.api_key or "dummy",
        base_url=config.base_url,
        embedding_model=config.model,
    )


def create_openai_embedder_client(config: EmbedderCompatConfig) -> AsyncOpenAI:
    """Create the exact OpenAI-compatible client used by Graphiti embeddings."""
    return AsyncOpenAI(
        api_key=config.api_key or "dummy",
        base_url=config.base_url,
        timeout=35.0,
        max_retries=2,
    )


def create_embedder_client(config: EmbedderCompatConfig) -> EmbedderClient | None:
    """
    Create Embedder client based on configuration
    
    Args:
        config: Embedder configuration instance
        
    Returns:
        EmbedderClient instance, returns None if creation fails
    """
    # Support for local embedding models (no API key required).
    return OpenAIEmbedder(
        config=_openai_embedder_config(config),
        client=create_openai_embedder_client(config),
    )
