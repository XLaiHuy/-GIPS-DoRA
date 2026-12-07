"""Stage 2: Counterfactual Generation Engine & Model Router."""

from .aligner import AcademicCleaner, align_and_package_sentences, clean_llm_markdown, segment_sentences
from .engine import (
    BatchOrchestrator,
    CounterfactualEngine,
    make_checkpoint_key,
    validate_counterfactual_record,
)
from .prompts import (
    PROMPT_TEMPLATE_VERSION,
    SYSTEM_PROMPT_GENERATION,
    SYSTEM_PROMPT_POLISH,
    build_generation_prompt,
    build_polish_prompt,
    compute_prompt_hash,
)
from .providers import (
    AuthenticationError,
    BaseLLMProvider,
    BaseProvider,
    MockLLMProvider,
    OpenAICompatibleProvider,
    OpenAIProvider,
    OpenRouterProvider,
    WandbProvider,
)
from .router import MissingAPIKeyError, ModelDescriptor, ModelRouter, resolve_provider
from .skeleton import SemanticSkeletonExtractor

__all__ = [
    "CounterfactualEngine",
    "BatchOrchestrator",
    "ModelRouter",
    "ModelDescriptor",
    "resolve_provider",
    "MissingAPIKeyError",
    "make_checkpoint_key",
    "validate_counterfactual_record",
    "BaseProvider",
    "BaseLLMProvider",
    "MockLLMProvider",
    "WandbProvider",
    "OpenAIProvider",
    "OpenRouterProvider",
    "OpenAICompatibleProvider",
    "AuthenticationError",
    "SemanticSkeletonExtractor",
    "AcademicCleaner",
    "clean_llm_markdown",
    "segment_sentences",
    "align_and_package_sentences",
    "build_polish_prompt",
    "build_generation_prompt",
    "compute_prompt_hash",
    "PROMPT_TEMPLATE_VERSION",
    "SYSTEM_PROMPT_POLISH",
    "SYSTEM_PROMPT_GENERATION",
]
