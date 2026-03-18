"""LLM client module for AWS Bedrock with retry, timeout, and fallback."""

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional

from botocore.config import Config as BotocoreConfig
from langchain_aws import ChatBedrock
from langchain_core.messages import HumanMessage, SystemMessage

from src.config import config

logger = logging.getLogger(__name__)

# Returned when all retries are exhausted — same shape as a real response
SERVICE_UNAVAILABLE_RESPONSE: Dict[str, Any] = {
    "content": (
        "Service Unavailable. The Benefits Assistant is temporarily unreachable. "
        "Please try again later."
    ),
    "service_unavailable": True,
}


@dataclass
class RetryConfig:
    """Retry settings — mirrors skynet_one RetryConfig dataclass."""
    max_attempts: int = 3
    initial_delay: float = 1.0   # seconds
    max_delay: float = 4.0       # seconds
    exponential_base: float = 2.0


class LLMClient(ABC):
    """Abstract LLM client — swap Bedrock for OpenAI or Ollama without touching the orchestrator."""

    @abstractmethod
    def chat(self, system_prompt: str, user_message: str) -> Dict[str, Any]:
        """
        Send a chat request to the LLM.

        Returns a dict with:
            content (str): The model's reply.
            service_unavailable (bool): True if the fallback was returned.
        """
        ...


class BedrockClient(LLMClient):
    """
    Concrete LLM client backed by AWS Bedrock (Claude 3 Haiku).

    - 10s read/connect timeout via botocore Config
    - 3 retries with exponential backoff (1s → 2s → 4s)
    - Returns SERVICE_UNAVAILABLE_RESPONSE if all attempts fail
    """

    def __init__(self, retry_config: Optional[RetryConfig] = None):
        self.retry_config = retry_config or RetryConfig(
            max_attempts=config.llm_max_retries
        )

        # Apply timeout at the boto3 level; disable boto3's own retries
        # so tenacity / our loop is the single source of retry truth
        botocore_cfg = BotocoreConfig(
            read_timeout=int(config.llm_timeout),
            connect_timeout=int(config.llm_timeout),
            retries={"max_attempts": 0},
        )
        bedrock_runtime = config.get_boto_session().client(
            "bedrock-runtime", config=botocore_cfg
        )

        self._llm = ChatBedrock(
            client=bedrock_runtime,
            model_id=config.bedrock_model_id,
            model_kwargs={"temperature": 0.2, "max_tokens": 1024},
        )

    def chat(self, system_prompt: str, user_message: str) -> Dict[str, Any]:
        """
        Invoke Bedrock with retry + exponential backoff.

        Mirrors the _send_request loop in skynet_one/mcp_client.py.
        Falls back to SERVICE_UNAVAILABLE_RESPONSE after all attempts fail.
        """
        rc = self.retry_config
        delay = rc.initial_delay
        last_exc: Optional[Exception] = None

        for attempt in range(1, rc.max_attempts + 1):
            try:
                logger.info("LLM call attempt %d/%d", attempt, rc.max_attempts)
                response = self._llm.invoke([
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=user_message),
                ])
                content = (response.content or "").strip()
                logger.info("LLM call succeeded on attempt %d", attempt)
                return {"content": content, "service_unavailable": False}

            except Exception as exc:
                last_exc = exc
                logger.warning("LLM call failed (attempt %d): %s", attempt, exc)

                if attempt < rc.max_attempts:
                    wait = min(delay, rc.max_delay)
                    logger.debug("Retrying in %.1fs...", wait)
                    time.sleep(wait)
                    delay *= rc.exponential_base

        logger.error(
            "LLM unavailable after %d attempts. Last error: %s",
            rc.max_attempts,
            last_exc,
        )
        return SERVICE_UNAVAILABLE_RESPONSE


# ---------------------------------------------------------------------------
# Lazy singleton — mirrors skynet_one get_mcp_client()
# ---------------------------------------------------------------------------

_llm_client: Optional[LLMClient] = None


def get_llm_client() -> LLMClient:
    """Return the shared LLM client, creating it on first call."""
    global _llm_client
    if _llm_client is None:
        _llm_client = BedrockClient()
    return _llm_client
