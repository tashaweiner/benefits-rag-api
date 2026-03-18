"""Configuration module for AWS Bedrock and ChromaDB settings."""

import os
from typing import Optional

import boto3
from botocore.exceptions import ClientError, NoCredentialsError
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()


class Config(BaseModel):
    """Configuration for Benefits Navigator.

    Manages AWS Bedrock for LLM access, sentence-transformers for embeddings,
    and ChromaDB for vector storage.
    """

    # AWS Bedrock
    aws_region: str = Field(
        default_factory=lambda: os.getenv("AWS_REGION", "us-east-1")
    )
    aws_profile: Optional[str] = Field(
        default_factory=lambda: os.getenv("AWS_PROFILE", "dev")
    )
    bedrock_model_id: str = Field(
        default_factory=lambda: os.getenv(
            "BEDROCK_MODEL_ID",
            "anthropic.claude-3-haiku-20240307-v1:0",
        )
    )

    # Embeddings
    embed_model: str = Field(
        default_factory=lambda: os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")
    )

    # Vector store
    chroma_path: str = Field(
        default_factory=lambda: os.getenv("CHROMA_PATH", "./chroma_db")
    )
    collection_name: str = Field(
        default_factory=lambda: os.getenv("COLLECTION_NAME", "benefits")
    )
    top_k: int = Field(
        default_factory=lambda: int(os.getenv("TOP_K", "3"))
    )

    # Chunking
    chunk_size_words: int = Field(
        default_factory=lambda: int(os.getenv("CHUNK_SIZE_WORDS", "300"))
    )
    chunk_overlap_words: int = Field(
        default_factory=lambda: int(os.getenv("CHUNK_OVERLAP_WORDS", "30"))
    )

    # LLM resilience
    llm_timeout: float = Field(
        default_factory=lambda: float(os.getenv("LLM_TIMEOUT", "10.0"))
    )
    llm_max_retries: int = Field(
        default_factory=lambda: int(os.getenv("LLM_MAX_RETRIES", "3"))
    )

    class Config:
        extra = "ignore"

    def get_boto_session(self) -> boto3.Session:
        """Create a boto3 session with the configured profile and region."""
        return boto3.Session(
            profile_name=self.aws_profile if self.aws_profile else None,
            region_name=self.aws_region,
        )

    def get_bedrock_client(self):
        """Get a bedrock-runtime client for LLM calls."""
        session = self.get_boto_session()
        return session.client("bedrock-runtime")

    def validate_bedrock(self) -> bool:
        """Check if AWS Bedrock credentials are valid."""
        try:
            client = self.get_bedrock_client()
            client.meta.region_name
            return True
        except (NoCredentialsError, ClientError) as e:
            print(f"AWS Bedrock validation failed: {e}")
            return False
        except Exception as e:
            print(f"Unexpected error validating Bedrock: {e}")
            return False


# Global config instance
config = Config()
