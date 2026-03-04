import os
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Global application configuration loaded from environment variables.
    """

    # API Keys
    openai_api_key: str = ""
    anthropic_api_key: str = ""

    # Storage paths
    chroma_persist_dir: str = "./storage/chroma"
    sqlite_db_path: str = "./storage/metadata.db"

    # Limits
    max_upload_size_mb: int = 10
    default_top_k: int = 5

    # Router settings
    router_large_input_threshold: int = 8000

    # Logging
    log_level: str = "INFO"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8"
    )


settings = Settings()


# Ensure storage directories exist
os.makedirs(os.path.dirname(settings.sqlite_db_path), exist_ok=True)
os.makedirs(settings.chroma_persist_dir, exist_ok=True)