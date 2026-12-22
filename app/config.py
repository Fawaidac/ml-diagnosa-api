from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_env: str = "development"
    artifacts_dir: str = "artifacts"

    db_host: str = "127.0.0.1"
    db_port: int = 3306
    db_user: str = "root"
    db_password: str = ""
    db_name: str = "db_klaim"

    min_class_support: int = 5
    confidence_threshold: float = 0.65
    margin_threshold: float = 0.15
    top_k_references: int = 5

    llm_enabled: bool = True
    llm_timeout_seconds: float = 15.0
    llm_provider_order: str = "groq,cerebras,mistral,gemini,openrouter"

    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"

    cerebras_api_key: str = ""
    cerebras_model: str = "llama-3.3-70b"

    mistral_api_key: str = ""
    mistral_model: str = "mistral-small-latest"

    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    openrouter_api_key: str = ""
    openrouter_model: str = "openrouter/free"


settings = Settings()