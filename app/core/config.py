import json
from functools import lru_cache
from urllib.parse import quote, urlparse

from pydantic import AnyUrl, Field, TypeAdapter, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables.

    Attributes:
        project_name: Human-readable application name.
        frontend_urls_raw: Raw frontend origins for CORS configuration.
        auth_issuer: Native authentication issuer URL.
        auth_audience: Expected native JWT audience claim.
        auth_jwks_url: Native authentication JWKS endpoint.
        arcadedb_uri: ArcadeDB connection URI. Its scheme selects Bolt or HTTP.
        arcadedb_database: ArcadeDB database name.
        arcadedb_http_url: Optional HTTP base URL override for Bolt deployments.
        arcadedb_username: ArcadeDB username.
        arcadedb_password: ArcadeDB password.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    project_name: str = Field(
        default="backend-sre",
        validation_alias="PROJECT_NAME",
    )
    frontend_urls_raw: str = Field(validation_alias="FRONTEND_URLS")
    auth_issuer: str = Field(default="", validation_alias="AUTH_ISSUER")
    auth_audience: str = Field(default="mysre-api", validation_alias="AUTH_AUDIENCE")
    auth_jwks_url: str = Field(default="", validation_alias="AUTH_JWKS_URL")
    auth_algorithm: str = Field(default="RS256", validation_alias="AUTH_ALGORITHM")
    postgres_host: str = Field(default="", validation_alias="TARGET_POSTGRES_HOST")
    postgres_port: int = Field(default=5432, validation_alias="TARGET_POSTGRES_PORT")
    postgres_database: str = Field(default="", validation_alias="TARGET_POSTGRES_DATABASE")
    postgres_user: str = Field(default="", validation_alias="TARGET_POSTGRES_USER")
    postgres_password: str = Field(default="", validation_alias="TARGET_POSTGRES_PASSWORD")
    postgres_sslmode: str = Field(default="require", validation_alias="TARGET_POSTGRES_SSLMODE")
    arcadedb_uri: str = Field(validation_alias="ARCADEDB_URI")
    arcadedb_database: str = Field(default="mysre", validation_alias="ARCADEDB_DATABASE")
    arcadedb_http_url: str = Field(default="", validation_alias="ARCADEDB_HTTP_URL")
    arcadedb_username: str = Field(validation_alias="ARCADEDB_USERNAME")
    arcadedb_password: str = Field(validation_alias="ARCADEDB_PASSWORD")
    arcadedb_connect_timeout_seconds: float = Field(
        default=10.0,
        validation_alias="ARCADEDB_CONNECT_TIMEOUT_SECONDS",
    )
    arcadedb_request_timeout_seconds: float = Field(
        default=30.0,
        validation_alias="ARCADEDB_REQUEST_TIMEOUT_SECONDS",
    )
    arcadedb_max_read_retries: int = Field(
        default=1,
        validation_alias="ARCADEDB_MAX_READ_RETRIES",
    )
    dashscope_llm_keys_raw: str = Field(default="", validation_alias="DASHSCOPE_LLM_KEYS")
    dashscope_embedding_keys_raw: str = Field(default="", validation_alias="DASHSCOPE_EMBEDDING_KEYS")
    openai_embedding_keys_raw: str = Field(
        default="",
        validation_alias="OPENAI_EMBEDDING_KEYS",
    )
    openai_llm_keys_raw: str = Field(
        default="",
        validation_alias="OPENAI_LLM_KEYS",
    )
    tukeria_llm_keys_raw: str = Field(
        default="",
        validation_alias="TUKERIA_LLM_KEYS",
    )
    project_status: str = Field(
        default="development",
        validation_alias="PROJECT_STATUS",
    )
    file_max_pdf_bytes: int = Field(default=50 * 1024 * 1024, validation_alias="FILE_MAX_PDF_BYTES")
    file_max_screenshot_bytes: int = Field(default=10 * 1024 * 1024, validation_alias="FILE_MAX_SCREENSHOT_BYTES")
    file_max_assignment_bytes: int = Field(default=100 * 1024 * 1024, validation_alias="FILE_MAX_ASSIGNMENT_BYTES")

    @model_validator(mode="after")
    def validate_arcadedb_transport(self) -> "Settings":
        """Validate transport configuration before any database client starts."""
        parsed = urlparse(self.arcadedb_uri.strip())
        if parsed.scheme.lower() not in {"bolt", "bolt+s", "bolt+ssc", "http", "https"}:
            raise ValueError(
                "ARCADEDB_URI must use bolt://, bolt+s://, bolt+ssc://, http://, or https://"
            )
        if not parsed.hostname:
            raise ValueError("ARCADEDB_URI must include an ArcadeDB host")
        if not self.arcadedb_database.strip():
            raise ValueError("ARCADEDB_DATABASE must not be empty")
        if self.arcadedb_http_url:
            http_parsed = urlparse(self.arcadedb_http_url.strip())
            if http_parsed.scheme.lower() not in {"http", "https"} or not http_parsed.hostname:
                raise ValueError("ARCADEDB_HTTP_URL must be a valid http:// or https:// URL")
        if self.arcadedb_connect_timeout_seconds <= 0:
            raise ValueError("ARCADEDB_CONNECT_TIMEOUT_SECONDS must be positive")
        if self.arcadedb_request_timeout_seconds <= 0:
            raise ValueError("ARCADEDB_REQUEST_TIMEOUT_SECONDS must be positive")
        if self.arcadedb_max_read_retries < 0:
            raise ValueError("ARCADEDB_MAX_READ_RETRIES must not be negative")
        return self

    @property
    def arcadedb_transport(self) -> str:
        """Return the selected transport without exposing credentials."""
        scheme = urlparse(self.arcadedb_uri.strip()).scheme.lower()
        return "bolt" if scheme.startswith("bolt") else "http"

    @property
    def arcadedb_http_base_url(self) -> str:
        """Return the HTTP base URL used by query, command, and transaction calls."""
        if self.arcadedb_transport == "http":
            return self.arcadedb_uri.rstrip("/")
        if self.arcadedb_http_url:
            return self.arcadedb_http_url.rstrip("/")
        parsed = urlparse(self.arcadedb_uri)
        return f"http://{parsed.hostname or '127.0.0.1'}:2480"

    @property
    def postgres_dsn(self) -> str:
        """Build a self-hosted PostgreSQL DSN without logging the password."""
        if not all((self.postgres_host, self.postgres_database, self.postgres_user, self.postgres_password)):
            raise ValueError("TARGET_POSTGRES_HOST/DATABASE/USER/PASSWORD are required")
        return (
            f"postgresql://{quote(self.postgres_user, safe='')}:{quote(self.postgres_password, safe='')}"
            f"@{self.postgres_host}:{self.postgres_port}/{quote(self.postgres_database, safe='')}"
            f"?sslmode={quote(self.postgres_sslmode, safe='')}"
        )

    @property
    def resolved_auth_jwks_url(self) -> str:
        """Return the configured JWKS URL or the issuer well-known endpoint."""
        if self.auth_jwks_url:
            return self.auth_jwks_url
        if self.auth_issuer:
            return f"{self.auth_issuer.rstrip('/')}/api/auth/jwks"
        return ""

    @staticmethod
    def _parse_frontend_urls(value: str) -> list[str]:
        """Parse frontend origins from JSON array, CSV, or single URL string.

        Args:
            value: Raw frontend URLs string.

        Returns:
            list[str]: Parsed list of URL strings.

        Raises:
            ValueError: When the JSON format is invalid.
        """
        stripped = value.strip()
        if stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    "FRONTEND_URLS must be a JSON array, CSV, or single URL."
                ) from exc
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
            raise ValueError("FRONTEND_URLS JSON value must be a list.")
        if "," in stripped:
            return [item.strip() for item in stripped.split(",") if item.strip()]
        return [stripped]

    @staticmethod
    def _parse_key_pool(value: str) -> tuple[str, ...]:
        """Normalize a comma-separated API key pool.

        Args:
            value: Raw comma-separated key string.

        Returns:
            tuple[str, ...]: Ordered non-empty keys.
        """
        return tuple(item.strip() for item in value.split(",") if item.strip())

    @property
    def frontend_urls(self) -> list[str]:
        """Return validated frontend origin URLs."""
        parsed = self._parse_frontend_urls(self.frontend_urls_raw)
        adapter = TypeAdapter(list[AnyUrl])
        return [str(url).rstrip("/") for url in adapter.validate_python(parsed)]

    @property
    def openai_embedding_keys(self) -> tuple[str, ...]:
        """Return normalized embedding keys from the target-state contract."""
        return self._parse_key_pool(self.openai_embedding_keys_raw)

    @property
    def openai_llm_keys(self) -> tuple[str, ...]:
        """Return normalized OpenAI LLM keys from the target-state contract."""
        return self._parse_key_pool(self.openai_llm_keys_raw)

    @property
    def dashscope_llm_keys(self) -> tuple[str, ...]:
        """Return normalized DashScope LLM keys from the target-state contract."""
        return self._parse_key_pool(self.dashscope_llm_keys_raw)

    @property
    def dashscope_embedding_keys(self) -> tuple[str, ...]:
        """Return normalized DashScope Embedding keys from the target-state contract."""
        return self._parse_key_pool(self.dashscope_embedding_keys_raw)

    @property
    def tukeria_llm_keys(self) -> tuple[str, ...]:
        """Return normalized Tukeria LLM keys from the target-state contract."""
        return self._parse_key_pool(self.tukeria_llm_keys_raw)



@lru_cache
def get_settings() -> Settings:
    """Return cached application settings.

    Returns:
        Settings: Settings instance loaded from environment variables.
    """
    return Settings()
