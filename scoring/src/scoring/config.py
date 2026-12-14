"""Настройки всех процессов конвейера: env-переменные или .env."""

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    rabbit_url: str = "amqp://guest:guest@localhost:5672/"
    database_url: str = "postgresql+asyncpg://scoring:scoring@localhost:5435/scoring"

    queue_name: str = "tasks"
    queue_max_length: int = 100
    delivery_limit: int = 3

    prefetch_count: int = 4
    worker_threads: int = 4
    inference_delay_s: float = 0.2
    graceful_timeout_s: float = 30.0

    backoff_min_s: float = 0.01
    backoff_max_s: float = 1.0
    replays: Path = Path("../mlflow/data/league/replays")

    mlflow_tracking_uri: str = "http://localhost:5000"
    model_name: str = "kaggriculture-winprob"
    model_alias: str = "champion"

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # Те же переменные читает OpenTelemetry SDK, здесь они нужны логам и самой настройке SDK
    otel_service_name: str = "scoring"
    otel_sdk_disabled: bool = False

    # Агент: модель и адреса сервисов, которые он опрашивает. По умолчанию порты на хосте,
    # в контейнере агента compose подставляет имена сервисов в сети scoring_default
    # Учебный шлюз совместим с OpenAI API; ключ только в .env
    llm_base_url: str = "https://ftii.llm.actcognitive.org/v1"
    llm_model: str = "bonsai2-27b"
    llm_api_key: str = ""
    # Рассуждения шлюза: точнее на цепочках из нескольких инструментов, но ответ дольше
    llm_thinking: bool = False
    prometheus_url: str = "http://localhost:9090"
    loki_url: str = "http://localhost:3100"
    tempo_url: str = "http://localhost:3200"
    grafana_url: str = "http://localhost:3000"
    grafana_admin_password: str = "admin"  # noqa: S105 пароль стенда, как в compose
    rabbit_management_url: str = "http://localhost:15672"
    compose_project: str = "scoring"
    compose_dir: Path = Path(".")


def get_settings() -> Settings:
    return Settings()
