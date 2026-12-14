"""Инструменты агента: чтение метрик, логов, трейсов, очереди и действия над стендом.

Схемы инструментов для модели лежат здесь же, рядом с реализацией. Каждый инструмент
возвращает короткую строку: модели нужен смысл, а не сырой ответ API.
Проверка без модели: `uv run python -c "from scoring import ops; print(ops.Ops().queue_status())"`
"""

import asyncio
import inspect
import json
import os
import subprocess
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
from openai.types.chat import ChatCompletionToolParam
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError

from scoring.config import Settings, get_settings
from scoring.db import TaskRow, make_engine, make_sessionmaker

# Больше модели не нужно, а длинный ответ каждый раз оплачивается во всей истории диалога
OUTPUT_LIMIT_CHARS = 6000
HTTP_TIMEOUT_S = 10
COMMAND_TIMEOUT_S = 180
RANGE_POINTS = 6
LAST_TASKS = 5
MAX_WORKERS = 4
MAX_LOAD = 20000
RESTARTABLE = ("api", "worker")
VHOST = "%2F"
GRAFANA_ADMIN_USER = "admin"
ERROR_BODY_CHARS = 500
NS_PER_S = 1_000_000_000
NS_PER_MS = 1_000_000
DLQ_SUFFIX = ".dlq"
# Брокер и база уже работают. Без --no-deps compose сверяет их хэш конфига и пересоздаёт
# контейнеры, если хэш отличается (например, их создала другая версия compose)
SOURCE_RUN = ("run", "--rm", "--no-deps")
# Агент в compose пишет только предупреждения, чтобы JSON-логи не мешали чату. Через env
# эта переменная попала бы в интерполяцию compose.yaml и в контейнеры, которые он создаёт
AGENT_ONLY_ENV = ("LOG_LEVEL",)

Runner = Callable[[Sequence[str], Path], str]


class OpsError(Exception):
    """Команда или API ответили ошибкой. Текст уходит модели как результат с is_error."""


# Что инструмент может бросить на живом стенде; остальное — ошибка в коде агента
ERRORS = (
    OpsError,
    httpx.HTTPError,
    SQLAlchemyError,
    OSError,
    subprocess.SubprocessError,
    ValueError,
    KeyError,
    TypeError,
)


def run_command(argv: Sequence[str], cwd: Path) -> str:
    env = {key: value for key, value in os.environ.items() if key not in AGENT_ONLY_ENV}
    # argv собирается из констант и проверенных чисел, оболочки нет
    done = subprocess.run(  # noqa: S603
        argv,
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=COMMAND_TIMEOUT_S,
        check=False,
    )
    if done.returncode != 0:
        raise OpsError(f"{' '.join(argv)} вернула {done.returncode}: {done.stderr.strip()}")
    return done.stdout


def compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def clip(text: str) -> str:
    if len(text) <= OUTPUT_LIMIT_CHARS:
        return text
    return f"{text[:OUTPUT_LIMIT_CHARS]}\n…[обрезано, всего {len(text)} символов]"


def number(value: str) -> float:
    return round(float(value), 4)


def sample(values: list[float], count: int) -> list[float]:
    """Равномерно прореженный ряд с первой и последней точкой."""
    if len(values) <= count:
        return values
    step = (len(values) - 1) / (count - 1)
    return [values[round(i * step)] for i in range(count)]


def check_range(name: str, value: int, low: int, high: int) -> None:
    # JSON от модели не обязан совпадать со схемой: 2.5 или "2" дошли бы до docker
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} должно быть от {low} до {high}, получено {value}")


def otel_attributes(attributes: list[dict[str, Any]]) -> dict[str, Any]:
    return {item["key"]: next(iter(item["value"].values()), None) for item in attributes}


def _tool(
    name: str, description: str, required: Sequence[str] = (), **props: Any
) -> ChatCompletionToolParam:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": props, "required": list(required)},
        },
    }


TOOLS: list[ChatCompletionToolParam] = [
    _tool(
        "query_metrics",
        "PromQL-запрос к Prometheus. range_minutes=0 — текущее значение, иначе ряд за "
        "последние N минут: несколько точек, min, max и последнее значение по каждой серии.",
        ["promql"],
        promql={"type": "string"},
        range_minutes={"type": "integer", "minimum": 0, "default": 0},
        step_s={"type": "integer", "minimum": 1, "default": 30},
    ),
    _tool(
        "list_metrics",
        "Имена метрик в Prometheus, содержащие подстроку match. Вызывай перед query_metrics, "
        "если не уверен в имени.",
        match={"type": "string", "default": ""},
    ),
    _tool(
        "query_logs",
        "LogQL-запрос к Loki за последние N минут, новые строки первыми. Лейблы потоков: "
        "service (scoring-api, scoring-worker, scoring-source, rabbitmq, ...), level, env. "
        'Пример: {service="scoring-worker", level="error"} |= "DLQ".',
        ["logql"],
        logql={"type": "string"},
        minutes={"type": "integer", "minimum": 1, "default": 15},
        limit={"type": "integer", "minimum": 1, "maximum": 500, "default": 50},
    ),
    _tool(
        "get_trace",
        "Трейс из Tempo по trace_id (32 hex-символа, есть в логах): спаны по времени начала "
        "с сервисом, длительностью, статусом и родителем.",
        ["trace_id"],
        trace_id={"type": "string"},
    ),
    _tool(
        "queue_status",
        "Очередь задач и её DLQ в RabbitMQ: сообщения, ready, unacked, consumers, скорости.",
    ),
    _tool("list_alerts", "Алерты Grafana в состоянии firing или pending."),
    _tool(
        "task_stats",
        "Задачи в Postgres: число по статусам, сколько завершено за N минут, средняя задержка "
        "от постановки в очередь до результата, последние задачи.",
        minutes={"type": "integer", "minimum": 1, "default": 15},
    ),
    _tool("container_stats", "CPU и память контейнеров проекта по docker stats."),
    _tool(
        "scale_workers",
        f"ДЕЙСТВИЕ. Запустить count реплик воркера (1..{MAX_WORKERS}).",
        ["count"],
        count={"type": "integer", "minimum": 1, "maximum": MAX_WORKERS},
    ),
    _tool(
        "run_load",
        f"ДЕЙСТВИЕ. Запустить источник в фоне: limit задач из реплеев (1..{MAX_LOAD}).",
        ["limit"],
        limit={"type": "integer", "minimum": 1, "maximum": MAX_LOAD},
    ),
    _tool(
        "send_poison",
        "ДЕЙСТВИЕ. Отправить заведомо некорректную задачу: после всех попыток она уйдёт в DLQ.",
    ),
    _tool("purge_dlq", "ДЕЙСТВИЕ. Удалить все сообщения из DLQ без возможности вернуть."),
    _tool(
        "restart_service",
        "ДЕЙСТВИЕ. Перезапустить контейнеры сервиса api или worker.",
        ["service"],
        service={"type": "string", "enum": list(RESTARTABLE)},
    ),
]
TOOL_NAMES = frozenset(tool["function"]["name"] for tool in TOOLS)
# Только после подтверждения пользователя
ACTIONS = frozenset({"scale_workers", "run_load", "send_poison", "purge_dlq", "restart_service"})


class Ops:
    def __init__(
        self,
        settings: Settings | None = None,
        http: httpx.Client | None = None,
        runner: Runner = run_command,
    ) -> None:
        self.settings = settings or get_settings()
        self.http = http or httpx.Client(timeout=HTTP_TIMEOUT_S)
        self.runner = runner
        rabbit = httpx.URL(self.settings.rabbit_url)
        self.rabbit_auth = (rabbit.username, rabbit.password)
        self.dlq_name = self.settings.queue_name + DLQ_SUFFIX

    def call(self, name: str, args: dict[str, Any]) -> str:
        if name not in TOOL_NAMES:
            raise ValueError(f"нет инструмента {name}")
        method = getattr(self, name)
        parameters = inspect.signature(method).parameters.values()
        if missing := [p.name for p in parameters if p.default is p.empty and p.name not in args]:
            raise ValueError(f"не хватает аргументов: {', '.join(missing)}")
        output: str = method(**args)
        return clip(output)

    def _request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        response = self.http.request(method, url, **kwargs)
        if response.is_error:
            raise OpsError(
                f"{url} ответил {response.status_code}: {response.text[:ERROR_BODY_CHARS]}"
            )
        return response

    def _get(self, url: str, **kwargs: Any) -> Any:
        return self._request("GET", url, **kwargs).json()

    def _compose(self, *args: str) -> str:
        argv = ["docker", "compose", "-p", self.settings.compose_project, *args]
        return self.runner(argv, self.settings.compose_dir)

    def query_metrics(self, promql: str, range_minutes: int = 0, step_s: int = 30) -> str:
        base = self.settings.prometheus_url
        if range_minutes == 0:
            body = self._get(f"{base}/api/v1/query", params={"query": promql})
            return compact(
                [
                    {"labels": item["metric"], "value": number(item["value"][1])}
                    for item in body["data"]["result"]
                ]
            )
        end = time.time()
        params = {"query": promql, "start": end - range_minutes * 60, "end": end, "step": step_s}
        body = self._get(f"{base}/api/v1/query_range", params=params)
        series = []
        for item in body["data"]["result"]:
            values = [number(value) for _, value in item["values"]]
            series.append(
                {
                    "labels": item["metric"],
                    "points": sample(values, RANGE_POINTS),
                    "min": min(values),
                    "max": max(values),
                    "last": values[-1],
                }
            )
        return compact(series)

    def list_metrics(self, match: str = "") -> str:
        body = self._get(f"{self.settings.prometheus_url}/api/v1/label/__name__/values")
        names = [name for name in body["data"] if match in name]
        return ", ".join(names) or f"Метрик с «{match}» нет"

    def query_logs(self, logql: str, minutes: int = 15, limit: int = 50) -> str:
        end = time.time_ns()
        params = {
            "query": logql,
            "start": end - minutes * 60 * NS_PER_S,
            "end": end,
            "limit": limit,
            "direction": "backward",
        }
        body = self._get(f"{self.settings.loki_url}/loki/api/v1/query_range", params=params)
        entries = [
            (int(ts), stream["stream"].get("service", "?"), line)
            for stream in body["data"]["result"]
            for ts, line in stream["values"]
        ]
        # Loki сортирует строки внутри потока, а не между потоками
        entries.sort(reverse=True)
        lines = [
            f"{datetime.fromtimestamp(ts / NS_PER_S, UTC):%H:%M:%S} {service} {line}"
            for ts, service, line in entries[:limit]
        ]
        return "\n".join(lines) or "Строк нет"

    def get_trace(self, trace_id: str) -> str:
        body = self._get(f"{self.settings.tempo_url}/api/traces/{trace_id}")
        spans: list[tuple[str | None, dict[str, Any]]] = []
        for batch in body.get("batches") or body.get("resourceSpans") or []:
            service = otel_attributes(batch["resource"]["attributes"]).get("service.name")
            for scope in batch.get("scopeSpans", []):
                spans.extend((service, span) for span in scope["spans"])
        names = {span["spanId"]: span["name"] for _, span in spans}
        spans.sort(key=lambda pair: int(pair[1]["startTimeUnixNano"]))
        rows = [
            {
                "service": service,
                "name": span["name"],
                "ms": round(
                    (int(span["endTimeUnixNano"]) - int(span["startTimeUnixNano"])) / NS_PER_MS,
                    2,
                ),
                "status": span.get("status", {}).get("code", "STATUS_CODE_UNSET"),
                "parent": names.get(span.get("parentSpanId", "")),
            }
            for service, span in spans
        ]
        return compact(rows) if rows else f"Трейс {trace_id} пуст"

    def queue_status(self) -> str:
        url = f"{self.settings.rabbit_management_url}/api/queues/{VHOST}"
        wanted = (self.settings.queue_name, self.dlq_name)
        queues = {}
        for queue in self._get(url, auth=self.rabbit_auth):
            if queue["name"] not in wanted:
                continue
            stats = queue.get("message_stats", {})
            queues[queue["name"]] = {
                "messages": queue.get("messages"),
                "ready": queue.get("messages_ready"),
                "unacked": queue.get("messages_unacknowledged"),
                "consumers": queue.get("consumers"),
                "publish_per_s": stats.get("publish_details", {}).get("rate"),
                "deliver_per_s": stats.get("deliver_get_details", {}).get("rate"),
            }
        return compact(queues) if queues else f"Очередей {', '.join(wanted)} нет"

    def list_alerts(self) -> str:
        url = f"{self.settings.grafana_url}/api/prometheus/grafana/api/v1/alerts"
        auth = (GRAFANA_ADMIN_USER, self.settings.grafana_admin_password)
        alerts = [
            {
                "name": alert["labels"].get("alertname"),
                "state": alert["state"],
                "since": alert.get("activeAt"),
                "labels": {
                    key: value
                    for key, value in alert["labels"].items()
                    if key not in ("alertname", "grafana_folder")
                },
                "summary": alert.get("annotations", {}).get("summary"),
            }
            for alert in self._get(url, auth=auth)["data"]["alerts"]
            if alert["state"] != "Normal"
        ]
        return compact(alerts) if alerts else "Активных алертов нет"

    def task_stats(self, minutes: int = 15) -> str:
        return compact(asyncio.run(self._task_stats(minutes)))

    async def _task_stats(self, minutes: int) -> dict[str, Any]:
        since = datetime.now(UTC) - timedelta(minutes=minutes)
        latency = func.extract("epoch", TaskRow.finished_at - TaskRow.enqueued_at)
        engine = make_engine(self.settings.database_url)
        try:
            async with make_sessionmaker(engine)() as session:
                by_status = await session.execute(
                    select(TaskRow.status, func.count()).group_by(TaskRow.status)
                )
                finished, mean_latency = (
                    await session.execute(
                        select(func.count(), func.avg(latency)).where(TaskRow.finished_at >= since)
                    )
                ).one()
                last = await session.scalars(
                    select(TaskRow).order_by(TaskRow.enqueued_at.desc()).limit(LAST_TASKS)
                )
                return {
                    "by_status": {str(status): count for status, count in by_status.all()},
                    f"finished_last_{minutes}m": finished,
                    "mean_latency_s": None if mean_latency is None else round(mean_latency, 3),
                    "last": [
                        {
                            "id": str(row.id),
                            "status": str(row.status),
                            "win_prob": row.win_prob,
                            "enqueued_at": row.enqueued_at.isoformat(timespec="seconds"),
                            "finished_at": row.finished_at
                            and row.finished_at.isoformat(timespec="seconds"),
                        }
                        for row in last
                    ],
                }
        finally:
            await engine.dispose()

    def container_stats(self) -> str:
        label = f"label=com.docker.compose.project={self.settings.compose_project}"
        cwd = self.settings.compose_dir
        names = self.runner(["docker", "ps", "--filter", label, "--format", "{{.Names}}"], cwd)
        if not names.split():
            return "Контейнеров проекта нет"
        stats = self.runner(
            ["docker", "stats", "--no-stream", "--format", "json", *names.split()], cwd
        )
        rows = [json.loads(line) for line in stats.splitlines() if line.strip()]
        return compact(
            [
                {
                    "name": row["Name"],
                    "cpu": row["CPUPerc"],
                    "mem": row["MemUsage"],
                    "mem_pct": row["MemPerc"],
                }
                for row in rows
            ]
        )

    def scale_workers(self, count: int) -> str:
        check_range("count", count, 1, MAX_WORKERS)
        self._compose(
            "up",
            "-d",
            "--no-deps",
            "--no-recreate",
            "--no-build",
            "--scale",
            f"worker={count}",
            "worker",
        )
        return f"Воркеров: {count}"

    def run_load(self, limit: int) -> str:
        check_range("limit", limit, 1, MAX_LOAD)
        container = self._compose(*SOURCE_RUN, "-d", "source", "--limit", str(limit)).strip()
        return f"Источник запущен на {limit} задач, контейнер {container}"

    def send_poison(self) -> str:
        self._compose(*SOURCE_RUN, "--entrypoint", "python", "source", "-m", "scoring.poison")
        return f"Poison-задача отправлена в {self.settings.queue_name}"

    def purge_dlq(self) -> str:
        url = f"{self.settings.rabbit_management_url}/api/queues/{VHOST}/{self.dlq_name}/contents"
        self._request("DELETE", url, auth=self.rabbit_auth)
        return f"{self.dlq_name} очищена"

    def restart_service(self, service: str) -> str:
        if service not in RESTARTABLE:
            raise ValueError(f"service должен быть одним из {', '.join(RESTARTABLE)}")
        self._compose("restart", service)
        return f"{service} перезапущен"
