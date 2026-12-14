"""Дежурный: чат с LLM, который отвечает по метрикам, логам и трейсам и управляет стендом.

Один агент с ручным циклом инструментов поверх OpenAI-совместимого шлюза. Действия
выполняются только после «y» в терминале.
Запуск: `uv run python -m scoring.agent [вопрос]` или `make agent`. Без вопроса открывается
чат с командами /image <путь>, /reset, /exit.
"""

import argparse
import base64
import json
import logging
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import openai
from openai.types.chat import (
    ChatCompletionContentPartImageParam,
    ChatCompletionContentPartParam,
    ChatCompletionMessageFunctionToolCall,
    ChatCompletionMessageParam,
    ChatCompletionToolMessageParam,
)
from opentelemetry import trace
from opentelemetry.trace import StatusCode

from scoring import ops
from scoring.config import Settings, get_settings
from scoring.logs import configure_logging
from scoring.telemetry import setup_telemetry, shutdown_telemetry

log = logging.getLogger("scoring.agent")
tracer = trace.get_tracer(__name__)

MAX_TOKENS = 4096
# Защита от зацикливания: обычный вопрос укладывается в 3-6 вызовов, а шлюз пропускает
# 20 запросов в минуту
MAX_TOOL_ITERATIONS = 8
# Шлюз пропускает 20 запросов в минуту; SDK сам повторяет 429 с паузой из Retry-After
MAX_RETRIES = 4
REQUEST_TIMEOUT_S = 120
THINKING = {"chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "medium"}}
IMAGE_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}
YES = ("y", "yes", "д", "да")
DECLINED = "Пользователь отказался, действие не выполнено"
FINAL_ANSWER = "Шаги кончились. Ответь по уже собранным данным, инструменты больше не вызывай."
REPEATED = (
    "Такой вызов уже был в этом ходе, результат не изменился. Ответь по уже собранным данным."
)

SYSTEM_PROMPT = """\
Ты дежурный инженер стенда скоринга. Конвейер: FastAPI api принимает задачу и кладёт её \
в quorum-очередь RabbitMQ `tasks` (длина ограничена, при переполнении api отвечает 503, \
источник получает отказ брокера и ждёт). Воркер на FastStream считает вероятность победы \
моделью из MLflow и пишет результат в Postgres. Задача, которую воркер не смог обработать \
DELIVERY_LIMIT + 1 раз, уходит в `tasks.dlq`. Источник (source) — пакетный процесс, \
публикует снимки из реплеев.

Наблюдаемость: метрики в Prometheus, логи в Loki (лейблы service и level со значениями \
debug, info, warning, error), трейсы в Tempo, \
алерты в Grafana. Полезные метрики: rabbitmq_detailed_queue_messages{queue=...}, \
rabbitmq_detailed_queue_messages_ready, rabbitmq_detailed_queue_consumers, \
scoring_queue_max_length, scoring_worker_tasks_total{result="ok|error|dlq"}, \
scoring_worker_tasks_in_progress, scoring_inference_duration_seconds_bucket, \
scoring_task_duration_seconds_bucket, scoring_source_published_total, \
scoring_source_rejects_total, http_server_request_duration_seconds_bucket{http_route=...}. \
Метрики приложения появляются только после трафика; если запрос пуст, проверь имена \
через list_metrics. Перцентили: histogram_quantile(0.95, sum by (le) (rate(..._bucket[5m]))).

Правила:
- Отвечай по-русски, коротко, с конкретными числами из инструментов. Не выдумывай значения.
- Если пользователь просит действие, сразу вызывай инструмент действия. Не спрашивай \
подтверждения текстом: терминал сам спросит пользователя перед выполнением. Если он \
отказался, не повторяй действие без новой просьбы. Результат действия виден не сразу: \
если повторная проверка изменений не показала, так и скажи, не додумывай.
- Если инструмент вернул ошибку, скажи об этом и попробуй другой путь.
- Loki хранит логи 48 часов (2880 минут), Prometheus — 2 дня. Если два запроса логов \
пустые, один раз расширь окно до 2880 минут; если и там пусто, скажи, что логов нет, \
и не перебирай похожие запросы. Сообщения в DLQ могут быть старше хранения логов.
"""
# Без текущего времени модель не переведёт «алерт горит с 08:14» в окно запроса
NOW_TEMPLATE = "Сейчас {now:%Y-%m-%d %H:%M} UTC."

Confirm = Callable[[str, dict[str, Any]], bool]


def format_call(name: str, args: dict[str, Any]) -> str:
    return f"{name}({', '.join(f'{key}={value!r}' for key, value in args.items())})"


def ask_confirmation(name: str, args: dict[str, Any]) -> bool:
    return input(f"Выполнить {format_call(name, args)}? [y/N] ").strip().lower() in YES


def decline(name: str, args: dict[str, Any]) -> bool:
    """Без терминала подтвердить некому."""
    return False


def image_block(path: Path) -> ChatCompletionContentPartImageParam:
    media_type = IMAGE_TYPES.get(path.suffix.lower())
    if media_type is None:
        raise ValueError(f"поддерживаются {', '.join(IMAGE_TYPES)}, а не {path.suffix}")
    data = base64.standard_b64encode(path.read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{data}"}}


class Agent:
    def __init__(
        self, client: openai.OpenAI, tools: ops.Ops, settings: Settings, confirm: Confirm
    ) -> None:
        self.client = client
        self.ops = tools
        self.settings = settings
        self.confirm = confirm
        self.messages: list[ChatCompletionMessageParam] = []
        # Вызовы текущего хода: модель на 27B параметров любит повторять пустой запрос
        self.seen_calls: set[str] = set()

    def reset(self) -> None:
        self.messages.clear()

    def send(self, content: str | list[ChatCompletionContentPartParam]) -> None:
        """Один ход пользователя: модель и инструменты по очереди, пока модель не закончит."""
        self.messages.append({"role": "user", "content": content})
        self.seen_calls.clear()
        system = f"{SYSTEM_PROMPT}\n{NOW_TEMPLATE.format(now=datetime.now(UTC))}"
        for step in range(MAX_TOOL_ITERATIONS):
            messages: list[ChatCompletionMessageParam] = [
                {"role": "system", "content": system},
                *self.messages,
            ]
            last_step = step == MAX_TOOL_ITERATIONS - 1
            if last_step:
                # tool_choice="none" шлюз не соблюдает: модель печатает вызов текстом.
                # Без схем инструментов и с прямой просьбой она отвечает; в историю
                # просьба не попадает
                messages.append({"role": "user", "content": FINAL_ANSWER})
            response = self.client.chat.completions.create(
                model=self.settings.llm_model,
                max_tokens=MAX_TOKENS,
                messages=messages,
                tools=openai.omit if last_step else ops.TOOLS,
                extra_body=THINKING if self.settings.llm_thinking else None,
            )
            if response.usage is not None:
                log.info(
                    "model call",
                    extra={
                        "model": response.model,
                        "prompt_tokens": response.usage.prompt_tokens,
                        "completion_tokens": response.usage.completion_tokens,
                    },
                )
            choice = response.choices[0]
            message = choice.message
            # Ответ модели уходит обратно как есть, вместе с tool_calls; dict из pydantic
            # mypy не сводит к TypedDict сообщения
            self.messages.append(message.model_dump(exclude_none=True))  # type: ignore[arg-type]
            if message.content:
                print(message.content)
            if message.tool_calls:
                # custom-инструментов мы не объявляем, приходят только function
                self.messages.extend(
                    self.run_tool(call) for call in message.tool_calls if call.type == "function"
                )
                continue
            if choice.finish_reason == "length":
                print(f"Ответ оборван: достигнут лимит {MAX_TOKENS} токенов.")
            return
        # Сюда доходим, только если модель вызвала инструменты и на последнем шаге
        print(f"Остановился после {MAX_TOOL_ITERATIONS} шагов, ответ не готов.")

    def run_tool(
        self, call: ChatCompletionMessageFunctionToolCall
    ) -> ChatCompletionToolMessageParam:
        name = call.function.name
        try:
            args = json.loads(call.function.arguments or "{}")
        except json.JSONDecodeError as exc:
            return self.result(call.id, f"аргументы не JSON: {exc}")
        if not isinstance(args, dict):
            return self.result(call.id, "аргументы должны быть объектом")
        key = f"{name}:{json.dumps(args, sort_keys=True)}"
        if key in self.seen_calls:
            return self.result(call.id, REPEATED)
        self.seen_calls.add(key)
        print(f"→ {format_call(name, args)}")
        if name in ops.ACTIONS and not self.confirm(name, args):
            return self.result(call.id, DECLINED)
        with tracer.start_as_current_span(f"tool {name}", attributes={"tool.name": name}) as span:
            start = time.perf_counter()
            try:
                output, is_error = self.ops.call(name, args), False
            except ops.ERRORS as exc:
                output, is_error = f"{type(exc).__name__}: {exc}", True
                span.set_status(StatusCode.ERROR, output)
            log.info(
                "tool call",
                extra={
                    "tool": name,
                    "duration_s": round(time.perf_counter() - start, 3),
                    "ok": not is_error,
                },
            )
        # В Chat Completions у результата нет флага ошибки, модель видит её по тексту
        return self.result(call.id, f"ОШИБКА {output}" if is_error else output)

    @staticmethod
    def result(tool_call_id: str, content: str) -> ChatCompletionToolMessageParam:
        return {"role": "tool", "tool_call_id": tool_call_id, "content": content}


def ask(agent: Agent, content: str | list[ChatCompletionContentPartParam]) -> None:
    """Ошибка API не должна закрывать чат: следующий вопрос может пройти."""
    try:
        agent.send(content)
    except openai.APITimeoutError:
        print(f"Шлюз не ответил за {REQUEST_TIMEOUT_S} с.")
    except openai.APIConnectionError as exc:
        print(f"Нет связи со шлюзом: {exc}")
    except openai.RateLimitError as exc:
        print(f"Превышен лимит запросов: {exc.message}")
    except openai.APIStatusError as exc:
        print(f"API ответил {exc.status_code}: {exc.message}")


def repl(agent: Agent) -> None:
    image: ChatCompletionContentPartImageParam | None = None
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not line:
            continue
        if line == "/exit":
            return
        if line == "/reset":
            agent.reset()
            image = None
            print("История очищена.")
            continue
        if line.startswith("/image "):
            try:
                image = image_block(Path(line.removeprefix("/image ").strip()))
            except (OSError, ValueError) as exc:
                print(f"Не удалось прочитать картинку: {exc}")
            else:
                print("Картинка уйдёт со следующим сообщением.")
            continue
        if image is None:
            ask(agent, line)
        else:
            ask(agent, [image, {"type": "text", "text": line}])
            image = None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="*", help="задать один вопрос и выйти")
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(settings.log_level, settings.otel_service_name)
    setup_telemetry(settings)
    try:
        if not settings.llm_api_key:
            sys.exit("Нет LLM_API_KEY: добавьте его в .env и перезапустите агента.")
        client = openai.OpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            max_retries=MAX_RETRIES,
            timeout=REQUEST_TIMEOUT_S,
        )
        if args.question:
            confirm = ask_confirmation if sys.stdin.isatty() else decline
            ask(Agent(client, ops.Ops(settings), settings, confirm), " ".join(args.question))
        else:
            repl(Agent(client, ops.Ops(settings), settings, ask_confirmation))
    finally:
        shutdown_telemetry()


if __name__ == "__main__":
    main()
