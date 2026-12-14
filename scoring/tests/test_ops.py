"""Инструменты агента на подставных ответах API и подставном запуске команд."""

import json
from pathlib import Path

import httpx
import pytest

from scoring.config import Settings
from scoring.ops import OUTPUT_LIMIT_CHARS, RANGE_POINTS, Ops, OpsError

SETTINGS = Settings(
    queue_name="tasks",
    compose_project="scoring",
    compose_dir=Path("/srv/scoring"),
    otel_sdk_disabled=True,
)


def ops_with(routes: dict[str, object]) -> tuple[Ops, list[httpx.Request]]:
    """Ops, у которого HTTP-ответы берутся из routes по пути запроса без декодирования %2F."""
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=routes[request.url.raw_path.decode().partition("?")[0]])

    return Ops(SETTINGS, http=httpx.Client(transport=httpx.MockTransport(handler))), requests


def ops_recording(output: str = "") -> tuple[Ops, list[list[str]]]:
    calls: list[list[str]] = []

    def runner(argv, cwd):
        assert cwd == Path("/srv/scoring")
        calls.append(list(argv))
        return output

    return Ops(SETTINGS, http=httpx.Client(), runner=runner), calls


def test_instant_query():
    body = {
        "data": {
            "resultType": "vector",
            "result": [{"metric": {"queue": "tasks"}, "value": [1700000000, "12"]}],
        }
    }
    ops, requests = ops_with({"/api/v1/query": body})
    assert json.loads(ops.call("query_metrics", {"promql": "up"})) == [
        {"labels": {"queue": "tasks"}, "value": 12.0}
    ]
    assert requests[0].url.params["query"] == "up"


def test_range_query_summarises_series():
    values = [[1700000000 + i, str(i)] for i in range(20)]
    body = {"data": {"resultType": "matrix", "result": [{"metric": {}, "values": values}]}}
    ops, requests = ops_with({"/api/v1/query_range": body})
    [series] = json.loads(ops.query_metrics("x", range_minutes=10, step_s=15))
    assert len(series["points"]) == RANGE_POINTS
    assert series["points"][0] == 0.0
    assert (series["min"], series["max"], series["last"]) == (0.0, 19.0, 19.0)
    assert requests[0].url.params["step"] == "15"


def test_list_metrics_filters_by_substring():
    ops, _ = ops_with({"/api/v1/label/__name__/values": {"data": ["up", "scoring_a", "scoring_b"]}})
    assert ops.list_metrics("scoring") == "scoring_a, scoring_b"


def test_logs_merge_streams_newest_first():
    body = {
        "data": {
            "result": [
                {"stream": {"service": "scoring-api"}, "values": [["3000000000", "c"]]},
                {
                    "stream": {"service": "scoring-worker"},
                    "values": [["4000000000", "d"], ["1000000000", "a"]],
                },
            ]
        }
    }
    ops, requests = ops_with({"/loki/api/v1/query_range": body})
    lines = ops.query_logs('{service="scoring-api"}', limit=2).splitlines()
    assert lines == ["00:00:04 scoring-worker d", "00:00:03 scoring-api c"]
    assert requests[0].url.params["direction"] == "backward"


def test_trace_spans_sorted_with_parent():
    span = {"name": "inference", "spanId": "b", "parentSpanId": "a"}
    body = {
        "batches": [
            {
                "resource": {
                    "attributes": [
                        {"key": "service.name", "value": {"stringValue": "scoring-worker"}}
                    ]
                },
                "scopeSpans": [
                    {
                        "spans": [
                            {**span, "startTimeUnixNano": "2000000", "endTimeUnixNano": "7000000"},
                            {
                                "name": "process",
                                "spanId": "a",
                                "startTimeUnixNano": "1000000",
                                "endTimeUnixNano": "9000000",
                                "status": {"code": "STATUS_CODE_ERROR"},
                            },
                        ]
                    }
                ],
            }
        ]
    }
    ops, _ = ops_with({"/api/traces/abc": body})
    assert json.loads(ops.get_trace("abc")) == [
        {
            "service": "scoring-worker",
            "name": "process",
            "ms": 8.0,
            "status": "STATUS_CODE_ERROR",
            "parent": None,
        },
        {
            "service": "scoring-worker",
            "name": "inference",
            "ms": 5.0,
            "status": "STATUS_CODE_UNSET",
            "parent": "process",
        },
    ]


def test_queue_status_only_task_queues():
    queues = [
        {
            "name": "tasks",
            "messages": 5,
            "messages_ready": 3,
            "messages_unacknowledged": 2,
            "consumers": 1,
            "message_stats": {"publish_details": {"rate": 40.0}},
        },
        {
            "name": "tasks.dlq",
            "messages": 1,
            "messages_ready": 1,
            "messages_unacknowledged": 0,
            "consumers": 0,
        },
        {"name": "other", "messages": 100},
    ]
    ops, requests = ops_with({"/api/queues/%2F": queues})
    status = json.loads(ops.queue_status())
    assert set(status) == {"tasks", "tasks.dlq"}
    assert status["tasks"]["unacked"] == 2
    assert status["tasks"]["publish_per_s"] == 40.0
    assert requests[0].headers["authorization"].startswith("Basic ")


def test_alerts_skip_normal():
    alerts = [
        {
            "labels": {"alertname": "DLQ", "queue": "tasks.dlq"},
            "state": "Alerting",
            "annotations": {"summary": "3 сообщения"},
        },
        {"labels": {"alertname": "Очередь"}, "state": "Normal"},
    ]
    ops, _ = ops_with({"/api/prometheus/grafana/api/v1/alerts": {"data": {"alerts": alerts}}})
    [alert] = json.loads(ops.list_alerts())
    assert (alert["name"], alert["state"], alert["labels"]) == (
        "DLQ",
        "Alerting",
        {"queue": "tasks.dlq"},
    )


def test_http_error_raises():
    ops = Ops(
        SETTINGS, http=httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(500)))
    )
    with pytest.raises(OpsError, match="500"):
        ops.queue_status()


def test_long_output_is_clipped():
    names = [f"metric_{i}" for i in range(OUTPUT_LIMIT_CHARS)]
    ops, _ = ops_with({"/api/v1/label/__name__/values": {"data": names}})
    assert len(ops.call("list_metrics", {})) < OUTPUT_LIMIT_CHARS + 100


def test_missing_argument_rejected():
    ops, _ = ops_with({})
    with pytest.raises(ValueError, match="promql"):
        ops.call("query_metrics", {})


def test_container_stats_for_project_only():
    ops, calls = ops_recording(
        '{"Name":"scoring-api-1","CPUPerc":"1%","MemUsage":"20MiB / 1GiB","MemPerc":"2%"}'
    )
    [row] = json.loads(ops.container_stats())
    assert row == {"name": "scoring-api-1", "cpu": "1%", "mem": "20MiB / 1GiB", "mem_pct": "2%"}
    assert "label=com.docker.compose.project=scoring" in calls[0]


def test_scale_workers_argv():
    ops, calls = ops_recording()
    ops.scale_workers(2)
    assert calls == [
        [
            "docker",
            "compose",
            "-p",
            "scoring",
            "up",
            "-d",
            "--no-deps",
            "--no-recreate",
            "--no-build",
            "--scale",
            "worker=2",
            "worker",
        ]
    ]


@pytest.mark.parametrize("count", [0, 99])
def test_scale_workers_range(count):
    ops, calls = ops_recording()
    with pytest.raises(ValueError, match="count"):
        ops.scale_workers(count)
    assert calls == []


def test_run_load_argv():
    ops, calls = ops_recording("abc123\n")
    assert "abc123" in ops.run_load(500)
    assert calls == [
        [
            "docker",
            "compose",
            "-p",
            "scoring",
            "run",
            "--rm",
            "--no-deps",
            "-d",
            "source",
            "--limit",
            "500",
        ]
    ]


@pytest.mark.parametrize("limit", [0, 20001, 2.5, "100", True])
def test_run_load_range(limit):
    ops, calls = ops_recording()
    with pytest.raises(ValueError, match="limit"):
        ops.run_load(limit)
    assert calls == []


def test_send_poison_argv():
    ops, calls = ops_recording()
    ops.send_poison()
    assert calls == [
        [
            "docker",
            "compose",
            "-p",
            "scoring",
            "run",
            "--rm",
            "--no-deps",
            "--entrypoint",
            "python",
            "source",
            "-m",
            "scoring.poison",
        ]
    ]


def test_restart_argv_and_whitelist():
    ops, calls = ops_recording()
    ops.restart_service("worker")
    with pytest.raises(ValueError, match="service"):
        ops.restart_service("postgres")
    assert calls == [["docker", "compose", "-p", "scoring", "restart", "worker"]]


def test_purge_dlq_deletes_contents():
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(204)

    ops = Ops(SETTINGS, http=httpx.Client(transport=httpx.MockTransport(handler)))
    ops.purge_dlq()
    assert [(r.method, r.url.raw_path.decode().partition("?")[0]) for r in requests] == [
        ("DELETE", "/api/queues/%2F/tasks.dlq/contents")
    ]
