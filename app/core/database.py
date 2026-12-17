"""Transport-neutral ArcadeDB lifecycle, sessions, results, and transactions.

The application selects exactly one graph transport at startup from
``ARCADEDB_URI``. Business services use the small session/result contract in
this module and do not construct Bolt or HTTP clients themselves.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Generator, Iterable, Iterator, Mapping
from contextlib import AbstractContextManager, asynccontextmanager
from dataclasses import dataclass
from typing import Any, Callable, Literal
from urllib.parse import urlparse

import httpx
from fastapi import FastAPI
from neo4j import GraphDatabase

from app.core.config import get_settings

logger = logging.getLogger(__name__)


class GraphError(RuntimeError):
    """Base error for transport-neutral graph operations."""


class GraphConfigurationError(GraphError):
    """Graph transport configuration is invalid."""


class GraphAuthError(GraphError):
    """Graph authentication or authorization failed."""


class GraphUnavailableError(GraphError):
    """Graph endpoint cannot currently be reached."""


class GraphProtocolError(GraphError):
    """Graph endpoint returned an invalid response shape."""


class GraphQueryError(GraphError):
    """Graph query or schema execution failed."""


class GraphTransactionError(GraphError):
    """Graph transaction could not be opened, committed, or rolled back."""


@dataclass(frozen=True)
class GraphSummary:
    """Minimal result summary used by health and write callers."""

    count: int = 0


class GraphResult:
    """Small mapping/iteration facade shared by Bolt and HTTP responses."""

    def __init__(self, rows: Iterable[Mapping[str, Any]] | None = None) -> None:
        self._rows = [dict(row) for row in (rows or [])]

    def single(self, strict: bool = False) -> dict[str, Any] | None:
        if strict and len(self._rows) > 1:
            raise GraphProtocolError("Expected one graph record, received multiple records")
        return self._rows[0] if self._rows else None

    def data(self) -> list[dict[str, Any]]:
        return [dict(row) for row in self._rows]

    def consume(self) -> GraphSummary:
        return GraphSummary(count=len(self._rows))

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter(self._rows)


def _record_to_mapping(record: Any) -> dict[str, Any]:
    if isinstance(record, Mapping):
        return dict(record)
    keys = list(record.keys()) if hasattr(record, "keys") else []
    if not keys:
        raise GraphProtocolError("Bolt result record has no keys")
    return {key: record[key] for key in keys}


def _merge_parameters(args: tuple[Any, ...], params: dict[str, Any]) -> dict[str, Any]:
    merged = dict(params)
    if not args:
        return merged
    if len(args) == 1 and isinstance(args[0], Mapping):
        merged = {**dict(args[0]), **merged}
        return merged
    raise TypeError("Graph query parameters must be passed as keyword arguments or one mapping")


_WRITE_QUERY_RE = re.compile(
    r"\b(?:CREATE|MERGE|SET|REMOVE|DELETE|DETACH|DROP|ALTER|INSERT|UPDATE|TRUNCATE)\b",
    re.IGNORECASE,
)


def _looks_like_write(query: str) -> bool:
    """Route obvious mutations to HTTP command while keeping read queries on query."""
    return bool(_WRITE_QUERY_RE.search(query))


def _http_error(status_code: int, detail: str) -> GraphError:
    safe_detail = detail[:500]
    if status_code in {401, 403}:
        return GraphAuthError(f"ArcadeDB HTTP authentication failed ({status_code})")
    if status_code in {408, 429} or status_code >= 500:
        return GraphUnavailableError(f"ArcadeDB HTTP unavailable ({status_code}): {safe_detail}")
    return GraphQueryError(f"ArcadeDB HTTP query failed ({status_code}): {safe_detail}")


def _bolt_error(context: str, exc: Exception) -> GraphError:
    """Map Bolt failures without turning query errors into availability errors."""
    detail = str(exc).lower()
    if any(marker in detail for marker in ("auth", "unauthorized", "forbidden", "credential")):
        return GraphAuthError(f"ArcadeDB Bolt authentication failed during {context}")
    if any(marker in detail for marker in ("timeout", "unavailable", "connection", "session expired")):
        return GraphUnavailableError(f"ArcadeDB Bolt unavailable during {context}")
    if any(marker in detail for marker in ("transaction", "commit", "rollback")):
        return GraphTransactionError(f"ArcadeDB Bolt transaction failed during {context}")
    return GraphQueryError(f"ArcadeDB Bolt query failed during {context}")


class _SessionLike:
    """Common sync session behavior used by the two backends."""

    def run(self, query: str, *args: Any, **params: Any) -> GraphResult:
        if _looks_like_write(query):
            return self.run_write(query, *args, **params)
        return self.run_read(query, *args, **params)

    def run_read(self, query: str, *args: Any, **params: Any) -> GraphResult:
        raise NotImplementedError

    def run_write(self, query: str, *args: Any, **params: Any) -> GraphResult:
        raise NotImplementedError

    def execute_read(self, work: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def execute_write(self, work: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

    def __enter__(self) -> "_SessionLike":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


GraphSession = _SessionLike


class _BoltTransaction(_SessionLike):
    def __init__(self, transaction: Any) -> None:
        self._transaction = transaction

    def run_read(self, query: str, *args: Any, **params: Any) -> GraphResult:
        merged = _merge_parameters(args, params)
        try:
            result = self._transaction.run(query, **merged)
            return GraphResult(_record_to_mapping(row) for row in result)
        except Exception as exc:
            raise _bolt_error("transaction query", exc) from exc

    def run_write(self, query: str, *args: Any, **params: Any) -> GraphResult:
        return self.run_read(query, *args, **params)

    def execute_read(self, work: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        return work(self, *args, **kwargs)

    def execute_write(self, work: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        return work(self, *args, **kwargs)

    def close(self) -> None:
        return None


class _BoltSession(_SessionLike):
    def __init__(self, session: Any) -> None:
        self._session = session

    def _run(self, query: str, *args: Any, **params: Any) -> GraphResult:
        merged = _merge_parameters(args, params)
        try:
            result = self._session.run(query, **merged)
            return GraphResult(_record_to_mapping(row) for row in result)
        except Exception as exc:
            raise _bolt_error("session operation", exc) from exc

    def run_read(self, query: str, *args: Any, **params: Any) -> GraphResult:
        return self._run(query, *args, **params)

    def run_write(self, query: str, *args: Any, **params: Any) -> GraphResult:
        return self._run(query, *args, **params)

    def execute_read(self, work: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        try:
            return self._session.execute_read(
                lambda tx, *tx_args, **tx_kwargs: work(
                    _BoltTransaction(tx), *tx_args, **tx_kwargs
                ),
                *args,
                **kwargs,
            )
        except Exception as exc:
            raise _bolt_error("read transaction", exc) from exc

    def execute_write(self, work: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        try:
            return self._session.execute_write(
                lambda tx, *tx_args, **tx_kwargs: work(
                    _BoltTransaction(tx), *tx_args, **tx_kwargs
                ),
                *args,
                **kwargs,
            )
        except Exception as exc:
            raise _bolt_error("write transaction", exc) from exc

    def close(self) -> None:
        self._session.close()


class _BoltTransactionContext(AbstractContextManager[_BoltTransaction]):
    def __init__(self, backend: "BoltGraphBackend", database: str) -> None:
        self._backend = backend
        self._database = database
        self._session: Any | None = None
        self._transaction: Any | None = None

    def __enter__(self) -> _BoltTransaction:
        try:
            self._session = self._backend._driver.session(database=self._database)
            self._transaction = self._session.begin_transaction()
            return _BoltTransaction(self._transaction)
        except Exception as exc:
            self.__exit__(type(exc), exc, exc.__traceback__)
            raise GraphTransactionError("ArcadeDB Bolt transaction could not start") from exc

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            if self._transaction is None:
                return None
            if exc_type is None:
                self._transaction.commit()
            else:
                self._transaction.rollback()
        except Exception as transaction_exc:
            raise GraphTransactionError("ArcadeDB Bolt transaction settlement failed") from transaction_exc
        finally:
            if self._session is not None:
                self._session.close()
        return None


class HttpGraphSession(_SessionLike):
    def __init__(
        self,
        backend: "HttpGraphBackend",
        database: str,
        transaction_id: str | None = None,
    ) -> None:
        self._backend = backend
        self._database = database
        self._transaction_id = transaction_id

    def _run_language(
        self,
        language: str,
        query: str,
        args: tuple[Any, ...],
        params: dict[str, Any],
        *,
        write: bool,
    ) -> GraphResult:
        body_params = _merge_parameters(args, params)
        return self._backend.execute_language(
            language=language,
            command=query,
            params=body_params,
            write=write,
            database=self._database,
            transaction_id=self._transaction_id,
        )

    def run_read(self, query: str, *args: Any, **params: Any) -> GraphResult:
        return self._run_language("cypher", query, args, params, write=False)

    def run_write(self, query: str, *args: Any, **params: Any) -> GraphResult:
        return self._run_language("cypher", query, args, params, write=True)

    def execute_read(self, work: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        with self._backend.transaction(self._database) as transaction:
            return work(transaction, *args, **kwargs)

    def execute_write(self, work: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        with self._backend.transaction(self._database) as transaction:
            return work(transaction, *args, **kwargs)

    def close(self) -> None:
        return None


class _HttpTransactionContext(AbstractContextManager[HttpGraphSession]):
    def __init__(self, backend: "HttpGraphBackend", database: str) -> None:
        self._backend = backend
        self._database = database
        self._transaction_id: str | None = None

    def __enter__(self) -> HttpGraphSession:
        try:
            response = self._backend._request(
                "POST",
                f"/api/v1/begin/{self._database}",
            )
            self._transaction_id = (
                response.headers.get("arcadedb-session-id")
                or response.headers.get("ArcadeDB-Session-Id")
            )
            if not self._transaction_id:
                raise GraphProtocolError("ArcadeDB transaction response did not include a session id")
            return HttpGraphSession(self._backend, self._database, self._transaction_id)
        except GraphError:
            raise
        except Exception as exc:
            raise GraphTransactionError("ArcadeDB HTTP transaction could not start") from exc

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if not self._transaction_id:
            return None
        endpoint = "commit" if exc_type is None else "rollback"
        try:
            self._backend._request(
                "POST",
                f"/api/v1/{endpoint}/{self._database}",
                transaction_id=self._transaction_id,
            )
        except Exception as settlement_exc:
            raise GraphTransactionError(
                f"ArcadeDB HTTP transaction {endpoint} failed"
            ) from settlement_exc
        return None


class GraphBackend:
    transport: Literal["bolt", "http"]

    def session(self, database: str | None = None) -> _SessionLike:
        raise NotImplementedError

    def transaction(self, database: str | None = None) -> AbstractContextManager[_SessionLike]:
        raise NotImplementedError

    def execute_language(
        self,
        *,
        language: str,
        command: str,
        params: dict[str, Any] | None = None,
        write: bool = False,
        database: str | None = None,
        transaction_id: str | None = None,
    ) -> GraphResult:
        raise NotImplementedError

    def verify_connectivity(self) -> None:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError


class BoltGraphBackend(GraphBackend):
    transport: Literal["bolt"] = "bolt"

    def __init__(self) -> None:
        settings = get_settings()
        self._settings = settings
        try:
            self._driver = GraphDatabase.driver(
                settings.arcadedb_uri,
                auth=(settings.arcadedb_username, settings.arcadedb_password),
                connection_timeout=settings.arcadedb_connect_timeout_seconds,
            )
            self._driver.verify_connectivity()
        except Exception as exc:
            raise GraphUnavailableError("ArcadeDB Bolt connectivity verification failed") from exc
        self._http_backend: HttpGraphBackend | None = None

    def session(self, database: str | None = None) -> _BoltSession:
        try:
            return _BoltSession(self._driver.session(database=database or self._settings.arcadedb_database))
        except Exception as exc:
            raise GraphUnavailableError("ArcadeDB Bolt session could not be opened") from exc

    def transaction(self, database: str | None = None) -> _BoltTransactionContext:
        return _BoltTransactionContext(self, database or self._settings.arcadedb_database)

    def execute_language(
        self,
        *,
        language: str,
        command: str,
        params: dict[str, Any] | None = None,
        write: bool = False,
        database: str | None = None,
        transaction_id: str | None = None,
    ) -> GraphResult:
        """Use the explicit HTTP override for SQL/DDL while primary graph transport is Bolt."""
        if self._http_backend is None:
            self._http_backend = HttpGraphBackend(
                base_url=self._settings.arcadedb_http_base_url,
                database=database or self._settings.arcadedb_database,
            )
        return self._http_backend.execute_language(
            language=language,
            command=command,
            params=params,
            write=write,
            database=database,
            transaction_id=transaction_id,
        )

    def verify_connectivity(self) -> None:
        self._driver.verify_connectivity()

    def close(self) -> None:
        if self._http_backend is not None:
            self._http_backend.close()
        self._driver.close()


class HttpGraphBackend(GraphBackend):
    transport: Literal["http"] = "http"

    def __init__(self, base_url: str | None = None, database: str | None = None) -> None:
        settings = get_settings()
        self._settings = settings
        self._database = database or settings.arcadedb_database
        self._client = httpx.Client(
            base_url=(base_url or settings.arcadedb_http_base_url).rstrip("/"),
            auth=(settings.arcadedb_username, settings.arcadedb_password),
            timeout=httpx.Timeout(settings.arcadedb_request_timeout_seconds),
            limits=httpx.Limits(max_keepalive_connections=20, max_connections=50),
            verify=True,
        )

    def _request(
        self,
        method: str,
        path: str,
        *,
        body: dict[str, Any] | None = None,
        transaction_id: str | None = None,
    ) -> httpx.Response:
        headers: dict[str, str] = {}
        if transaction_id:
            headers["arcadedb-session-id"] = transaction_id
        try:
            response = self._client.request(method, path, json=body, headers=headers)
        except httpx.TimeoutException as exc:
            raise GraphUnavailableError("ArcadeDB HTTP request timed out") from exc
        except httpx.RequestError as exc:
            raise GraphUnavailableError("ArcadeDB HTTP request failed") from exc
        if response.status_code >= 400:
            raise _http_error(response.status_code, response.text)
        return response

    @staticmethod
    def _response_rows(response: httpx.Response) -> GraphResult:
        if response.status_code == 204 or not response.content:
            return GraphResult()
        try:
            body = response.json()
        except ValueError as exc:
            raise GraphProtocolError("ArcadeDB HTTP response is not valid JSON") from exc
        if not isinstance(body, Mapping):
            raise GraphProtocolError("ArcadeDB HTTP response is not a JSON object")
        rows = body.get("result", [])
        if rows is None:
            rows = []
        if isinstance(rows, Mapping):
            rows = [rows]
        if not isinstance(rows, list) or not all(isinstance(row, Mapping) for row in rows):
            raise GraphProtocolError("ArcadeDB HTTP result is not a list of objects")
        return GraphResult(rows)

    def execute_language(
        self,
        *,
        language: str,
        command: str,
        params: dict[str, Any] | None = None,
        write: bool = False,
        database: str | None = None,
        transaction_id: str | None = None,
    ) -> GraphResult:
        selected_database = database or self._database
        endpoint = "command" if write else "query"
        attempts = 1
        if not write and transaction_id is None:
            attempts += self._settings.arcadedb_max_read_retries
        for attempt in range(attempts):
            try:
                response = self._request(
                    "POST",
                    f"/api/v1/{endpoint}/{selected_database}",
                    body={"language": language, "command": command, "params": params or {}},
                    transaction_id=transaction_id,
                )
                return self._response_rows(response)
            except GraphUnavailableError:
                if attempt + 1 >= attempts:
                    raise
                time.sleep(min(0.25 * (2**attempt), 1.0))
        raise GraphUnavailableError("ArcadeDB HTTP read retry loop exited unexpectedly")

    def session(self, database: str | None = None) -> HttpGraphSession:
        return HttpGraphSession(self, database or self._database)

    def transaction(self, database: str | None = None) -> _HttpTransactionContext:
        return _HttpTransactionContext(self, database or self._database)

    def verify_connectivity(self) -> None:
        response = self._request("GET", "/api/v1/health")
        if response.status_code not in range(200, 300):
            raise GraphUnavailableError("ArcadeDB HTTP health endpoint did not respond successfully")

    def close(self) -> None:
        self._client.close()


def _build_backend() -> GraphBackend:
    settings = get_settings()
    if settings.arcadedb_transport == "bolt":
        backend: GraphBackend = BoltGraphBackend()
    else:
        backend = HttpGraphBackend()
    logger.info(
        "ArcadeDB graph backend initialized",
        extra={
            "transport": backend.transport,
            "database": settings.arcadedb_database,
        },
    )
    return backend


_backend: GraphBackend | None = None


def _init_driver() -> None:
    """Initialize the process-wide transport-selected graph backend."""
    global _backend
    if _backend is not None:
        return
    _backend = _build_backend()


def _close_driver() -> None:
    """Close the process-wide graph backend and its pooled connections."""
    global _backend
    if _backend is not None:
        _backend.close()
        _backend = None
        logger.info("ArcadeDB graph backend closed")


def get_driver() -> GraphBackend:
    """Return the transport-neutral backend under the legacy public name."""
    if _backend is None:
        raise RuntimeError("ArcadeDB graph backend is not initialized")
    return _backend


@asynccontextmanager
async def arcadedb_lifespan(app: FastAPI):
    """Manage sync graph backend and chatbot lifecycle with FastAPI."""
    _init_driver()

    logger.info("Initializing LangGraph PRAL Orchestrator for Chatbot")
    orchestrator = None
    try:
        from app.services.chatbot.langgraph_orchestrator import LangGraphPRALOrchestrator

        orchestrator = LangGraphPRALOrchestrator()
        await orchestrator.connect()
        app.state.orchestrator = orchestrator
        logger.info("LangGraph PRAL Orchestrator initialized and attached to app state")
    except Exception as exc:
        logger.error("Failed to initialize LangGraph PRAL Orchestrator: %s", exc)
        app.state.orchestrator = None

    yield

    if getattr(app.state, "orchestrator", None):
        await app.state.orchestrator.close()
        logger.info("LangGraph PRAL Orchestrator connection closed")
    _close_driver()


def get_db_session() -> Generator[_SessionLike, None, None]:
    """Provide a request-scoped transport-neutral graph session."""
    session = get_driver().session()
    try:
        yield session
    finally:
        session.close()


def create_async_graph_backend(
    uri: str | None = None,
    username: str | None = None,
    password: str | None = None,
) -> Any:
    """Create the chatbot async backend without changing the sync singleton."""
    settings = get_settings()
    selected_uri = uri or settings.arcadedb_uri
    selected_username = username or settings.arcadedb_username
    selected_password = password or settings.arcadedb_password
    scheme = urlparse(selected_uri).scheme.lower()
    if scheme.startswith("bolt"):
        from neo4j import AsyncGraphDatabase

        return AsyncBoltGraphBackend(
            AsyncGraphDatabase.driver(
                selected_uri,
                auth=(selected_username, selected_password),
                connection_timeout=settings.arcadedb_connect_timeout_seconds,
            )
        )
    if scheme in {"http", "https"}:
        return AsyncHttpGraphBackend(
            base_url=selected_uri.rstrip("/"),
            database=settings.arcadedb_database,
            username=selected_username,
            password=selected_password,
            timeout=settings.arcadedb_request_timeout_seconds,
        )
    raise GraphConfigurationError("Unsupported async ArcadeDB URI scheme")


class AsyncGraphResult:
    def __init__(self, rows: Iterable[Mapping[str, Any]] | None = None) -> None:
        self._rows = [dict(row) for row in (rows or [])]

    async def single(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None

    def __aiter__(self):
        async def iterator():
            for row in self._rows:
                yield row

        return iterator()


class AsyncBoltSession:
    def __init__(self, session: Any) -> None:
        self._session = session

    async def run(self, query: str, *args: Any, **params: Any) -> AsyncGraphResult:
        merged = _merge_parameters(args, params)
        try:
            result = await self._session.run(query, **merged)
            rows = [_record_to_mapping(row) async for row in result]
            return AsyncGraphResult(rows)
        except Exception as exc:
            raise _bolt_error("async session operation", exc) from exc

    async def close(self) -> None:
        await self._session.close()

    async def __aenter__(self) -> "AsyncBoltSession":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()


class AsyncBoltGraphBackend:
    def __init__(self, driver: Any) -> None:
        self._driver = driver

    async def connect(self) -> None:
        try:
            await self._driver.verify_connectivity()
        except Exception as exc:
            raise GraphUnavailableError("ArcadeDB async Bolt connectivity verification failed") from exc

    def session(self, database: str | None = None) -> AsyncBoltSession:
        return AsyncBoltSession(self._driver.session(database=database or get_settings().arcadedb_database))

    async def close(self) -> None:
        await self._driver.close()


class AsyncHttpSession:
    def __init__(self, backend: "AsyncHttpGraphBackend") -> None:
        self._backend = backend

    async def run(self, query: str, *args: Any, **params: Any) -> AsyncGraphResult:
        merged = _merge_parameters(args, params)
        return await self._backend.execute(query, merged)

    async def __aenter__(self) -> "AsyncHttpSession":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None


class AsyncHttpGraphBackend:
    def __init__(
        self,
        *,
        base_url: str,
        database: str,
        username: str,
        password: str,
        timeout: float,
    ) -> None:
        self._database = database
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            auth=(username, password),
            timeout=httpx.Timeout(timeout),
            limits=httpx.Limits(max_keepalive_connections=20, max_connections=50),
            verify=True,
        )

    async def connect(self) -> None:
        try:
            response = await self._client.get("/api/v1/health")
            if response.status_code >= 400:
                raise _http_error(response.status_code, response.text)
        except GraphError:
            raise
        except httpx.RequestError as exc:
            raise GraphUnavailableError("ArcadeDB async HTTP connectivity verification failed") from exc

    def session(self, database: str | None = None) -> AsyncHttpSession:
        return AsyncHttpSession(self)

    async def execute(self, query: str, params: dict[str, Any]) -> AsyncGraphResult:
        endpoint = "command" if _looks_like_write(query) else "query"
        try:
            response = await self._client.post(
                f"/api/v1/{endpoint}/{self._database}",
                json={"language": "cypher", "command": query, "params": params},
            )
        except httpx.TimeoutException as exc:
            raise GraphUnavailableError("ArcadeDB async HTTP request timed out") from exc
        except httpx.RequestError as exc:
            raise GraphUnavailableError("ArcadeDB async HTTP request failed") from exc
        if response.status_code >= 400:
            raise _http_error(response.status_code, response.text)
        try:
            body = response.json() if response.content else {}
        except ValueError as exc:
            raise GraphProtocolError("ArcadeDB async HTTP response is not valid JSON") from exc
        rows = body.get("result", []) if isinstance(body, Mapping) else None
        if isinstance(rows, Mapping):
            rows = [rows]
        if not isinstance(rows, list) or not all(isinstance(row, Mapping) for row in rows):
            raise GraphProtocolError("ArcadeDB async HTTP result is not a list of objects")
        return AsyncGraphResult(rows)

    async def close(self) -> None:
        await self._client.aclose()
