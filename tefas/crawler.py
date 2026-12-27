"""Tefas Crawler

Crawls public investment fund information from Turkey Electronic Fund Trading Platform.

TEFAS retired the form-encoded ``/api/DB/BindHistory*`` endpoints in 2026. This client
uses the JSON endpoints that back https://www.tefas.gov.tr/tr/fon-verileri instead. They
are undocumented, accept at most one month per request and allow six requests a minute.
"""

import logging
import random
import threading
import time
from collections import deque
from datetime import date, datetime, timedelta
from typing import Deque, Dict, Iterator, List, Optional, Tuple, Union

import pandas as pd
import requests

from tefas.schema import BreakdownSchema, InfoSchema

logger = logging.getLogger(__name__)

KINDS = ("YAT", "EMK", "BYF")

# TEFAS rejects ranges longer than one month; February makes 28 days the safe limit.
MAX_DAYS_PER_REQUEST = 28

ROWS_PER_PAGE = 100_000

# TEFAS leaks this Java exception instead of an empty list when nothing matches.
NO_MATCH_MESSAGES = ("out of bounds", "veri bulunamadı")


class TefasError(Exception):
    """TEFAS could not be reached, or answered with an error."""


class _RateLimiter:
    """Block until a request fits in the quota of the rolling time window."""

    def __init__(self, max_requests: int, period: float):
        self.max_requests = max_requests
        self.period = period
        self._sent: Deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        with self._lock:
            now = time.monotonic()
            while self._sent and now - self._sent[0] >= self.period:
                self._sent.popleft()
            if len(self._sent) >= self.max_requests:
                time.sleep(self.period - (now - self._sent[0]))
                self._sent.popleft()
            self._sent.append(time.monotonic())


# TEFAS counts requests per client address, so every crawler in the process shares this.
_RATE_LIMITER = _RateLimiter(max_requests=6, period=61.0)


class Crawler:
    """Fetch public fund information from ``https://www.tefas.gov.tr``.

    Examples:

    >>> tefas = Crawler()
    >>> data = tefas.fetch(start="2026-11-20")
    >>> data = tefas.fetch(name="YAC",
    >>>                    start="2026-11-15",
    >>>                    end="2026-11-20",
    >>>                    columns=["date", "code", "price"])
    """

    root_url = "https://www.tefas.gov.tr"
    info_endpoint = "/api/funds/fonGnlBlgSiraliGetir"
    detail_endpoint = "/api/funds/dagilimSiraliGetirT"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/146.0.0.0 Safari/537.36"
        ),
        "Content-Type": "application/json",
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "tr-TR,tr;q=0.9,en-US;q=0.8,en;q=0.7",
        "Origin": "https://www.tefas.gov.tr",
        "Referer": "https://www.tefas.gov.tr/tr/fon-verileri",
    }

    def __init__(
        self,
        request_delay: float = 0.0,
        max_retries: int = 5,
        timeout: int = 60,
        base_backoff: float = 2.0,
        jitter: bool = True,
    ):
        """Initialize the crawler.

        Args:
            request_delay: Extra delay before each request in seconds, on top of the
                TEFAS quota, which is always respected (default: 0.0)
            max_retries: Maximum number of retry attempts (default: 5)
            timeout: Request timeout in seconds (default: 60)
            base_backoff: Base multiplier for exponential backoff (default: 2.0)
            jitter: Whether to add random jitter to backoff delays (default: True)
        """
        self.request_delay = request_delay
        self.max_retries = max_retries
        self.timeout = timeout
        self.base_backoff = base_backoff
        self.jitter = jitter
        self.session = requests.Session()
        self.session.headers.update(self.headers)

    def fetch(
        self,
        start: Union[str, date, datetime],
        end: Optional[Union[str, date, datetime]] = None,
        name: Optional[str] = None,
        columns: Optional[List[str]] = None,
        kind: str = "YAT",
    ) -> pd.DataFrame:
        """Main entry point of the public API. Get fund information.

        Args:
            start: The date that fund information is crawled for.
            end: End of the period that fund information is crawled for. (optional)
            name: Name of the fund. If not given, all funds will be returned. (optional)
            columns: List of columns to be returned. (optional)
            kind: Type of the fund. One of `YAT`, `EMK`, or `BYF`. Defaults to `YAT`.
                - `YAT`: Securities Mutual Funds
                - `EMK`: Pension Funds
                - `BYF`: Exchange Traded Funds

        Returns:
            A pandas DataFrame where each row is the information for a fund on a day.
            It is empty when TEFAS has no data for the period, such as on a holiday.

        Raises:
            ValueError if the date format is wrong or `start` is after `end`.
            TefasError if TEFAS can't be reached or answers with an error.
        """
        if kind not in KINDS:
            raise ValueError("`kind` should be one of `YAT`, `EMK`, or `BYF`")
        start_date = _parse_date(start)
        end_date = _parse_date(end) if end else start_date
        if start_date > end_date:
            raise ValueError("`start` should not be after `end`")

        info_rows: List[dict] = []
        detail_rows: List[dict] = []
        for window_start, window_end in _split_range(start_date, end_date):
            rows = self._fetch_rows(
                self.info_endpoint, kind, window_start, window_end, name
            )
            if not rows:
                continue
            info_rows.extend(rows)
            detail_rows.extend(
                self._fetch_rows(
                    self.detail_endpoint, kind, window_start, window_end, name
                )
            )

        info = _to_frame(InfoSchema(many=True), info_rows)
        detail = _to_frame(BreakdownSchema(many=True), detail_rows)

        # A price without a breakdown is still a price, so keep it.
        merged = pd.merge(info, detail, on=["code", "date"], how="left")
        breakdown_columns = [c for c in detail.columns if c not in ("code", "date")]
        merged[breakdown_columns] = (
            merged[breakdown_columns].astype("float64").fillna(0.0)
        )

        return merged[columns] if columns else merged

    def _fetch_rows(
        self, endpoint: str, kind: str, start: date, end: date, name: Optional[str]
    ) -> List[dict]:
        rows: List[dict] = []
        while True:
            page = self._do_post(
                endpoint,
                {
                    "fonTipi": kind,
                    "fonKodu": name.upper() if name else None,
                    "fonKod": name.upper() if name else None,  # what detail_endpoint reads
                    "aramaMetni": None,
                    "fonTurKod": None,
                    "fonGrubu": None,
                    "sfonTurKod": None,
                    "fonTurAciklama": None,
                    "kurucuKod": None,
                    "basTarih": start.strftime("%Y%m%d"),
                    "bitTarih": end.strftime("%Y%m%d"),
                    "basSira": len(rows) + 1,
                    "bitSira": len(rows) + ROWS_PER_PAGE,
                    "dil": "TR",
                },
            )
            rows.extend(page)
            if len(page) < ROWS_PER_PAGE:
                return rows

    def _do_post(self, endpoint: str, payload: Dict[str, object]) -> List[dict]:
        """POST to TEFAS within its quota, retrying temporary failures."""
        for attempt in range(self.max_retries + 1):
            if self.request_delay:
                time.sleep(self.request_delay)
            _RATE_LIMITER.acquire()

            wait = self._calculate_backoff(attempt)
            try:
                response = self.session.post(
                    f"{self.root_url}{endpoint}", json=payload, timeout=self.timeout
                )
                if response.status_code == 429:
                    wait = _seconds_until_reset(response)
                    problem = "rate limited (429)"
                elif response.status_code >= 500:
                    problem = f"server error ({response.status_code})"
                elif not response.ok:
                    raise TefasError(f"{endpoint} answered {response.status_code}")
                else:
                    return _parse_body(endpoint, response.json())
            except ValueError:
                # TEFAS sends an empty or HTML body with status 200 when overloaded.
                problem = "response is not JSON"
            except requests.RequestException as exc:
                problem = f"{type(exc).__name__}: {exc}"

            if attempt < self.max_retries:
                logger.warning(
                    "%s: %s, retrying in %.0f s (%d/%d)",
                    endpoint,
                    problem,
                    wait,
                    attempt + 1,
                    self.max_retries,
                )
                time.sleep(wait)

        raise TefasError(
            f"{endpoint} failed after {self.max_retries + 1} attempts: {problem}"
        )

    def _calculate_backoff(self, attempt: int) -> float:
        delay = self.base_backoff**attempt
        return delay * random.uniform(0.75, 1.25) if self.jitter else delay


def _parse_body(endpoint: str, body: dict) -> List[dict]:
    message = body.get("errorMessage")
    if message and any(text in message.lower() for text in NO_MATCH_MESSAGES):
        return []
    if message or body.get("errorCode"):
        raise TefasError(f"{endpoint}: {message} (code: {body.get('errorCode')})")
    if "resultList" not in body:
        raise TefasError(f"{endpoint}: `resultList` is missing, the API has changed")
    return body["resultList"] or []


def _seconds_until_reset(response: requests.Response) -> float:
    for header in ("ratelimit-reset", "Retry-After"):
        value = response.headers.get(header, "")
        if value.isdigit():
            return int(value) + 1
    return 30


def _to_frame(schema, rows: List[dict]) -> pd.DataFrame:
    return pd.DataFrame(schema.load(rows), columns=list(schema.fields.keys()))


def _split_range(start: date, end: date) -> Iterator[Tuple[date, date]]:
    while start <= end:
        window_end = min(start + timedelta(days=MAX_DAYS_PER_REQUEST - 1), end)
        yield start, window_end
        start = window_end + timedelta(days=1)


def _parse_date(value: Union[str, date, datetime]) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return datetime.strptime(value, "%Y-%m-%d").date()
        except ValueError as exc:
            raise ValueError(
                "Date string format is incorrect. It should be `YYYY-MM-DD`"
            ) from exc
    raise ValueError(
        "`date` should be a string like 'YYYY-MM-DD', "
        "a `datetime.date` or a `datetime.datetime` object."
    )
