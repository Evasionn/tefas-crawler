"""Offline tests: every TEFAS answer is faked."""

from datetime import date
from unittest.mock import MagicMock

import pytest
import requests

from tefas import crawler as crawler_module
from tefas.crawler import Crawler, TefasError, _RateLimiter
from tefas.schema import BreakdownSchema, InfoSchema

INFO_ROW = {
    "fonKodu": "TLY",
    "fonUnvan": "TERA PORTFÖY BİRİNCİ SERBEST FON",
    "tarih": "2026-12-25",
    "fiyat": 5000.123456,
    "tedPaySayisi": 1000.0,
    "kisiSayisi": 42.0,
    "portfoyBuyukluk": 5000123.46,
    "borsaBultenFiyat": None,
}
DETAIL_ROW = {
    "fonKodu": "TLY",
    "fonUnvan": "TERA PORTFÖY BİRİNCİ SERBEST FON",
    "tarih": "2026-12-25",
    "hs": 80.0,
    "tr": 10.0,
    "d": 4.0,
    "bpp": 5.0,
    "gsyy": 1.0,
    "yhs": None,
}


def answer(body=None, status=200, headers=None):
    response = requests.Response()
    response.status_code = status
    response.headers.update(headers or {})
    response.json = MagicMock(
        side_effect=ValueError if body is None else None, return_value=body
    )
    return response


@pytest.fixture(autouse=True)
def sleeps(monkeypatch):
    """Record the waits instead of sleeping, and lift the quota."""
    waits = []
    monkeypatch.setattr(crawler_module.time, "sleep", waits.append)
    monkeypatch.setattr(crawler_module, "_RATE_LIMITER", MagicMock())
    return waits


@pytest.fixture
def tefas():
    crawler = Crawler(max_retries=2, jitter=False)
    crawler.session.post = MagicMock()
    return crawler


def test_fetch_merges_prices_and_breakdown(tefas):
    tefas.session.post.side_effect = [
        answer({"resultList": [INFO_ROW]}),
        answer({"resultList": [DETAIL_ROW]}),
    ]

    data = tefas.fetch(start="2026-12-25")

    assert set(data.columns) == set(InfoSchema().fields) | set(BreakdownSchema().fields)
    row = data.iloc[0]
    assert (row["code"], row["date"]) == ("TLY", date(2026, 12, 25))
    assert (row["price"], row["number_of_investors"]) == (5000.123456, 42.0)
    assert (row["stock"], row["reverse_repo"], row["foreign_equity"]) == (80, 10, 0)


def test_new_asset_types_are_added_to_other(tefas):
    tefas.session.post.side_effect = [
        answer({"resultList": [INFO_ROW]}),
        answer({"resultList": [DETAIL_ROW]}),
    ]

    row = tefas.fetch(start="2026-12-25").iloc[0]

    assert row["other"] == 10
    assert sum(row[f] for f in BreakdownSchema().fields if f not in ("code", "date")) == 100


def test_price_without_breakdown_is_kept(tefas):
    tefas.session.post.side_effect = [
        answer({"resultList": [INFO_ROW]}),
        answer({"resultList": []}),
    ]

    row = tefas.fetch(start="2026-12-25").iloc[0]

    assert row["price"] == 5000.123456
    assert row["stock"] == 0


@pytest.mark.parametrize(
    "body",
    [
        {"resultList": []},
        {"resultList": None, "errorMessage": "Index 0 out of bounds for length 0"},
    ],
)
def test_no_data_gives_an_empty_frame_with_columns(tefas, body):
    tefas.session.post.return_value = answer(body)

    data = tefas.fetch(start="2026-12-26", columns=["date", "code", "price"])

    assert data.empty
    assert list(data.columns) == ["date", "code", "price"]


def test_long_range_is_split_into_windows(tefas):
    tefas.session.post.return_value = answer({"resultList": []})

    tefas.fetch(start="2026-01-01", end="2026-03-01", name="tly")

    payloads = [call.kwargs["json"] for call in tefas.session.post.call_args_list]
    assert [(p["basTarih"], p["bitTarih"]) for p in payloads] == [
        ("20260101", "20260128"),
        ("20260129", "20260225"),
        ("20260226", "20260301"),
    ]
    assert {(p["fonKodu"], p["fonKod"]) for p in payloads} == {("TLY", "TLY")}


def test_retries_after_the_quota_resets(tefas, sleeps):
    tefas.session.post.side_effect = [
        answer(status=429, headers={"ratelimit-reset": "12"}),
        requests.ConnectionError("reset"),
        answer({"resultList": []}),
    ]

    assert tefas.fetch(start="2026-12-25").empty
    assert sleeps == [13, 2.0]


def test_gives_up_with_an_error(tefas):
    tefas.session.post.return_value = answer(body=None)

    with pytest.raises(TefasError, match="after 3 attempts: response is not JSON"):
        tefas.fetch(start="2026-12-25")


@pytest.mark.parametrize(
    "response",
    [
        answer(status=404),
        answer({"errorCode": "X", "errorMessage": "Geçersiz veri", "resultList": None}),
        answer({"data": []}),
    ],
)
def test_permanent_errors_are_not_retried(tefas, response):
    tefas.session.post.return_value = response

    with pytest.raises(TefasError):
        tefas.fetch(start="2026-12-25")
    assert tefas.session.post.call_count == 1


def test_bad_arguments(tefas):
    with pytest.raises(ValueError):
        tefas.fetch(start="25.12.2026")
    with pytest.raises(ValueError):
        tefas.fetch(start="2026-12-25", end="2026-12-24")
    with pytest.raises(ValueError):
        tefas.fetch(start="2026-12-25", kind="XYZ")


def test_rate_limiter_waits_when_the_quota_is_used_up(sleeps):
    limiter = _RateLimiter(max_requests=2, period=60)

    limiter.acquire()
    limiter.acquire()
    assert not sleeps
    limiter.acquire()

    assert len(sleeps) == 1
    assert sleeps[0] == pytest.approx(60, abs=1)
