# Copyright 2024 Simone Chemelli and contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Alexa alarms handler."""

from collections.abc import Callable
from copy import deepcopy
from datetime import UTC, datetime, timedelta, timezone
from http import HTTPMethod
from typing import Any
from unittest.mock import AsyncMock, call

import pytest
from yarl import URL

from aioamazondevices.api import AmazonEchoApi
from aioamazondevices.const.http import REFRESH_ACCESS_TOKEN, REQUEST_AGENT
from aioamazondevices.exceptions import CannotRetrieveData
from aioamazondevices.implementation import notification
from aioamazondevices.implementation.alarm import AmazonAlarmHandler
from aioamazondevices.structures import AmazonAlarm, AmazonDevice

from .const import (
    TEST_ACCESS_TOKEN,
    TEST_DEVICE_TYPE,
    TEST_SERIAL_1,
    TEST_SERIAL_2,
    FrozenDatetime,
)

TEST_ALEXA_API_URL = "https://api.eu.amazonalexa.com"
ALARMS_URL = f"{TEST_ALEXA_API_URL}/v1/alerts/alarms"
SCHEDULED_TIME = datetime.fromisoformat("2026-10-29T07:30")


@pytest.fixture(autouse=True)
def frozen_now(monkeypatch: pytest.MonkeyPatch) -> None:
    """Freeze the time seen by the notification module."""
    monkeypatch.setattr(notification, "datetime", FrozenDatetime)


def _alarm(
    notification_index: str = "idx-1",
    *,
    serial: str = TEST_SERIAL_1,
    **fields: object,
) -> dict[str, Any]:
    """Build an alarm as returned by the notifications API."""
    return {
        "id": f"{TEST_DEVICE_TYPE}-{serial}-{notification_index}",
        "notificationIndex": notification_index,
        "type": "Alarm",
        "deviceType": TEST_DEVICE_TYPE,
        "deviceSerialNumber": serial,
        "status": "ON",
        "alarmLabel": None,
        "originalDate": "2026-10-29",
        "originalTime": "07:30:00.000",
        **fields,
    }


@pytest.fixture
def handler(logged_in: AmazonEchoApi) -> AmazonAlarmHandler:
    """Return the alarm handler of a logged in API."""
    return logged_in._alarm_handler


@pytest.fixture
def session_request(
    mock_json_response: Callable[[dict[str, Any]], AsyncMock],
) -> AsyncMock:
    """Return the session_request mock, with the endpoints naming the API host."""
    return mock_json_response({"alexaApiUrl": TEST_ALEXA_API_URL})


def _alarm_calls(session_request: AsyncMock) -> list[tuple[str, str, Any]]:
    """Return method, URL and payload of the calls to the alarms API."""
    return [
        (
            request.kwargs["method"],
            str(request.kwargs["url"]),
            request.kwargs["input_data"],
        )
        for request in session_request.call_args_list
        if str(request.kwargs["url"]).startswith(ALARMS_URL)
    ]


def _make_alarm(
    handler: AmazonAlarmHandler, raw_data: dict[str, Any] | None = None
) -> AmazonAlarm:
    """Build an AmazonAlarm the way get_alarms does."""
    raw_data = raw_data or _alarm()
    return AmazonAlarm(
        id=raw_data["id"],
        status=raw_data["status"],
        label=None,
        repeat_days=handler._parse_repeat_days(raw_data),
        next_occurrence=None,
        raw_data=raw_data,
    )


@pytest.mark.anyio
async def test_get_alarms(
    handler: AmazonAlarmHandler,
    make_device: Callable[..., AmazonDevice],
    mock_json_response: Callable[[dict[str, Any]], AsyncMock],
) -> None:
    """All alarms of the device are returned, enabled or not, as Amazon sent them."""
    work_alarm = _alarm(
        alarmLabel="Work",
        rRuleData={"recurrenceRules": ["FREQ=WEEKLY;BYDAY=MO"]},
        recurringPattern="XXXX-WXX-1",
    )
    music_alarm = _alarm("idx-2", type="MusicAlarm", status="OFF")
    mock_json_response(
        {
            "notifications": [
                deepcopy(work_alarm),
                music_alarm,
                _alarm("idx-3", serial=TEST_SERIAL_2),
                _alarm("idx-4", type="Timer"),
            ]
        }
    )

    alarms = await handler.get_alarms(make_device(TEST_SERIAL_1))

    assert alarms == [
        AmazonAlarm(
            id=f"{TEST_DEVICE_TYPE}-{TEST_SERIAL_1}-idx-1",
            status="ON",
            label="Work",
            repeat_days=["MO"],
            next_occurrence=datetime(2026, 11, 2, 7, 30, tzinfo=UTC),
            raw_data=work_alarm,
        ),
        AmazonAlarm(
            id=f"{TEST_DEVICE_TYPE}-{TEST_SERIAL_1}-idx-2",
            status="OFF",
            label=None,
            repeat_days=[],
            next_occurrence=datetime(2026, 10, 29, 7, 30, tzinfo=UTC),
            raw_data=music_alarm,
        ),
    ]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        pytest.param({}, [], id="one-off"),
        pytest.param(
            {"recurringPattern": "P1D"},
            ["MO", "TU", "WE", "TH", "FR", "SA", "SU"],
            id="daily",
        ),
        pytest.param(
            {"recurringPattern": "XXXX-WD"},
            ["MO", "TU", "WE", "TH", "FR"],
            id="weekdays",
        ),
        pytest.param(
            {"rRuleData": {"recurrenceRules": ["FREQ=WEEKLY;BYDAY=WE,MO;"]}},
            ["MO", "WE"],
            id="rrule",
        ),
        pytest.param(
            {"rRuleData": {"recurrenceRules": ["FREQ=WEEKLY;INTERVAL=2;BYDAY=MO"]}},
            None,
            id="every-other-week",
        ),
        pytest.param(
            {"rRuleData": {"recurrenceRules": ["FREQ=WEEKLY;BYDAY=MO;COUNT=3"]}},
            None,
            id="limited-count",
        ),
        pytest.param({"recurringPattern": "XXXX-XX-01"}, None, id="unknown"),
        pytest.param(
            {"rRuleData": {"recurrenceRules": ["FREQ=WEEKLY"]}},
            None,
            id="weekly-without-days",
        ),
        pytest.param(
            {"rRuleData": {"recurrenceRules": ["FREQ=WEEKLY;BYDAY=+1MO"]}},
            None,
            id="unknown-day",
        ),
    ],
)
async def test_parse_repeat_days(
    handler: AmazonAlarmHandler,
    fields: dict[str, Any],
    expected: list[str] | None,
) -> None:
    """Repeat days are read from Amazon's recurrence."""
    assert handler._parse_repeat_days(_alarm(**fields)) == expected


@pytest.mark.anyio
async def test_parse_repeat_days_country_weekend(handler: AmazonAlarmHandler) -> None:
    """Weekend alarms repeat on the weekend of the account's country."""
    handler._session_state_data.country_specific_data("https://www.amazon.sa")
    raw_alarm = _alarm(recurringPattern="XXXX-WE")

    assert handler._parse_repeat_days(raw_alarm) == ["FR", "SA"]


@pytest.mark.anyio
async def test_get_alarms_empty_response(
    handler: AmazonAlarmHandler,
    make_device: Callable[..., AmazonDevice],
    mock_json_response: Callable[[dict[str, Any]], AsyncMock],
) -> None:
    """An empty response means no alarms."""
    mock_json_response({})

    assert await handler.get_alarms(make_device(TEST_SERIAL_1)) == []


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("alarm_args", "trigger"),
    [
        pytest.param(
            (SCHEDULED_TIME,),
            {"scheduledTime": "2026-10-29T07:30:00"},
            id="one-off",
        ),
        pytest.param(
            (SCHEDULED_TIME, ["FR", "MO"]),
            {
                "scheduledTime": "2026-10-29T07:30:00",
                "recurrence": {"freq": "WEEKLY", "byDay": ["MO", "FR"], "interval": 1},
            },
            id="weekly",
        ),
        pytest.param(
            (SCHEDULED_TIME, ["MO", "TU", "WE", "TH", "FR", "SA", "SU"]),
            {
                "scheduledTime": "2026-10-29T07:30:00",
                "recurrence": {"freq": "DAILY", "byDay": [], "interval": 1},
            },
            id="daily",
        ),
        pytest.param(
            (FrozenDatetime(2026, 10, 29, 9, 30, tzinfo=timezone(timedelta(hours=2))),),
            {"scheduledTime": "2026-10-29T07:30:00"},
            id="aware-time",
        ),
    ],
)
async def test_create_alarm(
    handler: AmazonAlarmHandler,
    make_device: Callable[..., AmazonDevice],
    session_request: AsyncMock,
    alarm_args: tuple[Any, ...],
    trigger: dict[str, Any],
) -> None:
    """An alarm is created on the Alexa API host, without retries."""
    await handler.create_alarm(make_device(TEST_SERIAL_1), *alarm_args)

    assert _alarm_calls(session_request) == [
        (
            HTTPMethod.POST,
            ALARMS_URL,
            {
                "trigger": trigger,
                "extensions": [],
                "endpointId": f"{TEST_SERIAL_1}@{TEST_DEVICE_TYPE}",
            },
        )
    ]
    kwargs = session_request.call_args.kwargs
    assert kwargs["json_data"] is True
    assert kwargs["fail_fast"] is True
    assert kwargs["extended_headers"] == {
        "Authorization": f"Bearer {TEST_ACCESS_TOKEN}",
        "User-Agent": REQUEST_AGENT["Amazon"],
    }


@pytest.mark.anyio
async def test_create_alarm_invalid_repeat_days(
    handler: AmazonAlarmHandler,
    make_device: Callable[..., AmazonDevice],
    session_request: AsyncMock,
) -> None:
    """Unknown repeat days are rejected before calling Amazon."""
    with pytest.raises(ValueError, match="MONDAY"):
        await handler.create_alarm(
            make_device(TEST_SERIAL_1), SCHEDULED_TIME, ["MONDAY"]
        )

    session_request.assert_not_awaited()


@pytest.mark.anyio
async def test_alexa_api_url_looked_up_once(
    handler: AmazonAlarmHandler,
    make_device: Callable[..., AmazonDevice],
    session_request: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The API host is looked up once, the access token refreshed every time."""
    refresh_data = AsyncMock(return_value=(True, {}))
    monkeypatch.setattr(handler._http_wrapper, "refresh_data", refresh_data)

    await handler.create_alarm(make_device(TEST_SERIAL_1), SCHEDULED_TIME)
    await handler.create_alarm(make_device(TEST_SERIAL_1), SCHEDULED_TIME)

    assert [str(sent.kwargs["url"]) for sent in session_request.call_args_list] == [
        "https://alexa.amazon.com/api/endpoints",
        ALARMS_URL,
        ALARMS_URL,
    ]
    assert refresh_data.await_args_list == [call(REFRESH_ACCESS_TOKEN)] * 2


@pytest.mark.anyio
async def test_alexa_api_url_missing(
    handler: AmazonAlarmHandler,
    make_device: Callable[..., AmazonDevice],
    mock_json_response: Callable[[dict[str, Any]], AsyncMock],
) -> None:
    """Without an Alexa API host no alarm request is sent."""
    session_request = mock_json_response({})

    with pytest.raises(CannotRetrieveData):
        await handler.create_alarm(make_device(TEST_SERIAL_1), SCHEDULED_TIME)

    session_request.assert_awaited_once()


@pytest.mark.anyio
async def test_delete_alarm(
    handler: AmazonAlarmHandler,
    session_request: AsyncMock,
) -> None:
    """Deleting an alarm sends it back to the notifications endpoint."""
    alarm_1 = _make_alarm(handler)

    await handler.delete_alarm(alarm_1)

    session_request.assert_awaited_once_with(
        method=HTTPMethod.DELETE,
        url=URL(f"https://alexa.amazon.com/api/notifications/{alarm_1.id}"),
        input_data=alarm_1.raw_data,
        json_data=True,
    )
