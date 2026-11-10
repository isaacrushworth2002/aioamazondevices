# Copyright 2024 Simone Chemelli and contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the speaker group and room handler and the API calls that use it."""

import json
from collections.abc import Callable
from http import HTTPMethod
from typing import Any
from unittest.mock import AsyncMock

import pytest
from yarl import URL

from aioamazondevices.api import AmazonEchoApi
from aioamazondevices.const.devices import DEVICE_TYPE_SPEAKER_GROUP
from aioamazondevices.const.http import (
    URI_LEMUR_TAIL,
    URI_PHOENIX_GROUP,
    URI_WHA_GROUPS,
)
from aioamazondevices.structures import AmazonDevice, AmazonRoom, AmazonSpeakerGroup

from .const import (
    FIXTURES_DIR,
    TEST_DEVICE_TYPE,
    TEST_SERIAL_1,
    TEST_SERIAL_2,
    TEST_SERIAL_3,
)

# Synthetic fixtures, trimmed to the fields used and shaped like the real Alexa
# responses, with fake ids, serials and names.
SPEAKER_GROUPS_RESPONSE = json.loads(
    (FIXTURES_DIR / "groups" / "speaker_groups.json").read_text()
)
ROOMS_RESPONSE = json.loads((FIXTURES_DIR / "groups" / "rooms.json").read_text())

ROOM_PREFIX = "amzn1.HomeAutomation.ApplianceGroup.AFAKEOWNER00."
ROOM_1_ID = f"{ROOM_PREFIX}00000000-0000-4000-8000-000000000001"
ROOM_2_ID = f"{ROOM_PREFIX}00000000-0000-4000-8000-000000000002"
GROUP_ID = "0123456789abcdef0123456789abcdef"
BRIDGE_IDENTITY_TYPE = "AmazonBridgeIdentity:http://internal.amazon.com/coral/com.amazon.dee.web.coral.model/"

SPEAKER_GROUP = AmazonSpeakerGroup(
    id=GROUP_ID,
    name="Fake Party",
    members=[TEST_SERIAL_1, TEST_SERIAL_2],
    category="USER_CREATED_MRM",
)


GROUP_BODY = {
    "name": "Fake Party",
    "groupType": DEVICE_TYPE_SPEAKER_GROUP,
    "members": [
        {"dsn": TEST_SERIAL_1, "deviceType": TEST_DEVICE_TYPE, "speakerChannel": "all"},
        {"dsn": TEST_SERIAL_2, "deviceType": TEST_DEVICE_TYPE, "speakerChannel": "all"},
    ],
}


def _room_from_fixture(index: int) -> AmazonRoom:
    """Build a room from an entry of the rooms fixture."""
    raw = ROOMS_RESPONSE["applianceGroups"][index]
    return AmazonRoom(raw["groupId"], raw["name"], [], None, raw=raw)


@pytest.mark.anyio
async def test_get_speaker_groups(
    api: AmazonEchoApi, mock_json_response: Callable[[dict[str, Any]], AsyncMock]
) -> None:
    """Speaker groups are returned with their member serials and category."""
    session_request = mock_json_response(SPEAKER_GROUPS_RESPONSE)

    groups = await api.get_speaker_groups()

    assert groups == [
        SPEAKER_GROUP,
        AmazonSpeakerGroup(
            id="fedcba9876543210fedcba9876543210",
            name="Fake Room One",
            members=[TEST_SERIAL_1, TEST_SERIAL_3],
            category="USER_MODIFIED_SPACE_MRM",
        ),
    ]
    session_request.assert_awaited_once_with(
        method=HTTPMethod.GET,
        url=URL.joinpath(api._session_state_data.alexa_website_url, URI_WHA_GROUPS),
    )


@pytest.mark.anyio
async def test_get_speaker_groups_without_groups(
    api: AmazonEchoApi, mock_json_response: Callable[[dict[str, Any]], AsyncMock]
) -> None:
    """A response with no groups returns an empty list."""
    mock_json_response({})

    assert await api.get_speaker_groups() == []


@pytest.mark.anyio
async def test_get_rooms(
    api: AmazonEchoApi, mock_json_response: Callable[[dict[str, Any]], AsyncMock]
) -> None:
    """Only rooms are returned, with their devices and audio default group."""
    session_request = mock_json_response(ROOMS_RESPONSE)
    room_1, room_2, _ = ROOMS_RESPONSE["applianceGroups"]

    rooms = await api.get_rooms()

    assert rooms == [
        AmazonRoom(
            id=ROOM_1_ID,
            name="Fake Room One",
            device_serials=[TEST_SERIAL_1, TEST_SERIAL_2],
            audio_default_group_id=GROUP_ID,
            raw=room_1,
        ),
        AmazonRoom(
            id=ROOM_2_ID,
            name="Fake Room Two",
            device_serials=[TEST_SERIAL_3],
            audio_default_group_id=None,
            raw=room_2,
        ),
    ]
    session_request.assert_awaited_once_with(
        method=HTTPMethod.GET,
        url=URL.joinpath(api._session_state_data.alexa_website_url, URI_PHOENIX_GROUP),
    )


@pytest.mark.anyio
async def test_get_rooms_default_without_id(
    api: AmazonEchoApi, mock_json_response: Callable[[dict[str, Any]], AsyncMock]
) -> None:
    """An audio default without an id is ignored instead of failing the call."""
    raw = {
        **ROOMS_RESPONSE["applianceGroups"][1],
        "defaults": [{"defaultType": "AUDIO"}],
    }
    mock_json_response({"applianceGroups": [raw]})

    rooms = await api.get_rooms()

    assert [room.audio_default_group_id for room in rooms] == [None]


@pytest.mark.anyio
async def test_set_room_audio_default(
    api: AmazonEchoApi, mock_json_response: Callable[[dict[str, Any]], AsyncMock]
) -> None:
    """Setting the default sends the whole room with only its defaults replaced."""
    session_request = mock_json_response({})
    room = _room_from_fixture(1)

    await api.set_room_audio_default(room, SPEAKER_GROUP)

    session_request.assert_awaited_once_with(
        method=HTTPMethod.PUT,
        url=URL.joinpath(api._session_state_data.alexa_website_url, URI_PHOENIX_GROUP)
        / ROOM_2_ID,
        input_data={
            **room.raw,
            "defaults": [
                {
                    "defaultType": "AUDIO",
                    "endpointType": "MRMG",
                    "defaultId": {
                        "__type": BRIDGE_IDENTITY_TYPE,
                        "deviceType": DEVICE_TYPE_SPEAKER_GROUP,
                        "deviceSerialNumber": GROUP_ID,
                    },
                }
            ],
        },
        json_data=True,
    )
    assert room.raw["defaults"] == []


@pytest.mark.anyio
async def test_set_room_audio_default_clear(
    api: AmazonEchoApi, mock_json_response: Callable[[dict[str, Any]], AsyncMock]
) -> None:
    """Passing no group clears the defaults of the room."""
    session_request = mock_json_response({})
    room = _room_from_fixture(0)

    await api.set_room_audio_default(room, None)

    session_request.assert_awaited_once_with(
        method=HTTPMethod.PUT,
        url=URL.joinpath(api._session_state_data.alexa_website_url, URI_PHOENIX_GROUP)
        / ROOM_1_ID,
        input_data={**room.raw, "defaults": []},
        json_data=True,
    )
    assert room.raw["defaults"] != []


@pytest.mark.anyio
async def test_set_room_audio_default_encodes_room_id(
    api: AmazonEchoApi, mock_json_response: Callable[[dict[str, Any]], AsyncMock]
) -> None:
    """The room id is URL encoded in the path."""
    session_request = mock_json_response({})
    room = AmazonRoom("a/b c", "Fake", [], None, raw={"groupId": "a/b c"})

    await api.set_room_audio_default(room, None)

    session_request.assert_awaited_once()
    url = session_request.await_args_list[0].kwargs["url"]
    assert url.raw_path == "/api/phoenix/group/a%2Fb%20c"


@pytest.mark.anyio
async def test_create_speaker_group(
    api: AmazonEchoApi,
    mock_json_response: Callable[[dict[str, Any]], AsyncMock],
    make_device: Callable[..., AmazonDevice],
) -> None:
    """Creating a group posts its name and members."""
    session_request = mock_json_response({})

    await api.create_speaker_group(
        "Fake Party", [make_device(TEST_SERIAL_1), make_device(TEST_SERIAL_2)]
    )

    session_request.assert_awaited_once_with(
        method=HTTPMethod.POST,
        url=URL.joinpath(api._session_state_data.alexa_website_url, URI_WHA_GROUPS),
        input_data=GROUP_BODY,
        json_data=True,
    )


@pytest.mark.anyio
async def test_update_speaker_group(
    api: AmazonEchoApi,
    mock_json_response: Callable[[dict[str, Any]], AsyncMock],
    make_device: Callable[..., AmazonDevice],
) -> None:
    """Updating a group puts its id, name and members."""
    session_request = mock_json_response({})

    await api.update_speaker_group(
        SPEAKER_GROUP,
        "Fake Party",
        [make_device(TEST_SERIAL_1), make_device(TEST_SERIAL_2)],
    )

    session_request.assert_awaited_once_with(
        method=HTTPMethod.PUT,
        url=URL.joinpath(api._session_state_data.alexa_website_url, URI_WHA_GROUPS)
        / GROUP_ID,
        input_data={"id": GROUP_ID, **GROUP_BODY},
        json_data=True,
    )


@pytest.mark.anyio
async def test_delete_speaker_group(
    api: AmazonEchoApi, mock_json_response: Callable[[dict[str, Any]], AsyncMock]
) -> None:
    """Deleting a group sends a delete for its id."""
    session_request = mock_json_response({})

    await api.delete_speaker_group(SPEAKER_GROUP)

    session_request.assert_awaited_once_with(
        method=HTTPMethod.DELETE,
        url=URL.joinpath(api._session_state_data.alexa_website_url, URI_LEMUR_TAIL)
        / GROUP_ID,
    )
