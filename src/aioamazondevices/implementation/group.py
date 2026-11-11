# Copyright 2024 Simone Chemelli and contributors
# SPDX-License-Identifier: Apache-2.0

"""Speaker groups and rooms module for Amazon devices."""

import copy
from http import HTTPMethod
from typing import Any
from urllib.parse import quote

from yarl import URL

from aioamazondevices.const.devices import DEVICE_TYPE_SPEAKER_GROUP
from aioamazondevices.const.http import (
    URI_LEMUR_TAIL,
    URI_PHOENIX_GROUP,
    URI_WHA_GROUPS,
)
from aioamazondevices.http_wrapper import AmazonHttpWrapper, AmazonSessionStateData
from aioamazondevices.structures import AmazonDevice, AmazonRoom, AmazonSpeakerGroup

ROOM_TYPE = "SPACE"
DEFAULT_TYPE_AUDIO = "AUDIO"
ENDPOINT_TYPE_SPEAKER_GROUP = "MRMG"
BRIDGE_IDENTITY_TYPE = "AmazonBridgeIdentity:http://internal.amazon.com/coral/com.amazon.dee.web.coral.model/"


def _speaker_group_payload(name: str, members: list[AmazonDevice]) -> dict[str, Any]:
    """Build the body to create or update a speaker group."""
    return {
        "name": name,
        "groupType": DEVICE_TYPE_SPEAKER_GROUP,
        "members": [
            {
                "dsn": member.serial_number,
                "deviceType": member.device_type,
                "speakerChannel": "all",
            }
            for member in members
        ],
    }


class AmazonGroupHandler:
    """Class to handle Alexa speaker groups and rooms."""

    def __init__(
        self,
        http_wrapper: AmazonHttpWrapper,
        session_state_data: AmazonSessionStateData,
    ) -> None:
        """Initialize AmazonGroupHandler class."""
        self._session_state_data = session_state_data
        self._http_wrapper = http_wrapper

    async def get_speaker_groups(self) -> list[AmazonSpeakerGroup]:
        """Return the speaker groups."""
        _, raw_resp = await self._http_wrapper.session_request(
            method=HTTPMethod.GET,
            url=URL.joinpath(
                self._session_state_data.alexa_website_url, URI_WHA_GROUPS
            ),
        )
        response_json = await self._http_wrapper.response_to_json(
            raw_resp, "speaker groups"
        )

        return [
            AmazonSpeakerGroup(
                id=group["id"],
                name=group["name"],
                members=[member["dsn"] for member in group.get("members", [])],
                category=group["mrmCategory"],
            )
            for group in response_json.get("groups", [])
        ]

    async def get_rooms(self) -> list[AmazonRoom]:
        """Return the rooms."""
        _, raw_resp = await self._http_wrapper.session_request(
            method=HTTPMethod.GET,
            url=URL.joinpath(
                self._session_state_data.alexa_website_url, URI_PHOENIX_GROUP
            ),
        )
        response_json = await self._http_wrapper.response_to_json(raw_resp, "rooms")

        rooms: list[AmazonRoom] = []
        for room in response_json.get("applianceGroups", []):
            if room.get("type") != ROOM_TYPE:
                continue
            audio_default = next(
                (
                    default["defaultId"]["deviceSerialNumber"]
                    for default in room.get("defaults", [])
                    if default.get("defaultType") == DEFAULT_TYPE_AUDIO
                    and default.get("defaultId", {}).get("deviceSerialNumber")
                ),
                None,
            )
            rooms.append(
                AmazonRoom(
                    id=room["groupId"],
                    name=room["name"],
                    device_serials=[
                        endpoint["deviceSerialNumber"]
                        for endpoint in room.get("dmsEndpoints", [])
                    ],
                    audio_default_group_id=audio_default,
                    raw=room,
                )
            )
        return rooms

    async def set_room_audio_default(
        self, room: AmazonRoom, group: AmazonSpeakerGroup | None
    ) -> None:
        """Set the preferred speakers of a room, or clear them with None.

        Alexa replaces the whole room, so the room is sent back with only its
        defaults changed.
        """
        payload = copy.deepcopy(room.raw)
        payload["defaults"] = (
            []
            if group is None
            else [
                {
                    "defaultType": DEFAULT_TYPE_AUDIO,
                    "endpointType": ENDPOINT_TYPE_SPEAKER_GROUP,
                    "defaultId": {
                        "__type": BRIDGE_IDENTITY_TYPE,
                        "deviceType": DEVICE_TYPE_SPEAKER_GROUP,
                        "deviceSerialNumber": group.id,
                    },
                }
            ]
        )
        await self._http_wrapper.session_request(
            method=HTTPMethod.PUT,
            url=URL.joinpath(
                self._session_state_data.alexa_website_url, URI_PHOENIX_GROUP
            ).joinpath(quote(room.id, safe=""), encoded=True),
            input_data=payload,
            json_data=True,
        )

    async def create_speaker_group(
        self, name: str, members: list[AmazonDevice]
    ) -> None:
        """Create a speaker group.

        Alexa does not return the id of the new group, so list the groups again.
        """
        await self._http_wrapper.session_request(
            method=HTTPMethod.POST,
            url=URL.joinpath(
                self._session_state_data.alexa_website_url, URI_WHA_GROUPS
            ),
            input_data=_speaker_group_payload(name, members),
            json_data=True,
        )

    async def update_speaker_group(
        self, group: AmazonSpeakerGroup, name: str, members: list[AmazonDevice]
    ) -> None:
        """Rename a speaker group and replace its members."""
        await self._http_wrapper.session_request(
            method=HTTPMethod.PUT,
            url=URL.joinpath(self._session_state_data.alexa_website_url, URI_WHA_GROUPS)
            / group.id,
            input_data={"id": group.id, **_speaker_group_payload(name, members)},
            json_data=True,
        )

    async def delete_speaker_group(self, group: AmazonSpeakerGroup) -> None:
        """Delete a speaker group."""
        await self._http_wrapper.session_request(
            method=HTTPMethod.DELETE,
            url=URL.joinpath(self._session_state_data.alexa_website_url, URI_LEMUR_TAIL)
            / group.id,
        )
