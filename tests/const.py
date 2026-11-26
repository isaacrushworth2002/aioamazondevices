# Copyright 2024 Simone Chemelli and contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared test data constants for aioamazondevices tests."""

from datetime import UTC, datetime, tzinfo
from pathlib import Path

FIXTURES_DIR = Path(__file__).parent / "fixtures"

# A Wednesday, so weekday and weekend rules land on different days.
NOW = datetime(2026, 10, 28, 12, 0, tzinfo=UTC)

TEST_EMAIL = "test@example.com"
TEST_PASSWORD = "password"  # noqa: S105

TEST_SERIAL_1 = "1234"
TEST_SERIAL_2 = "5678"
TEST_SERIAL_3 = "9012"
TEST_SERIAL_GROUP = "GROUP-1"

TEST_CUSTOMER_ID = "CUSTOMER_ID"
TEST_DEVICE_TYPE = "A1B2C3"
TEST_MUSIC_PROVIDER_ID = "AMAZON_MUSIC"

TEST_CSRF = "csrf-token"
TEST_ACCESS_TOKEN = "access-token"  # noqa: S105


class FrozenDatetime(datetime):
    """A datetime whose now() always returns the frozen time, NOW by default."""

    frozen = NOW

    @classmethod
    def now(cls, tz: tzinfo | None = None) -> "FrozenDatetime":
        """Return the frozen time in the given timezone."""
        return cls.fromtimestamp(cls.frozen.timestamp(), tz=tz or UTC)

    def astimezone(self, tz: tzinfo | None = None) -> "FrozenDatetime":
        """Treat UTC as the host's local timezone."""
        return super().astimezone(tz or UTC)
