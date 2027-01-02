"""Writing the activity log goes over the internet; other users must not wait for it."""

import asyncio
import time
from unittest.mock import MagicMock

from app.dependencies import DEMO_USER
from app.services.activity_service import log_activity


def test_a_slow_log_does_not_hold_up_others():
    client = MagicMock()
    client.table.return_value.insert.return_value.execute.side_effect = lambda: time.sleep(0.3)

    async def longest_wait() -> float:
        task, longest = asyncio.create_task(log_activity(client, "a-user", "LOGIN")), 0.0
        while not task.done():
            start = time.perf_counter()
            await asyncio.sleep(0.01)
            longest = max(longest, time.perf_counter() - start)
        return longest

    assert asyncio.run(longest_wait()) < 0.2
    client.table.return_value.insert.return_value.execute.assert_called_once()


def test_the_demo_user_has_no_account_to_log_to():
    client = MagicMock()
    asyncio.run(log_activity(client, DEMO_USER["id"], "EXPORT_REPORT"))
    client.table.assert_not_called()
