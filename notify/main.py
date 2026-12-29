"""Notifier service.

    python -m notify.main             # reads alerts from Kafka, sends messages
    python -m notify.main --summary   # send the summary of the last 24 hours now

Without TELEGRAM_BOT_TOKEN and TELEGRAM_SUPERVISOR_CHAT_ID in .env, messages are only logged.
"""

from __future__ import annotations

import argparse
import asyncio
import logging

from PIL.Image import Image

from api.bus import KafkaSource
from api.db import make_engine, make_sessionmaker
from api.maps import load_camera_maps
from core.config import Settings, get_settings, load_yaml
from core.logging import setup_logging
from notify.channels import Channel, LogChannel, TelegramChannel
from notify.config import NotifyConfig
from notify.picture import load_floor
from notify.service import Notifier
from notify.store import IncidentStore

logger = logging.getLogger("notify")


def make_channel(settings: Settings) -> Channel:
    token = settings.telegram_bot_token.get_secret_value()
    if token and settings.telegram_supervisor_chat_id:
        return TelegramChannel(token, settings.telegram_api_url)
    logger.warning("Telegram is not set up in .env: messages are only logged")
    return LogChannel()


async def _run(summary_only: bool) -> None:
    settings = get_settings()
    cfg = NotifyConfig.from_dict(load_yaml("configs/notify.yaml"))
    stream = load_yaml("configs/stream.yaml")
    maps, plans, _ = load_camera_maps(stream.get("cameras") or {}, settings.data_path)
    floors = {}
    if cfg.picture and not summary_only:
        # The test scenarios share one plan and one area: load it once.
        done: dict[tuple, Image | None] = {}
        for cam_id, plan in plans.items():
            key = (plan, maps[cam_id].view_bounds_m)
            if key not in done:
                done[key] = load_floor(maps[cam_id], plan)
            if (floor := done[key]) is not None:
                floors[cam_id] = floor
    engine = make_engine(settings.async_database_url)
    channel = make_channel(settings)
    supervisor = settings.telegram_supervisor_chat_id
    notifier = Notifier(
        IncidentStore(make_sessionmaker(engine)),
        channel,
        supervisor,
        settings.telegram_manager_chat_id or supervisor,
        cfg,
        maps,
        floors,
    )
    try:
        if summary_only:
            await notifier.send_summary()
            return
        logger.info("Notifier started (channel=%s)", channel.name)
        await notifier.run(
            lambda: KafkaSource(
                settings.kafka_bootstrap_servers,
                stream["kafka"]["topics"].values(),
                group_id=cfg.consumer_group,
                client_id=cfg.consumer_group,
            )
        )
    finally:
        await channel.close()
        await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Tell people about critical alerts")
    parser.add_argument("--summary", action="store_true", help="send the 24 h summary and stop")
    args = parser.parse_args()
    setup_logging(get_settings().log_level)
    logging.getLogger("httpx").setLevel(logging.WARNING)  # its URLs contain the bot key
    asyncio.run(_run(args.summary))


if __name__ == "__main__":
    main()
