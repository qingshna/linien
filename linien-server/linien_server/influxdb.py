# This file is part of Linien and based on redpid.
#
# Copyright (C) 2016-2024 Linien Authors (https://github.com/linien-org/linien#license)
#
# Linien is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# Linien is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with Linien.  If not, see <http://www.gnu.org/licenses/>.

import logging
import math
from threading import Event, Thread
from typing import Any, Optional

from influxdb_client import InfluxDBClient
from influxdb_client.client.write_api import SYNCHRONOUS
from linien_common.communication import ParameterValues
from linien_common.influxdb import InfluxDBCredentials, save_credentials
from linien_server.parameters import Parameters

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


class InfluxDBLogger:
    def __init__(
        self, credentials: InfluxDBCredentials, parameters: Parameters
    ) -> None:
        self._client: Optional[InfluxDBClient] = None
        self.thread: Optional[Thread] = None
        self.parameters: Parameters = parameters
        self.stop_event = Event()
        self.stop_event.set()
        self.credentials = credentials

    @property
    def credentials(self) -> InfluxDBCredentials:
        return self._credentials

    @credentials.setter
    def credentials(self, value: InfluxDBCredentials) -> None:
        self._credentials = value
        save_credentials(value)
        self.update_connection()

    def update_connection(self) -> None:
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None
        self.write_api: Any = None
        try:
            self._client = InfluxDBClient(
                url=self.credentials.url,
                token=self.credentials.token,
                org=self.credentials.org,
            )
            self.write_api = self._client.write_api(write_options=SYNCHRONOUS)
        except Exception:
            logger.exception("Failed to initialize InfluxDB client")

    def is_running(self) -> bool:
        return (
            not self.stop_event.is_set()
            and self.thread is not None
            and self.thread.is_alive()
        )

    def start_logging(self, interval: float) -> None:
        if self.is_running():
            return
        self.update_connection()
        conn_success, message = self.test_connection(self.credentials)
        if conn_success:
            interval = max(0.1, float(interval))
            self.thread = Thread(
                target=self._logging_loop,
                args=(interval,),
                daemon=True,
            )
            self.stop_event.clear()
            self.thread.start()
        else:
            raise ConnectionError(f"Failed to connect to InfluxDB database: {message}")

    def stop_logging(self) -> None:
        self.stop_event.set()
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=2.0)

    def _logging_loop(self, interval: float) -> None:
        while not self.stop_event.is_set():
            data: dict[str, Any] = {}
            for name, param in self.parameters:
                if param.log:
                    val = param.value
                    if name == "signal_stats":
                        if isinstance(val, dict):
                            for stat_name, stat_value in val.items():
                                stat_val = (
                                    stat_value.item()
                                    if hasattr(stat_value, "item")
                                    else stat_value
                                )
                                if stat_val is None or (
                                    isinstance(stat_val, float)
                                    and not math.isfinite(stat_val)
                                ):
                                    continue
                                data[stat_name] = stat_val
                    else:
                        scalar_val = val.item() if hasattr(val, "item") else val
                        if scalar_val is None or (
                            isinstance(scalar_val, float)
                            and not math.isfinite(scalar_val)
                        ):
                            continue
                        data[name] = scalar_val
            if data:
                try:
                    self.write_data(self.credentials, data)
                except Exception:
                    logger.exception("Failed to write data to InfluxDB")
            if self.stop_event.wait(interval):
                break

    def test_connection(self, credentials: InfluxDBCredentials) -> tuple[bool, str]:
        """Write empty data to the server to test the connection"""
        try:
            with InfluxDBClient(
                url=credentials.url,
                token=credentials.token,
                org=credentials.org,
            ) as client:
                health = client.health()
                message = health.message or ""
                success = health.status == "pass"
                if success:
                    client.write_api(write_options=SYNCHRONOUS).write(
                        bucket=credentials.bucket,
                        org=credentials.org,
                        record={
                            "measurement": credentials.measurement,
                            "fields": {},
                        },
                    )
                return success, message
        except Exception as e:
            logger.exception("InfluxDB connection test failed")
            return False, str(e)

    def write_data(
        self, credentials: InfluxDBCredentials, fields: dict[str, ParameterValues]
    ) -> None:
        """Write data to the database"""
        if self.write_api is None:
            raise ConnectionError("InfluxDB client is not initialized")
        self.write_api.write(
            bucket=credentials.bucket,
            org=credentials.org,
            record={
                "measurement": credentials.measurement,
                "fields": fields,
            },
        )
