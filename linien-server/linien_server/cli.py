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
import shutil
import subprocess
from pathlib import Path
from typing import Optional

import fire

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


def copy_systemd_service_file() -> None:
    """Copy systemd service to /etc/systemd/system."""
    src = Path(__file__).parent / "linien-server.service"
    dst = Path("/etc/systemd/system/linien-server.service")
    shutil.copyfile(src, dst)
    logger.debug("Copied linien-server.service to /etc/systemd/system")


def copy_modbus_systemd_service_file() -> None:
    """Copy Modbus-RTU bridge systemd service to /etc/systemd/system."""
    src = Path(__file__).parent / "linien-modbus-bridge.service"
    dst = Path("/etc/systemd/system/linien-modbus-bridge.service")
    shutil.copyfile(src, dst)
    logger.debug("Copied linien-modbus-bridge.service to /etc/systemd/system")


def ensure_default_auth_hash(username: str = "root", password: str = "root") -> None:
    """Create default RPyC auth hash file if missing so local bridge can authenticate offline."""
    try:
        from linien_common.communication import (
            HASH_FILE_NAME,
            hash_username_and_password,
            write_hash_to_file,
        )
        from linien_common.config import USER_DATA_PATH

        hash_file = USER_DATA_PATH / HASH_FILE_NAME
        if not hash_file.exists():
            write_hash_to_file(hash_username_and_password(username, password))
            logger.info("Created default authentication hash at %s", hash_file)
    except Exception:
        logger.exception("Failed to ensure default authentication hash")


class LinienServerCLI:
    def version(self) -> str:
        """Return the version of the Linien server."""
        from linien_server import __version__

        return __version__

    def start(self) -> None:
        """Start the Linien server as a systemd service."""
        copy_systemd_service_file()
        logger.info("Starting Linien server")
        subprocess.run(["systemctl", "start", "linien-server.service"])
        logger.info("Started Linien server")

    def stop(self) -> None:
        """Stop the Linien server running as a systemd service."""
        logger.info("Stopping Linien server")
        subprocess.run(["systemctl", "stop", "linien-server.service"])
        logger.info("Stopped Linien server")

    def status(self) -> None:
        """Check the status of the Linien server."""
        subprocess.run(["journalctl", "-u", "linien-server.service"])

    def run(self, fake: bool = False, host: Optional[str] = None) -> None:
        """
        Run the Linien server.

        Args:
            fake: Whether to run a fake server.
            host: The hostname of the Red Pitaya.
        """
        from linien_common.communication import (
            no_authenticator,
            username_and_password_authenticator,
        )
        from linien_server import mdio_tool
        from linien_server.server import (
            FakeRedPitayaControlService,
            RedPitayaControlService,
            run_threaded_server,
        )

        if fake:
            control = FakeRedPitayaControlService()
        else:
            control = RedPitayaControlService(host=host)

        if fake or host:
            authenticator = no_authenticator
        else:
            ensure_default_auth_hash()
            authenticator = username_and_password_authenticator

        try:
            if not (fake or host):  # only available on RP
                mdio_tool.disable_ethernet_blinking()
            run_threaded_server(control, authenticator=authenticator)
        finally:
            if not (fake or host):  # only available on RP
                mdio_tool.enable_ethernet_blinking()

    def enable(self) -> None:
        """Enable the Linien server to start on boot."""
        copy_systemd_service_file()
        logger.info("Enabling Linien server")
        subprocess.run(["systemctl", "enable", "linien-server.service"])
        logger.info("Enabled Linien server")

    def disable(self) -> None:
        """Disable the Linien server from starting on boot."""
        logger.info("Disabling Linien server")
        subprocess.run(["systemctl", "disable", "linien-server.service"])
        logger.info("Disabled Linien server")

    def modbus(
        self,
        port: str = "/dev/ttyUSB0",
        baudrate: int = 115200,
        slave_id: int = 1,
        parity: str = "N",
        stopbits: int = 1,
        rs485_rts: bool = False,
        gpio_mirror: bool = True,
        username: str = "root",
        password: str = "root",
        rp_host: str = "127.0.0.1",
    ) -> None:
        """Run the RS485 Modbus-RTU slave bridge in the foreground."""
        from linien_server.modbus_bridge import run_modbus_bridge

        ensure_default_auth_hash(username, password)
        run_modbus_bridge(
            port=port,
            baudrate=int(baudrate),
            slave_id=int(slave_id),
            parity=str(parity),
            stopbits=int(stopbits),
            rs485_rts=bool(int(rs485_rts))
            if isinstance(rs485_rts, (str, int))
            else bool(rs485_rts),
            gpio_mirror=bool(int(gpio_mirror))
            if isinstance(gpio_mirror, (str, int))
            else bool(gpio_mirror),
            username=username,
            password=password,
            rp_host=rp_host,
        )

    def start_modbus(self) -> None:
        """Start the Linien Modbus-RTU bridge as a systemd service."""
        copy_modbus_systemd_service_file()
        subprocess.run(["systemctl", "daemon-reload"])
        subprocess.run(["systemctl", "start", "linien-modbus-bridge.service"])

    def stop_modbus(self) -> None:
        """Stop the Linien Modbus-RTU bridge systemd service."""
        subprocess.run(["systemctl", "stop", "linien-modbus-bridge.service"])

    def enable_modbus(self) -> None:
        """Enable the Linien Modbus-RTU bridge to start on boot."""
        copy_modbus_systemd_service_file()
        subprocess.run(["systemctl", "daemon-reload"])
        subprocess.run(["systemctl", "enable", "linien-modbus-bridge.service"])

    def disable_modbus(self) -> None:
        """Disable the Linien Modbus-RTU bridge from starting on boot."""
        subprocess.run(["systemctl", "disable", "linien-modbus-bridge.service"])

    def status_modbus(self) -> None:
        """Check logs of the Linien Modbus-RTU bridge service."""
        subprocess.run(
            ["journalctl", "-u", "linien-modbus-bridge.service", "-n", "50", "--no-pager"]
        )


def main() -> None:
    fire.Fire(LinienServerCLI)


if __name__ == "__main__":
    main()
