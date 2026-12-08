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
import os
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


def _run_mdio_tool(value: str) -> None:
    binary_path = Path(__file__).parent / "mdio-tool"
    try:
        if binary_path.exists() and not os.access(binary_path, os.X_OK):
            os.chmod(binary_path, binary_path.stat().st_mode | 0o111)
        subprocess.run([f"{binary_path}", "w", "eth0", "0x1b", value], check=False)
    except OSError as exc:
        logger.warning(f"Failed to run mdio-tool at {binary_path}: {exc}")


def enable_ethernet_blinking() -> None:
    """
    Enable the blinking of the ethernet LEDs.

    See https://github.com/RedPitaya/RedPitaya/issues/205 for details.
    """
    binary_path = Path(__file__).parent / "mdio-tool"
    logger.info(f"Enabling ethernet blinking with mdio-tool at {binary_path}")
    _run_mdio_tool("0x0f00")


def disable_ethernet_blinking() -> None:
    """
    Disable the blinking of the ethernet LEDs.

    See https://github.com/RedPitaya/RedPitaya/issues/205 for details.
    """
    binary_path = Path(__file__).parent / "mdio-tool"
    logger.info(f"Disabling ethernet blinking with mdio-tool at {binary_path}")
    _run_mdio_tool("0x0000")
