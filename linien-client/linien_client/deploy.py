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
import sys
from pathlib import Path
from typing import Optional, Tuple

import linien_client
from fabric import Connection
from linien_client.exceptions import (
    InvalidServerVersionException,
    ServerNotInstalledException,
)
from linien_common.communication import hash_username_and_password

from .device import Device

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


def find_bundled_server_wheels(
    version: Optional[str] = None,
) -> Optional[Tuple[Path, Path]]:
    """
    Locate bundled `linien-common` and `linien-server` wheels for SSH deployment.

    Searches:
    1. `server_wheels/` inside a PyInstaller bundle (`sys._MEIPASS`)
    2. `server_wheels/` next to `linien_client/deploy.py`
    3. `dist/` in a source repository checkout
    """
    if version is None:
        version = linien_client.__version__.split("+")[0]

    search_dirs = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        search_dirs.append(Path(meipass) / "server_wheels")
    here = Path(__file__).resolve().parent
    search_dirs.append(here / "server_wheels")
    search_dirs.append(here.parent.parent / "dist")
    search_dirs.append(here.parent.parent / "linien-gui" / "server_wheels")

    for directory in search_dirs:
        if not directory.is_dir():
            continue
        common_wheels = sorted(directory.glob(f"linien_common-{version}-*.whl"))
        server_wheels = sorted(directory.glob(f"linien_server-{version}-*.whl"))
        if common_wheels and server_wheels:
            return common_wheels[-1], server_wheels[-1]
    return None


def read_remote_version(
    device: Device, ssh_port: int = 22, out_stream=sys.stdout
) -> str:
    """Read the remote version of linien."""

    if not out_stream:
        # sys.stdout is not available in the pyinstaller build, redirect it to avoid
        # AttributeError: 'NoneType' object has no attribute 'write'
        out_stream = open(os.devnull, "w")

    with Connection(
        device.host,
        user=device.username,
        port=ssh_port,
        connect_kwargs={"password": device.password},
    ) as conn:
        result = conn.run(
            'python3 -c "import linien_server; print(linien_server.__version__);"',
            out_stream=out_stream,
            err_stream=out_stream,
            warn=True,
        )
    if result.ok:
        return result.stdout.strip()
    else:
        raise ServerNotInstalledException()


def start_remote_server(
    device: Device, ssh_port: int = 22, out_stream=sys.stdout
) -> None:
    """Start the remote linien server."""

    if not out_stream:
        # sys.stdout is not available in the pyinstaller build, redirect it to avoid
        # AttributeError: 'NoneType' object has no attribute 'write'
        out_stream = open(os.devnull, "w")

    with Connection(
        device.host,
        user=device.username,
        port=ssh_port,
        connect_kwargs={"password": device.password},
    ) as conn:
        local_version = linien_client.__version__.split("+")[0]
        remote_version = read_remote_version(device, ssh_port).split("+")[0]

        if (local_version != remote_version) and not ("dev" in local_version):
            raise InvalidServerVersionException(local_version, remote_version)

        logger.debug("Sending credentials")
        conn.run(
            'python3 -c "from linien_common.communication import write_hash_to_file;'
            f"write_hash_to_file('{hash_username_and_password(device.username, device.password)}')\"",  # noqa E501
            out_stream=out_stream,
            err_stream=out_stream,
            warn=True,
        )

        logger.debug("Starting server")
        conn.run(
            "linien-server start",
            out_stream=out_stream,
            err_stream=out_stream,
            warn=True,
        )


def install_remote_server(
    device: Device, ssh_port: int = 22, out_stream=sys.stdout
) -> None:
    """
    Install the remote linien server.

    If bundled `linien-common` and `linien-server` wheels matching the local version
    are found, they are uploaded over SSH and installed directly on the RedPitaya.
    Otherwise falls back to installing `linien-server` from PyPI.
    """

    if not out_stream:
        # sys.stdout is not available in the pyinstaller build
        out_stream = open(os.devnull, "w")

    local_version = linien_client.__version__.split("+")[0]
    bundled_wheels = find_bundled_server_wheels(local_version)

    with Connection(
        device.host,
        user=device.username,
        port=ssh_port,
        connect_kwargs={"password": device.password},
    ) as conn:
        if bundled_wheels is not None:
            common_whl, server_whl = bundled_wheels
            remote_dir = "/tmp/linien_wheels"
            remote_common = f"{remote_dir}/{common_whl.name}"
            remote_server = f"{remote_dir}/{server_whl.name}"

            out_stream.write(
                f">> Uploading custom server wheels ({common_whl.name}, "
                f"{server_whl.name})\n"
            )
            conn.run(
                f"mkdir -p {remote_dir}",
                out_stream=out_stream,
                err_stream=out_stream,
                warn=True,
            )
            conn.put(str(common_whl), remote_common)
            conn.put(str(server_whl), remote_server)

            # If dependencies are already present on the RedPitaya (e.g. upgrading
            # from an earlier linien-server), install with --no-deps so pip does not
            # attempt to compile numpy/scipy from source or require internet access.
            deps_check = conn.run(
                'python3 -c "import numpy, scipy, cma, fire, pylpsd, rpyc, pyrp3, '
                'influxdb_client, appdirs"',
                hide=True,
                warn=True,
            )
            if deps_check.ok:
                install_cmd = (
                    "pip3 install --no-cache-dir --no-deps --force-reinstall "
                    f"{remote_common} {remote_server}"
                )
            else:
                install_cmd = (
                    f"pip3 install --no-cache-dir --prefer-binary "
                    f"--find-links {remote_dir} {remote_common} {remote_server}"
                )

            cmds = [
                "linien-server stop",
                "pip3 uninstall linien-server -y",
                "pip3 uninstall linien-common -y",
                install_cmd,
                f"rm -rf {remote_dir}",
            ]
        else:
            cmds = [
                "linien-server stop",
                "pip3 uninstall linien-server -y",
                "pip3 uninstall linien-common -y",
                f"pip3 install linien-server=={local_version} --no-cache-dir",
            ]

        for cmd in cmds:
            out_stream.write(f">> {cmd}\n")
            result = conn.run(
                cmd, out_stream=out_stream, err_stream=out_stream, warn=True
            )
            if result.ok:
                logger.debug(f"Sucesfully executed '{result.command}'")
