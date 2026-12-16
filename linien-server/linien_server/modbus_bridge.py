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

"""RS485 Modbus-RTU slave bridge for integrating Linien with laser controllers."""

import logging
import struct
import time
from typing import Any, Optional, Protocol

import rpyc
from linien_common.common import LockLineNotFoundException
from linien_common.communication import hash_username_and_password, pack, unpack
from linien_common.config import SERVER_PORT

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Modbus Function Codes
FC_READ_HOLDING_REGISTERS = 0x03
FC_READ_INPUT_REGISTERS = 0x04
FC_WRITE_SINGLE_REGISTER = 0x06
FC_WRITE_MULTIPLE_REGISTERS = 0x10

# Modbus Exception Codes
EX_ILLEGAL_FUNCTION = 0x01
EX_ILLEGAL_DATA_ADDRESS = 0x02
EX_ILLEGAL_DATA_VALUE = 0x03
EX_SLAVE_DEVICE_FAILURE = 0x04

# Lock State Enum (Input 0x0000 / Holding Mirror 0x0002)
STATE_IDLE = 0
STATE_LOCKING = 1
STATE_LOCKED = 2
STATE_LOCKED_WATCHING = 3
STATE_RELOCKING = 4
STATE_FAILED = 5

# Last Command Error Code (Input 0x0008)
ERR_OK = 0
ERR_BUSY = 1
ERR_LINE_NOT_FOUND = 2
ERR_RUNTIME = 3
ERR_DISCONNECTED = 4

# Command Values (Holding 0x0001)
CMD_NONE = 0
CMD_AUTO_LOCK = 1
CMD_STOP_LOCK = 2
CMD_SAVE_PARAMS = 3
CMD_RESET_FAILED = 4

# Input Register Addresses (0x0000 - 0x000A)
INPUT_REG_STATE = 0x0000
INPUT_REG_FLAGS = 0x0001
INPUT_REG_LOST_COUNT = 0x0002
INPUT_REG_CONTROL_MEAN_MV = 0x0003
INPUT_REG_CONTROL_STD = 0x0004
INPUT_REG_ERROR_MEAN = 0x0005
INPUT_REG_ERROR_STD = 0x0006
INPUT_REG_SLOW_MEAN_MV = 0x0007
INPUT_REG_LAST_ERROR = 0x0008
INPUT_REG_DETECTED_X0 = 0x0009
INPUT_REG_DETECTED_X1 = 0x000A
INPUT_REG_MAX = 0x000A

# Holding Register Addresses
HOLDING_REG_COMMAND = 0x0001
HOLDING_REG_MIRROR_STATE = 0x0002
HOLDING_REG_MIRROR_LOST_COUNT = 0x0003
HOLDING_REG_MIRROR_CONTROL_MV = 0x0004
HOLDING_REG_MIRROR_ERROR_STD = 0x0005
HOLDING_REG_PID_P = 0x0010
HOLDING_REG_PID_I = 0x0011
HOLDING_REG_PID_D = 0x0012
HOLDING_REG_WATCH_LOCK = 0x0013
HOLDING_REG_WATCH_REDETECT = 0x0014
HOLDING_REG_WATCH_JUMP_MV = 0x0015
HOLDING_REG_WATCH_ERROR_PCT = 0x0016
HOLDING_REG_WATCH_EDGE_MV = 0x0017
HOLDING_REG_WATCH_N_FRAMES = 0x0018
HOLDING_REG_SWEEP_CENTER_MV = 0x0019
HOLDING_REG_SWEEP_AMPLITUDE_MV = 0x001A
HOLDING_REG_GPIO_MIRROR = 0x001B

READABLE_HOLDING_REGS = {
    HOLDING_REG_COMMAND,
    HOLDING_REG_MIRROR_STATE,
    HOLDING_REG_MIRROR_LOST_COUNT,
    HOLDING_REG_MIRROR_CONTROL_MV,
    HOLDING_REG_MIRROR_ERROR_STD,
    HOLDING_REG_PID_P,
    HOLDING_REG_PID_I,
    HOLDING_REG_PID_D,
    HOLDING_REG_WATCH_LOCK,
    HOLDING_REG_WATCH_REDETECT,
    HOLDING_REG_WATCH_JUMP_MV,
    HOLDING_REG_WATCH_ERROR_PCT,
    HOLDING_REG_WATCH_EDGE_MV,
    HOLDING_REG_WATCH_N_FRAMES,
    HOLDING_REG_SWEEP_CENTER_MV,
    HOLDING_REG_SWEEP_AMPLITUDE_MV,
    HOLDING_REG_GPIO_MIRROR,
}

WRITABLE_HOLDING_REGS = {
    HOLDING_REG_COMMAND,
    HOLDING_REG_PID_P,
    HOLDING_REG_PID_I,
    HOLDING_REG_PID_D,
    HOLDING_REG_WATCH_LOCK,
    HOLDING_REG_WATCH_REDETECT,
    HOLDING_REG_WATCH_JUMP_MV,
    HOLDING_REG_WATCH_ERROR_PCT,
    HOLDING_REG_WATCH_EDGE_MV,
    HOLDING_REG_WATCH_N_FRAMES,
    HOLDING_REG_SWEEP_CENTER_MV,
    HOLDING_REG_SWEEP_AMPLITUDE_MV,
    HOLDING_REG_GPIO_MIRROR,
}

HARDWARE_WRITE_REGS = {
    HOLDING_REG_PID_P,
    HOLDING_REG_PID_I,
    HOLDING_REG_PID_D,
    HOLDING_REG_SWEEP_CENTER_MV,
    HOLDING_REG_SWEEP_AMPLITUDE_MV,
}


def crc16_modbus(data: bytes) -> int:
    """Calculate standard Modbus-RTU CRC-16 (poly 0xA001, init 0xFFFF)."""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 0x0001:
                crc = (crc >> 1) ^ 0xA001
            else:
                crc >>= 1
    return crc & 0xFFFF


def append_crc(data: bytes) -> bytes:
    """Append little-endian Modbus CRC-16 to PDU+address bytes."""
    return data + struct.pack("<H", crc16_modbus(data))


def verify_crc(frame: bytes) -> bool:
    """Return True if frame is at least 4 bytes long and has valid Modbus CRC-16."""
    if len(frame) < 4:
        return False
    expected = crc16_modbus(frame[:-2])
    actual = struct.unpack("<H", frame[-2:])[0]
    return expected == actual


def _to_u16(val: float) -> int:
    """Clamp signed/unsigned integer into 16-bit two's complement unsigned word."""
    iv = int(round(val))
    if iv < -32768:
        iv = -32768
    elif iv > 65535:
        iv = 65535
    return iv & 0xFFFF


def _to_i16(raw: int) -> int:
    """Convert 16-bit unsigned register word to signed int16 (-32768..32767)."""
    raw &= 0xFFFF
    return raw - 0x10000 if raw >= 0x8000 else raw


class LinienBackend(Protocol):
    def is_connected(self) -> bool: ...
    def get_param(self, name: str) -> Any: ...
    def set_param(self, name: str, value: Any) -> None: ...
    def write_registers(self) -> None: ...
    def start_autolock_auto(self) -> tuple[int, int]: ...
    def stop_lock(self) -> None: ...
    def save_parameters(self) -> None: ...
    def get_logging_status(self) -> bool: ...


class _LocalAuthService(rpyc.Service):
    def __init__(self, username: str, password: str) -> None:
        super().__init__()
        self.exposed_uuid = "modbus_bridge"
        self.auth_hash = hash_username_and_password(username, password).encode("utf-8")

    def _connect(self, channel: Any, config: Any) -> Any:
        channel.stream.sock.send(self.auth_hash)
        return super()._connect(channel, config)


class LocalLinienBackend:
    """Connects to local `linien-server` via RPyC over 127.0.0.1."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = SERVER_PORT,
        username: str = "root",
        password: str = "root",
    ) -> None:
        self.host = host
        self.port = port
        self.username = username
        self.password = password
        self.conn: Optional[rpyc.Connection] = None

    def ensure_connected(self) -> rpyc.Connection:
        if self.conn is not None and not self.conn.closed:
            return self.conn
        self.conn = rpyc.connect(
            self.host,
            self.port,
            service=_LocalAuthService(self.username, self.password),
            config={"allow_pickle": True, "sync_request_timeout": 15},
        )
        logger.info("Connected to local linien-server at %s:%s", self.host, self.port)
        return self.conn

    def disconnect(self) -> None:
        if self.conn is not None:
            try:
                self.conn.close()
            except Exception:
                pass
            self.conn = None

    def is_connected(self) -> bool:
        try:
            self.ensure_connected()
            return True
        except Exception:
            self.disconnect()
            return False

    def get_param(self, name: str) -> Any:
        try:
            conn = self.ensure_connected()
            return unpack(conn.root.exposed_get_param(name))
        except Exception:
            self.disconnect()
            raise

    def set_param(self, name: str, value: Any) -> None:
        try:
            conn = self.ensure_connected()
            conn.root.exposed_set_param(name, pack(value))
        except Exception:
            self.disconnect()
            raise

    def write_registers(self) -> None:
        try:
            conn = self.ensure_connected()
            conn.root.exposed_write_registers()
        except Exception:
            self.disconnect()
            raise

    def start_autolock_auto(self) -> tuple[int, int]:
        try:
            conn = self.ensure_connected()
            res = conn.root.exposed_start_autolock_auto()
            return int(res[0]), int(res[1])
        except Exception:
            self.disconnect()
            raise

    def stop_lock(self) -> None:
        try:
            conn = self.ensure_connected()
            conn.root.exposed_set_param("fetch_additional_signals", pack(True))
            conn.root.exposed_set_param("autolock_detected_line", pack(None))
            while True:
                task = unpack(conn.root.exposed_get_param("task"))
                if task is None:
                    break
                task.stop()
                if unpack(conn.root.exposed_get_param("task")) is task:
                    conn.root.exposed_set_param("task", pack(None))
            conn.root.exposed_start_sweep()
        except Exception:
            self.disconnect()
            raise

    def save_parameters(self) -> None:
        try:
            conn = self.ensure_connected()
            conn.root.exposed_save_parameters()
        except Exception:
            self.disconnect()
            raise

    def get_logging_status(self) -> bool:
        try:
            conn = self.ensure_connected()
            return bool(conn.root.exposed_get_logging_status())
        except Exception:
            self.disconnect()
            raise


class ModbusRTUSlave:
    """Pure-Python Modbus-RTU slave mapping Linien server controls & status."""

    def __init__(
        self,
        backend: LinienBackend,
        slave_id: int = 1,
        gpio_mirror: bool = True,
    ) -> None:
        if not (1 <= slave_id <= 247):
            raise ValueError(f"Modbus slave ID must be in [1, 247], got {slave_id}")
        self.backend = backend
        self.slave_id = slave_id
        self.gpio_mirror = gpio_mirror
        self.last_error = ERR_OK
        self._last_gpio_bits: Optional[int] = None

    def get_state_code(self) -> int:
        locked = bool(self.backend.get_param("lock"))
        running = bool(self.backend.get_param("autolock_running"))
        watching = bool(self.backend.get_param("autolock_watching"))
        retrying = bool(self.backend.get_param("autolock_retrying"))
        failed = bool(self.backend.get_param("autolock_failed"))

        if failed:
            return STATE_FAILED
        if running and watching and locked:
            return STATE_LOCKED_WATCHING
        if running and retrying and not locked:
            return STATE_RELOCKING
        if running and not locked:
            return STATE_LOCKING
        if locked:
            return STATE_LOCKED
        return STATE_IDLE

    def sync_gpio(self) -> None:
        """Optionally mirror lock/relock state onto RedPitaya E1 DIO0_P & DIO1_P."""
        if not self.gpio_mirror:
            return
        try:
            state = self.get_state_code()
            bits = 0
            if state in (STATE_LOCKED, STATE_LOCKED_WATCHING):
                bits |= 0b00000001  # DIO0_P = HIGH (locked)
            if state in (STATE_RELOCKING, STATE_FAILED):
                bits |= 0b00000010  # DIO1_P = HIGH (relocking / fault)
            if bits != self._last_gpio_bits and self.backend.get_param("gpio_p_out") != bits:
                self.backend.set_param("gpio_p_out", bits)
                self.backend.write_registers()
            self._last_gpio_bits = bits
        except Exception:
            self._last_gpio_bits = None

    def _exception_response(self, fc: int, exc_code: int) -> bytes:
        return append_crc(bytes([self.slave_id, fc | 0x80, exc_code]))

    def _read_input_register(self, addr: int) -> int:
        if addr == INPUT_REG_STATE:
            return self.get_state_code()
        if addr == INPUT_REG_FLAGS:
            locked = bool(self.backend.get_param("lock"))
            running = bool(self.backend.get_param("autolock_running"))
            watching = bool(self.backend.get_param("autolock_watching"))
            retrying = bool(self.backend.get_param("autolock_retrying"))
            failed = bool(self.backend.get_param("autolock_failed"))
            logging_active = self.backend.get_logging_status()
            flags = (
                (int(locked) << 0)
                | (int(running) << 1)
                | (int(watching) << 2)
                | (int(retrying) << 3)
                | (int(failed) << 4)
                | (int(logging_active) << 5)
                | (1 << 6)  # bit 6: server_ready
            )
            return flags
        if addr == INPUT_REG_LOST_COUNT:
            return min(65535, max(0, int(self.backend.get_param("autolock_lost_count"))))
        if addr in (
            INPUT_REG_CONTROL_MEAN_MV,
            INPUT_REG_CONTROL_STD,
            INPUT_REG_ERROR_MEAN,
            INPUT_REG_ERROR_STD,
            INPUT_REG_SLOW_MEAN_MV,
        ):
            stats = self.backend.get_param("signal_stats") or {}
            if addr == INPUT_REG_CONTROL_MEAN_MV:
                return _to_u16(float(stats.get("control_signal_mean", 0.0)) / 8192.0 * 1000.0)
            if addr == INPUT_REG_CONTROL_STD:
                return min(65535, max(0, int(round(float(stats.get("control_signal_std", 0.0))))))
            if addr == INPUT_REG_ERROR_MEAN:
                val = stats.get("error_signal_mean", stats.get("error_signal_1_mean", 0.0))
                return _to_u16(float(val))
            if addr == INPUT_REG_ERROR_STD:
                val = stats.get("error_signal_std", stats.get("error_signal_1_std", 0.0))
                return min(65535, max(0, int(round(float(val)))))
            if addr == INPUT_REG_SLOW_MEAN_MV:
                return _to_u16(float(stats.get("slow_control_signal_mean", 0.0)) / 8192.0 * 1000.0)
        if addr == INPUT_REG_LAST_ERROR:
            return self.last_error
        if addr in (INPUT_REG_DETECTED_X0, INPUT_REG_DETECTED_X1):
            detected = self.backend.get_param("autolock_detected_line")
            if detected is None or len(detected) < 2:
                return 0
            idx = 0 if addr == INPUT_REG_DETECTED_X0 else 1
            return min(65535, max(0, int(detected[idx])))
        raise KeyError(addr)

    def _read_holding_register(self, addr: int) -> int:
        if addr == HOLDING_REG_COMMAND:
            return CMD_NONE
        if addr == HOLDING_REG_MIRROR_STATE:
            return self._read_input_register(INPUT_REG_STATE)
        if addr == HOLDING_REG_MIRROR_LOST_COUNT:
            return self._read_input_register(INPUT_REG_LOST_COUNT)
        if addr == HOLDING_REG_MIRROR_CONTROL_MV:
            return self._read_input_register(INPUT_REG_CONTROL_MEAN_MV)
        if addr == HOLDING_REG_MIRROR_ERROR_STD:
            return self._read_input_register(INPUT_REG_ERROR_STD)
        if addr == HOLDING_REG_PID_P:
            return int(self.backend.get_param("p"))
        if addr == HOLDING_REG_PID_I:
            return int(self.backend.get_param("i"))
        if addr == HOLDING_REG_PID_D:
            return int(self.backend.get_param("d"))
        if addr == HOLDING_REG_WATCH_LOCK:
            return int(bool(self.backend.get_param("watch_lock")))
        if addr == HOLDING_REG_WATCH_REDETECT:
            return int(bool(self.backend.get_param("watch_lock_redetect_line")))
        if addr == HOLDING_REG_WATCH_JUMP_MV:
            return int(round(float(self.backend.get_param("watch_lock_threshold")) * 1000.0))
        if addr == HOLDING_REG_WATCH_ERROR_PCT:
            return int(round(float(self.backend.get_param("watch_lock_error_threshold")) * 100.0))
        if addr == HOLDING_REG_WATCH_EDGE_MV:
            return int(round(float(self.backend.get_param("watch_lock_edge_threshold")) * 1000.0))
        if addr == HOLDING_REG_WATCH_N_FRAMES:
            return int(self.backend.get_param("watch_lock_n_frames"))
        if addr == HOLDING_REG_SWEEP_CENTER_MV:
            return _to_u16(float(self.backend.get_param("sweep_center")) * 1000.0)
        if addr == HOLDING_REG_SWEEP_AMPLITUDE_MV:
            return int(round(float(self.backend.get_param("sweep_amplitude")) * 1000.0))
        if addr == HOLDING_REG_GPIO_MIRROR:
            return int(self.gpio_mirror)
        raise KeyError(addr)

    def _validate_holding_write(self, addr: int, raw_value: int) -> None:
        if addr not in WRITABLE_HOLDING_REGS:
            raise KeyError(addr)
        if addr == HOLDING_REG_COMMAND:
            if raw_value not in (
                CMD_NONE,
                CMD_AUTO_LOCK,
                CMD_STOP_LOCK,
                CMD_SAVE_PARAMS,
                CMD_RESET_FAILED,
            ):
                raise ValueError(f"Unsupported command {raw_value}")
        elif addr in (HOLDING_REG_PID_P, HOLDING_REG_PID_I, HOLDING_REG_PID_D):
            if not (0 <= raw_value <= 8191):
                raise ValueError(f"PID parameter out of [0, 8191]: {raw_value}")
        elif addr in (
            HOLDING_REG_WATCH_LOCK,
            HOLDING_REG_WATCH_REDETECT,
            HOLDING_REG_GPIO_MIRROR,
        ):
            if raw_value not in (0, 1):
                raise ValueError(f"Boolean register expects 0 or 1, got {raw_value}")
        elif addr == HOLDING_REG_WATCH_JUMP_MV:
            if not (0 <= raw_value <= 2000):
                raise ValueError(f"Jump threshold mV out of [0, 2000]: {raw_value}")
        elif addr == HOLDING_REG_WATCH_ERROR_PCT:
            if not (0 <= raw_value <= 500):
                raise ValueError(f"Error threshold % out of [0, 500]: {raw_value}")
        elif addr == HOLDING_REG_WATCH_EDGE_MV:
            if not (0 <= raw_value <= 1000):
                raise ValueError(f"Edge threshold mV out of [0, 1000]: {raw_value}")
        elif addr == HOLDING_REG_WATCH_N_FRAMES:
            if not (1 <= raw_value <= 50):
                raise ValueError(f"Watch frames out of [1, 50]: {raw_value}")
        elif addr == HOLDING_REG_SWEEP_CENTER_MV:
            signed_mv = _to_i16(raw_value)
            if not (-1000 <= signed_mv <= 1000):
                raise ValueError(f"Sweep center mV out of [-1000, 1000]: {signed_mv}")
        elif addr == HOLDING_REG_SWEEP_AMPLITUDE_MV:
            if not (1 <= raw_value <= 1000):
                raise ValueError(f"Sweep amplitude mV out of [1, 1000]: {raw_value}")

    def _apply_holding_write(self, addr: int, raw_value: int) -> None:
        if addr == HOLDING_REG_COMMAND:
            if raw_value == CMD_NONE:
                return
            if raw_value == CMD_AUTO_LOCK:
                if self.backend.get_param("autolock_failed"):
                    self.backend.set_param("autolock_failed", False)
                if self.backend.get_param("lock") or self.backend.get_param("autolock_running"):
                    self.last_error = ERR_OK
                    return
                self.backend.start_autolock_auto()
                self.last_error = ERR_OK
            elif raw_value == CMD_STOP_LOCK:
                self.backend.stop_lock()
                self.last_error = ERR_OK
            elif raw_value == CMD_SAVE_PARAMS:
                self.backend.save_parameters()
                self.last_error = ERR_OK
            elif raw_value == CMD_RESET_FAILED:
                self.backend.set_param("autolock_failed", False)
                self.last_error = ERR_OK
            return

        if addr == HOLDING_REG_PID_P:
            self.backend.set_param("p", raw_value)
        elif addr == HOLDING_REG_PID_I:
            self.backend.set_param("i", raw_value)
        elif addr == HOLDING_REG_PID_D:
            self.backend.set_param("d", raw_value)
        elif addr == HOLDING_REG_WATCH_LOCK:
            self.backend.set_param("watch_lock", bool(raw_value))
        elif addr == HOLDING_REG_WATCH_REDETECT:
            self.backend.set_param("watch_lock_redetect_line", bool(raw_value))
        elif addr == HOLDING_REG_WATCH_JUMP_MV:
            self.backend.set_param("watch_lock_threshold", raw_value / 1000.0)
        elif addr == HOLDING_REG_WATCH_ERROR_PCT:
            self.backend.set_param("watch_lock_error_threshold", raw_value / 100.0)
        elif addr == HOLDING_REG_WATCH_EDGE_MV:
            self.backend.set_param("watch_lock_edge_threshold", raw_value / 1000.0)
        elif addr == HOLDING_REG_WATCH_N_FRAMES:
            self.backend.set_param("watch_lock_n_frames", raw_value)
        elif addr == HOLDING_REG_SWEEP_CENTER_MV:
            self.backend.set_param("sweep_center", _to_i16(raw_value) / 1000.0)
        elif addr == HOLDING_REG_SWEEP_AMPLITUDE_MV:
            self.backend.set_param("sweep_amplitude", raw_value / 1000.0)
        elif addr == HOLDING_REG_GPIO_MIRROR:
            self.gpio_mirror = bool(raw_value)
            if not self.gpio_mirror:
                self._last_gpio_bits = None

    def handle_frame(self, frame: bytes) -> Optional[bytes]:
        """Process a single Modbus-RTU request frame and return the response bytes."""
        if len(frame) < 4 or not verify_crc(frame):
            return None
        if frame[0] != self.slave_id:
            return None

        fc = frame[1]
        pdu = frame[2:-2]

        if fc in (FC_READ_HOLDING_REGISTERS, FC_READ_INPUT_REGISTERS):
            if len(pdu) != 4:
                return self._exception_response(fc, EX_ILLEGAL_DATA_VALUE)
            start_addr, count = struct.unpack(">HH", pdu)
            if not (1 <= count <= 125):
                return self._exception_response(fc, EX_ILLEGAL_DATA_VALUE)

            addrs = list(range(start_addr, start_addr + count))
            if fc == FC_READ_INPUT_REGISTERS:
                if any(a > INPUT_REG_MAX for a in addrs):
                    return self._exception_response(fc, EX_ILLEGAL_DATA_ADDRESS)
            else:
                if any(a not in READABLE_HOLDING_REGS for a in addrs):
                    return self._exception_response(fc, EX_ILLEGAL_DATA_ADDRESS)

            try:
                values = [
                    (
                        self._read_input_register(a)
                        if fc == FC_READ_INPUT_REGISTERS
                        else self._read_holding_register(a)
                    )
                    for a in addrs
                ]
                self.last_error = (
                    ERR_OK if self.last_error == ERR_DISCONNECTED else self.last_error
                )
            except Exception as exc:
                logger.warning("Modbus read failed: %s", exc)
                self.last_error = ERR_DISCONNECTED
                return self._exception_response(fc, EX_SLAVE_DEVICE_FAILURE)

            payload = struct.pack(f">{len(values)}H", *values)
            return append_crc(bytes([self.slave_id, fc, len(payload)]) + payload)

        if fc == FC_WRITE_SINGLE_REGISTER:
            if len(pdu) != 4:
                return self._exception_response(fc, EX_ILLEGAL_DATA_VALUE)
            addr, raw_value = struct.unpack(">HH", pdu)
            if addr not in WRITABLE_HOLDING_REGS:
                return self._exception_response(fc, EX_ILLEGAL_DATA_ADDRESS)
            try:
                self._validate_holding_write(addr, raw_value)
            except ValueError:
                return self._exception_response(fc, EX_ILLEGAL_DATA_VALUE)

            try:
                self._apply_holding_write(addr, raw_value)
                if addr in HARDWARE_WRITE_REGS:
                    self.backend.write_registers()
            except Exception as exc:
                logger.warning("Modbus single write failed at 0x%04x: %s", addr, exc)
                if (
                    isinstance(exc, LockLineNotFoundException)
                    or "LockLineNotFoundException" in repr(exc)
                ):
                    self.last_error = ERR_LINE_NOT_FOUND
                else:
                    self.last_error = ERR_RUNTIME
                return self._exception_response(fc, EX_SLAVE_DEVICE_FAILURE)

            return append_crc(bytes([self.slave_id, fc]) + pdu)

        if fc == FC_WRITE_MULTIPLE_REGISTERS:
            if len(pdu) < 5:
                return self._exception_response(fc, EX_ILLEGAL_DATA_VALUE)
            start_addr, count, byte_count = struct.unpack(">HHB", pdu[:5])
            if (
                not (1 <= count <= 123)
                or byte_count != 2 * count
                or len(pdu) != 5 + byte_count
            ):
                return self._exception_response(fc, EX_ILLEGAL_DATA_VALUE)

            values = list(struct.unpack(f">{count}H", pdu[5:]))
            pairs = [(start_addr + i, values[i]) for i in range(count)]

            for addr, raw_value in pairs:
                if addr not in WRITABLE_HOLDING_REGS:
                    return self._exception_response(fc, EX_ILLEGAL_DATA_ADDRESS)
                try:
                    self._validate_holding_write(addr, raw_value)
                except ValueError:
                    return self._exception_response(fc, EX_ILLEGAL_DATA_VALUE)

            try:
                need_hw_write = False
                for addr, raw_value in pairs:
                    self._apply_holding_write(addr, raw_value)
                    if addr in HARDWARE_WRITE_REGS:
                        need_hw_write = True
                if need_hw_write:
                    self.backend.write_registers()
            except Exception as exc:
                logger.warning("Modbus multi write failed: %s", exc)
                if (
                    isinstance(exc, LockLineNotFoundException)
                    or "LockLineNotFoundException" in repr(exc)
                ):
                    self.last_error = ERR_LINE_NOT_FOUND
                else:
                    self.last_error = ERR_RUNTIME
                return self._exception_response(fc, EX_SLAVE_DEVICE_FAILURE)

            return append_crc(
                bytes([self.slave_id, fc]) + struct.pack(">HH", start_addr, count)
            )

        return self._exception_response(fc, EX_ILLEGAL_FUNCTION)


def extract_rtu_frame(buf: bytearray, slave_id: int) -> Optional[bytes]:
    """
    Scan `buf` for the next valid CRC-checked Modbus-RTU request frame addressed to
    `slave_id`. Returns the frame bytes (removing consumed bytes from `buf`), or `None`
    if more bytes are needed.
    """
    while len(buf) >= 4:
        if buf[0] != slave_id:
            del buf[0]
            continue

        fc = buf[1]
        if fc in (
            FC_READ_HOLDING_REGISTERS,
            FC_READ_INPUT_REGISTERS,
            FC_WRITE_SINGLE_REGISTER,
        ):
            expected_len = 8
            if len(buf) < expected_len:
                return None
            cand = bytes(buf[:expected_len])
            if verify_crc(cand):
                del buf[:expected_len]
                return cand
            del buf[0]
            continue

        if fc == FC_WRITE_MULTIPLE_REGISTERS:
            if len(buf) < 7:
                return None
            byte_count = buf[6]
            if byte_count == 0 or byte_count > 246:
                del buf[0]
                continue
            expected_len = 9 + byte_count
            if len(buf) < expected_len:
                return None
            cand = bytes(buf[:expected_len])
            if verify_crc(cand):
                del buf[:expected_len]
                return cand
            del buf[0]
            continue

        # Unsupported function codes (e.g. 0x01/0x02/0x05): check standard 8-byte frame
        if len(buf) < 8:
            return None
        cand = bytes(buf[:8])
        if verify_crc(cand):
            del buf[:8]
            return cand
        del buf[0]

    return None


def run_modbus_bridge(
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
    """Run the RS485 Modbus-RTU slave daemon loop."""
    import serial
    from serial.rs485 import RS485Settings

    backend = LocalLinienBackend(host=rp_host, username=username, password=password)
    slave = ModbusRTUSlave(backend, slave_id=slave_id, gpio_mirror=gpio_mirror)

    while True:
        ser = None
        try:
            ser = serial.Serial(
                port=port,
                baudrate=baudrate,
                bytesize=serial.EIGHTBITS,
                parity=parity,
                stopbits=stopbits,
                timeout=0.05,
            )
            if rs485_rts:
                ser.rs485_mode = RS485Settings()
            logger.info(
                "Modbus-RTU slave listening on %s @ %d %s (slave_id=%d, rs485_rts=%s)",
                port,
                baudrate,
                parity,
                slave_id,
                rs485_rts,
            )

            rx_buf = bytearray()
            last_gpio_sync = 0.0
            while True:
                waiting = ser.in_waiting
                chunk = ser.read(waiting if waiting > 0 else 1)
                if chunk:
                    rx_buf.extend(chunk)
                    while True:
                        frame = extract_rtu_frame(rx_buf, slave_id)
                        if frame is None:
                            break
                        response = slave.handle_frame(frame)
                        if response is not None:
                            ser.write(response)
                            ser.flush()

                now = time.monotonic()
                if now - last_gpio_sync >= 0.5:
                    slave.sync_gpio()
                    last_gpio_sync = now
        except Exception as exc:
            logger.warning("Modbus serial loop error (%s), retrying in 2 s...", exc)
            time.sleep(2)
        finally:
            if ser is not None:
                try:
                    ser.close()
                except Exception:
                    pass
