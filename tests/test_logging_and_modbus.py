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

"""Tests for InfluxDB v2 logging fixes and RS485 Modbus-RTU bridge."""

import http.server
import json
import struct
import threading
import time
from typing import Any

import numpy as np
from linien_common.common import LockLineNotFoundException
from linien_common.influxdb import InfluxDBCredentials
from linien_server.influxdb import InfluxDBLogger
from linien_server.modbus_bridge import (
    CMD_AUTO_LOCK,
    CMD_RESET_FAILED,
    CMD_SAVE_PARAMS,
    CMD_STOP_LOCK,
    ERR_LINE_NOT_FOUND,
    ERR_OK,
    EX_ILLEGAL_DATA_ADDRESS,
    EX_ILLEGAL_DATA_VALUE,
    EX_ILLEGAL_FUNCTION,
    EX_SLAVE_DEVICE_FAILURE,
    HOLDING_REG_COMMAND,
    HOLDING_REG_PID_P,
    HOLDING_REG_SWEEP_CENTER_MV,
    HOLDING_REG_WATCH_EDGE_MV,
    HOLDING_REG_WATCH_ERROR_PCT,
    HOLDING_REG_WATCH_JUMP_MV,
    HOLDING_REG_WATCH_LOCK,
    HOLDING_REG_WATCH_N_FRAMES,
    STATE_FAILED,
    STATE_IDLE,
    STATE_LOCKED_WATCHING,
    STATE_RELOCKING,
    ModbusRTUSlave,
    append_crc,
    crc16_modbus,
    extract_rtu_frame,
    verify_crc,
)
from linien_server.parameters import Parameters
from linien_server.server import BaseService


def _start_mock_influx(fail_post_once: bool = False):
    state: dict[str, Any] = {
        "writes": [],
        "auths": [],
        "fail_once": fail_post_once,
        "failed_count": 0,
    }

    class MockInfluxHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/health"):
                body = json.dumps(
                    {
                        "name": "influxdb",
                        "message": "ready for queries and writes",
                        "status": "pass",
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length).decode("utf-8")
            if body.strip() and state["fail_once"] and state["failed_count"] == 0:
                state["failed_count"] += 1
                self.send_response(500)
                self.end_headers()
                return
            state["auths"].append(self.headers.get("Authorization"))
            if body.strip():
                state["writes"].append(body)
            self.send_response(204)
            self.end_headers()

        def log_message(self, *args):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), MockInfluxHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, state


# ---------------------------------------------------------------- InfluxDB Logging


def test_influx_credentials_update_refreshes_write_api_and_logs(tmp_path, monkeypatch):
    monkeypatch.setattr("linien_common.influxdb.USER_DATA_PATH", tmp_path)
    srv, state = _start_mock_influx()
    try:
        params = Parameters()
        params.p.log = True
        params.lock.log = True
        params.autolock_watching.log = True
        params.autolock_lost_count.log = True
        params.signal_stats.log = True
        # Ensure initial None signal_stats doesn't crash _logging_loop
        assert params.signal_stats.value is None

        # Start with default localhost:8086 credentials (unreachable), then update
        logger = InfluxDBLogger(InfluxDBCredentials(), params)
        port = srv.server_address[1]
        new_creds = InfluxDBCredentials(
            url=f"http://127.0.0.1:{port}",
            org="lab-org",
            token="lab-token",
            bucket="lab-bucket",
            measurement="laser_lock",
        )
        ok, msg = logger.test_connection(new_creds)
        assert ok is True and "ready" in msg

        logger.credentials = new_creds
        logger.start_logging(0.1)

        # Populate numpy float64 + NaN stats to check scalar conversion & NaN filtering
        params.signal_stats.value = {
            "error_signal_1_mean": np.float64(12.5),
            "bad_nan": np.float64(np.nan),
        }
        params.autolock_lost_count.value = 2
        params.autolock_watching.value = True

        deadline = time.monotonic() + 3.0
        while not any("error_signal_1_mean" in w for w in state["writes"]):
            assert time.monotonic() < deadline, f"Timed out waiting for writes: {state['writes']}"
            time.sleep(0.05)

        assert logger.is_running()
        assert any(w for w in state["writes"] if "autolock_lost_count=2i" in w)
        assert not any("bad_nan" in w for w in state["writes"])
        assert "Token lab-token" in state["auths"]

        logger.stop_logging()
        assert not logger.is_running()
    finally:
        srv.shutdown()


def test_influx_logging_survives_transient_write_error_and_stops_fast(
    tmp_path, monkeypatch
):
    monkeypatch.setattr("linien_common.influxdb.USER_DATA_PATH", tmp_path)
    srv, state = _start_mock_influx(fail_post_once=True)
    try:
        params = Parameters()
        params.p.log = True
        port = srv.server_address[1]
        creds = InfluxDBCredentials(
            url=f"http://127.0.0.1:{port}",
            org="o",
            token="t",
            bucket="b",
            measurement="m",
        )
        logger = InfluxDBLogger(creds, params)
        logger.start_logging(0.1)

        deadline = time.monotonic() + 3.0
        while not state["writes"]:
            assert time.monotonic() < deadline
            time.sleep(0.05)

        assert state["failed_count"] == 1
        assert logger.is_running()
        logger.stop_logging()

        # Verify stop_logging wakes immediately even with long interval
        logger.start_logging(10.0)
        t0 = time.monotonic()
        logger.stop_logging()
        assert time.monotonic() - t0 < 0.8
    finally:
        srv.shutdown()


def test_influx_test_connection_handles_bad_urls(tmp_path, monkeypatch):
    monkeypatch.setattr("linien_common.influxdb.USER_DATA_PATH", tmp_path)
    params = Parameters()
    logger = InfluxDBLogger(InfluxDBCredentials(url="http://127.0.0.1:19998"), params)
    ok, msg = logger.test_connection(InfluxDBCredentials(url="http://127.0.0.1:19998"))
    assert ok is False and msg

    ok_bad, msg_bad = logger.test_connection(InfluxDBCredentials(url="not-a-valid-url"))
    assert ok_bad is False and msg_bad


def test_base_service_exposed_save_parameters(tmp_path, monkeypatch):
    monkeypatch.setattr("linien_common.influxdb.USER_DATA_PATH", tmp_path)
    monkeypatch.setattr("linien_server.parameters.USER_DATA_PATH", tmp_path)

    svc = BaseService()
    svc.parameters.p.value = 432
    svc.exposed_save_parameters()

    saved = json.loads((tmp_path / "parameters.json").read_text(encoding="utf-8"))
    assert saved["parameters"]["p"]["value"] == 432
    assert svc.exposed_get_logging_status() is False


# ---------------------------------------------------------------- RS485 Modbus-RTU


class FakeModbusBackend:
    def __init__(self) -> None:
        self.parameters = Parameters()
        self.connected = True
        self.write_registers_calls = 0
        self.auto_lock_calls = 0
        self.stop_lock_calls = 0
        self.save_calls = 0
        self.logging_active = False
        self.raise_line_not_found = False

    def is_connected(self) -> bool:
        return self.connected

    def get_param(self, name: str) -> Any:
        return getattr(self.parameters, name).value

    def set_param(self, name: str, value: Any) -> None:
        getattr(self.parameters, name).value = value

    def write_registers(self) -> None:
        self.write_registers_calls += 1

    def start_autolock_auto(self) -> tuple[int, int]:
        self.auto_lock_calls += 1
        if self.raise_line_not_found:
            raise LockLineNotFoundException("no dispersive feature found")
        self.parameters.autolock_detected_line.value = (450, 620)
        self.parameters.autolock_running.value = True
        return 450, 620

    def stop_lock(self) -> None:
        self.stop_lock_calls += 1
        self.parameters.lock.value = False
        self.parameters.autolock_running.value = False
        self.parameters.autolock_watching.value = False
        self.parameters.autolock_retrying.value = False
        self.parameters.autolock_detected_line.value = None

    def save_parameters(self) -> None:
        self.save_calls += 1

    def get_logging_status(self) -> bool:
        return self.logging_active


def _req(slave_id: int, fc: int, payload: bytes) -> bytes:
    return append_crc(bytes([slave_id, fc]) + payload)


def test_modbus_crc16_vector():
    frame = bytes.fromhex("01 03 00 00 00 02")
    assert crc16_modbus(frame) == 0x0BC4  # wire bytes C4 0B
    full = append_crc(frame)
    assert full.hex() == "010300000002c40b"
    assert verify_crc(full)
    assert not verify_crc(full[:-1] + bytes([full[-1] ^ 0xFF]))
    assert not verify_crc(b"\x01\x03")


def test_modbus_read_input_registers_and_states():
    backend = FakeModbusBackend()
    slave = ModbusRTUSlave(backend, slave_id=1)

    # 1. IDLE state
    resp = slave.handle_frame(_req(1, 0x04, struct.pack(">HH", 0x0000, 11)))
    assert resp is not None and verify_crc(resp)
    assert resp[1] == 0x04 and resp[2] == 22
    regs = struct.unpack(">11H", resp[3:-2])
    assert regs[0] == STATE_IDLE
    assert regs[1] == (1 << 6)  # server_ready bit

    # 2. LOCKED_WATCHING with negative control_mean (-0.25 V) and logging active
    backend.parameters.lock.value = True
    backend.parameters.autolock_running.value = True
    backend.parameters.autolock_watching.value = True
    backend.parameters.autolock_lost_count.value = 3
    backend.parameters.autolock_detected_line.value = (900, 1120)
    backend.logging_active = True
    backend.parameters.signal_stats.value = {
        "control_signal_mean": -2048.0,  # -0.25 V -> -250 mV
        "control_signal_std": 14.2,
        "error_signal_mean": -5.0,
        "error_signal_std": 28.6,
        "slow_control_signal_mean": 4096.0,  # +500 mV
    }
    resp = slave.handle_frame(_req(1, 0x04, struct.pack(">HH", 0x0000, 11)))
    assert resp is not None
    regs = struct.unpack(">11H", resp[3:-2])
    assert regs[0] == STATE_LOCKED_WATCHING
    assert regs[1] == ((1 << 0) | (1 << 1) | (1 << 2) | (1 << 5) | (1 << 6))
    assert regs[2] == 3
    assert struct.unpack(">h", struct.pack(">H", regs[3]))[0] == -250
    assert regs[4] == 14
    assert struct.unpack(">h", struct.pack(">H", regs[5]))[0] == -5
    assert regs[6] == 29
    assert struct.unpack(">h", struct.pack(">H", regs[7]))[0] == 500
    assert regs[8] == ERR_OK
    assert regs[9] == 900 and regs[10] == 1120

    # 3. RELOCKING and FAILED states
    backend.parameters.lock.value = False
    backend.parameters.autolock_watching.value = False
    backend.parameters.autolock_retrying.value = True
    resp = slave.handle_frame(_req(1, 0x04, struct.pack(">HH", 0x0000, 1)))
    assert resp is not None and struct.unpack(">H", resp[3:-2])[0] == STATE_RELOCKING

    backend.parameters.autolock_failed.value = True
    resp = slave.handle_frame(_req(1, 0x04, struct.pack(">HH", 0x0000, 1)))
    assert resp is not None and struct.unpack(">H", resp[3:-2])[0] == STATE_FAILED


def test_modbus_commands_and_holding_registers():
    backend = FakeModbusBackend()
    slave = ModbusRTUSlave(backend, slave_id=2)

    # FC 0x06 Command = 1 (one-click auto lock)
    resp = slave.handle_frame(
        _req(2, 0x06, struct.pack(">HH", HOLDING_REG_COMMAND, CMD_AUTO_LOCK))
    )
    assert resp is not None and verify_crc(resp)
    assert backend.auto_lock_calls == 1
    assert backend.parameters.autolock_detected_line.value == (450, 620)

    # Idempotent Command = 1 while already running should succeed without re-triggering
    resp = slave.handle_frame(
        _req(2, 0x06, struct.pack(">HH", HOLDING_REG_COMMAND, CMD_AUTO_LOCK))
    )
    assert resp is not None and resp[1] == 0x06
    assert backend.auto_lock_calls == 1

    # FC 0x06 Command = 2 (stop lock)
    resp = slave.handle_frame(
        _req(2, 0x06, struct.pack(">HH", HOLDING_REG_COMMAND, CMD_STOP_LOCK))
    )
    assert resp is not None and resp[1] == 0x06
    assert backend.stop_lock_calls == 1

    # FC 0x06 Command = 3 (save parameters)
    resp = slave.handle_frame(
        _req(2, 0x06, struct.pack(">HH", HOLDING_REG_COMMAND, CMD_SAVE_PARAMS))
    )
    assert resp is not None and resp[1] == 0x06
    assert backend.save_calls == 1

    # FC 0x06 Command = 4 (reset failed)
    backend.parameters.autolock_failed.value = True
    resp = slave.handle_frame(
        _req(2, 0x06, struct.pack(">HH", HOLDING_REG_COMMAND, CMD_RESET_FAILED))
    )
    assert resp is not None and not backend.parameters.autolock_failed.value

    # FC 0x10 Write Multiple Registers for PID P, I, D atomically
    writes_before = backend.write_registers_calls
    resp = slave.handle_frame(
        _req(
            2,
            0x10,
            struct.pack(">HHBHHH", HOLDING_REG_PID_P, 3, 6, 120, 45, 8),
        )
    )
    assert resp is not None and verify_crc(resp) and resp[1] == 0x10
    assert (backend.parameters.p.value, backend.parameters.i.value, backend.parameters.d.value) == (
        120,
        45,
        8,
    )
    assert backend.write_registers_calls == writes_before + 1

    # Read back PID via FC 0x03
    resp = slave.handle_frame(_req(2, 0x03, struct.pack(">HH", HOLDING_REG_PID_P, 3)))
    assert resp is not None and struct.unpack(">3H", resp[3:-2]) == (120, 45, 8)

    # Write watch_lock settings and negative sweep_center (-350 mV)
    for addr, val in [
        (HOLDING_REG_WATCH_LOCK, 0),
        (HOLDING_REG_WATCH_JUMP_MV, 80),
        (HOLDING_REG_WATCH_ERROR_PCT, 75),
        (HOLDING_REG_WATCH_EDGE_MV, 920),
        (HOLDING_REG_WATCH_N_FRAMES, 5),
        (HOLDING_REG_SWEEP_CENTER_MV, (-350) & 0xFFFF),
    ]:
        r = slave.handle_frame(_req(2, 0x06, struct.pack(">HH", addr, val)))
        assert r is not None and r[1] == 0x06

    assert backend.parameters.watch_lock.value is False
    assert backend.parameters.watch_lock_threshold.value == 0.08
    assert backend.parameters.watch_lock_error_threshold.value == 0.75
    assert backend.parameters.watch_lock_edge_threshold.value == 0.92
    assert backend.parameters.watch_lock_n_frames.value == 5
    assert backend.parameters.sweep_center.value == -0.35


def test_modbus_gpio_mirror_and_exceptions():
    backend = FakeModbusBackend()
    slave = ModbusRTUSlave(backend, slave_id=1, gpio_mirror=True)

    # Locked -> DIO0_P high (0b01)
    backend.parameters.lock.value = True
    backend.parameters.autolock_running.value = True
    backend.parameters.autolock_watching.value = True
    slave.sync_gpio()
    assert backend.parameters.gpio_p_out.value == 0b01

    # Relocking -> DIO1_P high (0b10)
    backend.parameters.lock.value = False
    backend.parameters.autolock_watching.value = False
    backend.parameters.autolock_retrying.value = True
    slave.sync_gpio()
    assert backend.parameters.gpio_p_out.value == 0b10

    # Wrong slave ID & bad CRC silently ignored
    assert slave.handle_frame(_req(9, 0x04, struct.pack(">HH", 0, 1))) is None
    good = _req(1, 0x04, struct.pack(">HH", 0, 1))
    assert slave.handle_frame(good[:-1] + b"\x00") is None

    # Unsupported FC -> EX_ILLEGAL_FUNCTION
    ex_fc = slave.handle_frame(_req(1, 0x01, struct.pack(">HH", 0, 1)))
    assert ex_fc is not None and ex_fc[1] == 0x81 and ex_fc[2] == EX_ILLEGAL_FUNCTION

    # Out-of-range address -> EX_ILLEGAL_DATA_ADDRESS
    ex_addr = slave.handle_frame(_req(1, 0x04, struct.pack(">HH", 0x0020, 1)))
    assert ex_addr is not None and ex_addr[1] == 0x84 and ex_addr[2] == EX_ILLEGAL_DATA_ADDRESS

    # Read-only holding mirror write -> EX_ILLEGAL_DATA_ADDRESS
    ex_ro = slave.handle_frame(_req(1, 0x06, struct.pack(">HH", 0x0002, 1)))
    assert ex_ro is not None and ex_ro[1] == 0x86 and ex_ro[2] == EX_ILLEGAL_DATA_ADDRESS

    # Invalid PID value -> EX_ILLEGAL_DATA_VALUE
    ex_val = slave.handle_frame(_req(1, 0x06, struct.pack(">HH", HOLDING_REG_PID_P, 9000)))
    assert ex_val is not None and ex_val[1] == 0x86 and ex_val[2] == EX_ILLEGAL_DATA_VALUE

    # LockLineNotFoundException during CMD_AUTO_LOCK -> EX_SLAVE_DEVICE_FAILURE + ERR_LINE_NOT_FOUND
    backend.stop_lock()
    backend.raise_line_not_found = True
    ex_fail = slave.handle_frame(
        _req(1, 0x06, struct.pack(">HH", HOLDING_REG_COMMAND, CMD_AUTO_LOCK))
    )
    assert ex_fail is not None and ex_fail[1] == 0x86 and ex_fail[2] == EX_SLAVE_DEVICE_FAILURE
    assert slave.last_error == ERR_LINE_NOT_FOUND


def test_extract_rtu_frame_handles_noise_and_split_chunks():
    frame1 = _req(1, 0x04, struct.pack(">HH", 0x0000, 4))
    frame2 = _req(1, 0x10, struct.pack(">HHBHHH", HOLDING_REG_PID_P, 3, 6, 10, 20, 30))
    other_slave = _req(2, 0x03, struct.pack(">HH", 0x0010, 2))

    # Leading garbage + other slave frame + split frame1 + frame2
    stream = b"\xff\x01\x99" + other_slave + frame1 + frame2
    buf = bytearray()

    extracted = []
    for i in range(0, len(stream), 3):
        buf.extend(stream[i : i + 3])
        while True:
            f = extract_rtu_frame(buf, slave_id=1)
            if f is None:
                break
            extracted.append(f)

    assert extracted == [frame1, frame2]
    assert len(buf) == 0


def test_ensure_default_auth_hash_creates_file(tmp_path, monkeypatch):
    import linien_common.communication as comm
    import linien_common.config as cfg
    from linien_server.cli import ensure_default_auth_hash

    monkeypatch.setattr(cfg, "USER_DATA_PATH", tmp_path)
    monkeypatch.setattr(comm, "USER_DATA_PATH", tmp_path)

    hash_file = tmp_path / comm.HASH_FILE_NAME
    assert not hash_file.exists()

    ensure_default_auth_hash("root", "root")
    assert hash_file.exists()
    expected = comm.hash_username_and_password("root", "root")
    assert hash_file.read_text().strip() == expected

    # Calling again must preserve existing custom hash
    hash_file.write_text("custom_hash")
    ensure_default_auth_hash("root", "root")
    assert hash_file.read_text().strip() == "custom_hash"

