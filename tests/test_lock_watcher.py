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

"""Tests for automatic line detection, lock detection and automatic relocking."""

import pickle

import numpy as np
import pytest
from linien_common.common import (
    N_POINTS,
    AutolockMode,
    LockLineNotFoundException,
    detect_lock_line,
    get_lock_point,
)
from linien_server.autolock.autolock import Autolock
from linien_server.autolock.lock_watcher import LockWatcher
from linien_server.parameters import Parameters

Y_SHIFT = 400


def peak(x):
    return np.exp(-np.abs(x)) * np.sin(x)


def spectrum_for_testing(x):
    central_peak = peak(x) * 2048
    smaller_peaks = (peak(x - 10) * 1024) - (peak(x + 10) * 1024)
    return central_peak + smaller_peaks + Y_SHIFT


def get_signal(shift, noise=0.0, seed=0):
    max_val = np.pi * 5
    x = np.linspace((-1 + shift) * max_val, (1 + shift) * max_val, N_POINTS)
    signal = spectrum_for_testing(x)
    if noise:
        signal = signal + np.random.default_rng(seed).normal(0, noise, N_POINTS)
    return signal


# ---------------------------------------------------------------- line detection


@pytest.mark.parametrize("shift", [0, 0.2, -0.3])
@pytest.mark.parametrize("noise", [0, 30])
def test_detect_lock_line_finds_central_line(shift, noise):
    signal = get_signal(shift, noise=noise)
    x0, x1 = detect_lock_line(signal)

    # the zero crossing of the central (largest) line
    x = np.linspace((-1 + shift) * np.pi * 5, (1 + shift) * np.pi * 5, N_POINTS)
    expected_zero_idx = int(np.argmin(np.abs(x)))

    assert x0 < expected_zero_idx < x1
    # selection should only contain the central line, not the side peaks
    line_distance_idx = 10 / (np.pi * 10) * N_POINTS
    assert (x1 - x0) < line_distance_idx

    # the selection has to be usable for the autolock
    _, _, _, _, line_width, peak_idxs = get_lock_point(signal, x0, x1)
    assert peak_idxs[0] < expected_zero_idx < peak_idxs[1]


def test_detect_lock_line_prefers_steep_large_line():
    x = np.linspace(-30, 30, N_POINTS)
    # broad but slightly higher line and a narrow, steep line
    signal = peak((x + 12) / 3) * 1200 + peak((x - 12) / 0.5) * 1000
    x0, x1 = detect_lock_line(signal)
    zero_idx_narrow = int(np.argmin(np.abs(x - 12)))
    assert x0 < zero_idx_narrow < x1


def test_detect_lock_line_flat_signal():
    with pytest.raises(LockLineNotFoundException):
        detect_lock_line(np.zeros(N_POINTS))


# ---------------------------------------------------------------- lock watcher


def _locked_data(control_mean_v, error_mean=0.0, noise=5.0, seed=0):
    rng = np.random.default_rng(seed)
    error = rng.normal(error_mean, noise, N_POINTS)
    control = rng.normal(control_mean_v * 8192, noise, N_POINTS)
    return error, control


def test_lock_watcher_stays_locked_for_small_drift():
    parameters = Parameters()
    watcher = LockWatcher(parameters, line_amplitude=600)
    _, control = _locked_data(0.1)
    watcher.start(control)
    for i in range(50):
        error, control = _locked_data(0.1 + 0.001 * i, seed=i)
        assert watcher.check(error, control) is None


def test_lock_watcher_detects_edge_after_n_frames():
    parameters = Parameters()
    parameters.watch_lock_n_frames.value = 3
    parameters.watch_lock_threshold.value = 0  # disable jump criterion
    watcher = LockWatcher(parameters, line_amplitude=600)
    _, control = _locked_data(0.97)
    watcher.start(control)
    results = [watcher.check(*_locked_data(0.97, seed=i)) for i in range(3)]
    assert results[0] is None and results[1] is None
    assert results[2] is not None and "edge" in results[2]


def test_lock_watcher_detects_jump():
    parameters = Parameters()
    parameters.watch_lock_threshold.value = 0.05
    watcher = LockWatcher(parameters, line_amplitude=600)
    _, control = _locked_data(0.1)
    watcher.start(control)
    assert watcher.check(*_locked_data(0.1)) is None
    reason = watcher.check(*_locked_data(0.3))
    assert reason is not None and "jump" in reason


def test_lock_watcher_detects_error_deviation():
    parameters = Parameters()
    parameters.watch_lock_n_frames.value = 2
    parameters.watch_lock_error_threshold.value = 0.5
    watcher = LockWatcher(parameters, line_amplitude=600)
    _, control = _locked_data(0.1)
    watcher.start(control)
    assert watcher.check(*_locked_data(0.1, error_mean=400)) is None
    reason = watcher.check(*_locked_data(0.1, error_mean=400))
    assert reason is not None and "error" in reason


# ---------------------------------------------------------------- relocking


class FakeControl:
    def __init__(self, parameters: Parameters):
        self.parameters = parameters
        self.n_lock_requests = 0

    def exposed_pause_acquisition(self):
        self.parameters.pause_acquisition.value = True

    def exposed_continue_acquisition(self):
        self.parameters.pause_acquisition.value = False

    def exposed_write_registers(self):
        pass

    def exposed_start_lock(self):
        self.n_lock_requests += 1
        self.parameters.lock.value = True

    def exposed_start_sweep(self):
        self.parameters.combined_offset.value = 0
        self.parameters.lock.value = False


def _push_unlocked(parameters, spectrum):
    parameters.to_plot.value = pickle.dumps(
        {"error_signal_1": spectrum.astype(int), "monitor_signal": spectrum}
    )


def _push_locked(parameters, control_mean_v, seed=0):
    error, control = _locked_data(control_mean_v, seed=seed)
    parameters.to_plot.value = pickle.dumps(
        {"error_signal": error, "control_signal": control}
    )


@pytest.mark.parametrize("auto_detect", [False, True])
def test_lock_detection_and_relock(auto_detect):
    parameters = Parameters()
    parameters.autolock_mode_preference.value = AutolockMode.SIMPLE
    parameters.watch_lock.value = True
    parameters.watch_lock_n_frames.value = 2
    control = FakeControl(parameters)

    reference = get_signal(0)
    if auto_detect:
        x0, x1 = detect_lock_line(reference)
    else:
        x0, x1 = int(N_POINTS * 0.45), int(N_POINTS * 0.55)

    autolock = Autolock(control, parameters)
    parameters.task.value = autolock
    autolock.run(
        x0,
        x1,
        reference.copy(),
        should_watch_lock=True,
        auto_offset=True,
        auto_detected=auto_detect,
    )

    # spectrum arrives (slightly shifted) --> simple autolock requests lock
    _push_unlocked(parameters, get_signal(0.05))
    assert parameters.lock.value
    assert control.n_lock_requests == 1

    # first locked data --> locked and watching
    _push_locked(parameters, 0.1)
    assert parameters.autolock_locked.value
    assert parameters.autolock_watching.value
    assert parameters.autolock_running.value

    # stable lock
    for i in range(5):
        _push_locked(parameters, 0.1, seed=i)
    assert parameters.autolock_watching.value
    assert parameters.autolock_lost_count.value == 0

    # lock lost: integrator runs away to the edge
    _push_locked(parameters, 0.99, seed=10)
    _push_locked(parameters, 0.99, seed=11)
    _push_locked(parameters, 0.99, seed=12)
    assert parameters.autolock_lost_count.value == 1
    assert not parameters.lock.value
    assert parameters.autolock_retrying.value
    assert not parameters.autolock_watching.value
    # offset has to be restored for relocking
    assert parameters.combined_offset.value == -autolock.central_y

    # sweep is running again, line has moved a bit --> relock
    _push_unlocked(parameters, get_signal(-0.1))
    assert parameters.lock.value
    assert control.n_lock_requests == 2

    _push_locked(parameters, -0.2)
    assert parameters.autolock_watching.value
    assert parameters.autolock_locked.value
    assert not parameters.autolock_retrying.value

    autolock.exposed_stop()
    assert not parameters.autolock_running.value
    assert not parameters.lock.value
    assert parameters.task.value is None


def test_relock_redetects_line_if_reference_not_found():
    parameters = Parameters()
    parameters.autolock_mode_preference.value = AutolockMode.SIMPLE
    parameters.watch_lock.value = True
    parameters.watch_lock_n_frames.value = 1
    control = FakeControl(parameters)

    reference = get_signal(0)
    x0, x1 = detect_lock_line(reference)
    autolock = Autolock(control, parameters)
    parameters.task.value = autolock
    autolock.run(
        x0, x1, reference.copy(), should_watch_lock=True, auto_detected=True
    )
    _push_unlocked(parameters, get_signal(0))
    _push_locked(parameters, 0.0)
    assert parameters.autolock_watching.value

    _push_locked(parameters, 0.99)
    assert parameters.autolock_retrying.value

    # completely different spectrum: inverted narrow dispersive line that does not
    # correlate positively with the original reference spectrum
    x = np.linspace(-20, 20, N_POINTS)
    other = -peak((x - 7) / 0.15) * 1800
    rng = np.random.default_rng(1)
    for i in range(200):
        if parameters.lock.value:
            break
        _push_unlocked(parameters, other + rng.normal(0, 5, N_POINTS))
    assert parameters.lock.value
    assert parameters.autolock_detected_line.value is not None


def test_psd_acquisition_runs_while_autolock_watching():
    from linien_server.noise_analysis import PSDAcquisition
    from linien_server.server import RedPitayaControlService

    parameters = Parameters()
    parameters.autolock_mode_preference.value = AutolockMode.SIMPLE
    parameters.watch_lock.value = True
    control = FakeControl(parameters)
    # Attach the server helper methods onto our fake control
    control._task_running = RedPitayaControlService._task_running.__get__(control)
    control._get_watching_autolock = (
        RedPitayaControlService._get_watching_autolock.__get__(control)
    )
    control.exposed_start_psd_acquisition = (
        RedPitayaControlService.exposed_start_psd_acquisition.__get__(control)
    )

    reference = get_signal(0)
    x0, x1 = detect_lock_line(reference)
    autolock = Autolock(control, parameters)
    parameters.task.value = autolock
    autolock.run(x0, x1, reference.copy(), should_watch_lock=True)
    _push_unlocked(parameters, get_signal(0))
    _push_locked(parameters, 0.1)
    assert parameters.autolock_watching.value

    # Starting PSD acquisition must succeed even while autolock is watching
    control.exposed_start_psd_acquisition()
    assert isinstance(parameters.task.value, PSDAcquisition)
    assert parameters.psd_acquisition_running.value

    # Stopping PSD acquisition must restore the watching Autolock task and reset watcher
    parameters.task.value.exposed_stop()
    assert not parameters.psd_acquisition_running.value
    assert parameters.task.value is autolock
    assert autolock.watcher is None
    assert parameters.autolock_watching.value

