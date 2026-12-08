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

"""Detection of loss of lock based on the error and control signals."""

import logging
from typing import Dict, Optional

import numpy as np
from linien_common.common import OutputChannel
from linien_server.parameters import Parameters

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

# conversion of control signal values to units of the full output range
FULL_SCALE = 8192


def check_whether_in_lock(
    parameters: Parameters, control_signal: np.ndarray, tolerance: float = 0.02
) -> bool:
    """
    Check directly after locking whether the laser was locked to the expected line.

    The laser is considered in lock if the mean value of the control signal lies within
    the boundaries of the sweep that was active when the autolock was started (the line
    was located in this range). This is only possible if sweep and control signal are
    on the same output, in all other cases the laser is assumed to be locked.
    """
    sweep_channel = parameters.sweep_channel.value
    control_channel = parameters.control_channel.value
    if sweep_channel != control_channel or sweep_channel == OutputChannel.ANALOG_OUT0:
        return True

    center = parameters.sweep_center.value
    amplitude = parameters.autolock_initial_sweep_amplitude.value
    mean = float(np.mean(control_signal)) / FULL_SCALE
    return (center - amplitude - tolerance) <= mean <= (center + amplitude + tolerance)


class LockWatcher:
    """
    Continuously monitors the error and control signals while the laser is locked and
    decides whether the lock was lost.

    The following criteria are used:

    - **edge**: the (slow) control signal is close to the edge of the output range,
      i.e. the integrator ran away.
    - **jump**: the mean of the control signal jumped between two acquisitions by more
      than `watch_lock_threshold` (e.g. due to a mode hop or a mechanical shock).
    - **error**: the mean of the error signal deviates from the lock point (zero) by
      more than `watch_lock_error_threshold` times the half peak-to-peak amplitude of
      the target line.

    Except for the jump criterion, a criterion has to be fulfilled for
    `watch_lock_n_frames` consecutive acquisitions in order to tolerate short glitches.
    """

    def __init__(self, parameters: Parameters, line_amplitude: float) -> None:
        self.parameters = parameters
        # half peak-to-peak amplitude of the target line in the error signal
        self.line_amplitude = abs(float(line_amplitude))
        self.last_control_mean: Optional[float] = None
        self.counters: Dict[str, int] = {}

    def start(self, control_signal: np.ndarray) -> None:
        """Reset the watcher. Call this with the first acquisition after locking."""
        self.last_control_mean = float(np.mean(control_signal)) / FULL_SCALE
        self.counters = {}

    def check(
        self,
        error_signal: np.ndarray,
        control_signal: np.ndarray,
        slow_control_signal: Optional[float] = None,
    ) -> Optional[str]:
        """
        Check a new acquisition. Returns `None` if the laser is still locked or a string
        describing the reason why the lock is considered lost.
        """
        control_mean = float(np.mean(control_signal)) / FULL_SCALE
        error_mean = float(np.mean(error_signal))

        if self.last_control_mean is None:
            self.last_control_mean = control_mean

        persistent_conditions: Dict[str, Optional[str]] = {}

        # edge of the output range
        edge = self.parameters.watch_lock_edge_threshold.value
        if edge > 0:
            persistent_conditions["edge"] = (
                f"control signal at edge of output range ({control_mean:.3f} V)"
                if abs(control_mean) > edge
                else None
            )
            if (
                self.parameters.pid_on_slow_enabled.value
                and slow_control_signal is not None
            ):
                slow_mean = float(slow_control_signal) / FULL_SCALE
                persistent_conditions["slow_edge"] = (
                    f"slow control signal at edge of output range ({slow_mean:.3f})"
                    if abs(slow_mean) > edge
                    else None
                )

        # error signal far away from the lock point
        error_threshold = self.parameters.watch_lock_error_threshold.value
        if error_threshold > 0 and self.line_amplitude > 0:
            deviation = abs(error_mean) / self.line_amplitude
            persistent_conditions["error"] = (
                f"error signal deviates from lock point ({deviation:.2f} of line "
                "amplitude)"
                if deviation > error_threshold
                else None
            )

        n_frames = max(1, int(self.parameters.watch_lock_n_frames.value))
        reason = None
        for name, condition in persistent_conditions.items():
            if condition is None:
                self.counters[name] = 0
                continue
            self.counters[name] = self.counters.get(name, 0) + 1
            if self.counters[name] >= n_frames and reason is None:
                reason = condition

        # sudden jump of the control signal
        jump_threshold = self.parameters.watch_lock_threshold.value
        jump = abs(control_mean - self.last_control_mean)
        if reason is None and jump_threshold > 0 and jump > jump_threshold:
            reason = f"control signal jumped by {jump:.3f} V"

        self.last_control_mean = control_mean

        if reason is not None:
            logger.warning(f"Loss of lock detected: {reason}")
        return reason
