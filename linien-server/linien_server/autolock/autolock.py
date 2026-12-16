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
import pickle
from threading import RLock
from time import time
from typing import Any, Optional

import numpy as np
from linien_common.common import (
    AutolockMode,
    LockLineNotFoundException,
    SpectrumUncorrelatedException,
    check_plot_data,
    combine_error_signal,
    detect_lock_line,
    get_lock_point,
)
from linien_server.autolock.algorithm_selection import AutolockAlgorithmSelector
from linien_server.autolock.lock_watcher import LockWatcher, check_whether_in_lock
from linien_server.autolock.robust import RobustAutolock, sweep_speed_to_time
from linien_server.autolock.simple import SimpleAutolock
from linien_server.parameters import Parameters

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

# If the lock was started with automatic line detection and relocking to the reference
# line failed this many times in a row, the line is detected again (if enabled by
# `watch_lock_redetect_line`).
RELOCK_ATTEMPTS_BEFORE_REDETECTION = 3

# minimum time (in seconds) to wait for the FPGA to engage the lock after it was
# requested before the attempt is considered failed
MIN_LOCK_TIMEOUT = 5


class Autolock:
    def __init__(self, control, parameters: Parameters) -> None:
        self.control = control
        self.parameters = parameters

        self.first_error_signal: Optional[np.ndarray] = None
        self.first_error_signal_rolled: Optional[np.ndarray] = None
        self.parameters.autolock_running.value = False
        self.parameters.autolock_retrying.value = False

        self.should_watch_lock = False
        self.auto_offset = True
        self.auto_detected = False
        self.autolock_mode_detector: Optional[AutolockAlgorithmSelector] = None
        self.watcher: Optional[LockWatcher] = None
        self.line_amplitude = 0.0
        self.central_y = 0
        self._data_listener_added = False
        self._lock_timeout_start: Optional[float] = None
        self._failed_relock_attempts = 0
        self._stopped = False
        # the autolock is driven by the acquisition thread (new data) and by the ping
        # thread (timeouts), therefore we have to synchronize
        self._lock = RLock()

        self.reset_properties()

        self.algorithm: Any = None

    def reset_properties(self):
        # we check each parameter before setting it because otherwise this may crash the
        # client if called very often (e.g.if the autolock continuously fails)
        if self.parameters.autolock_failed.value:
            self.parameters.autolock_failed.value = False
        if self.parameters.autolock_locked.value:
            self.parameters.autolock_locked.value = False
        if self.parameters.autolock_watching.value:
            self.parameters.autolock_watching.value = False

    def run(
        self,
        x0,
        x1,
        spectrum,
        should_watch_lock: bool = False,
        auto_offset: bool = True,
        additional_spectra=None,
        auto_detected: bool = False,
        is_retry: bool = False,
    ) -> None:
        """
        Start the autolock.

        If `should_watch_lock` is specified, the autolock continuously monitors the
        control and error signals after the lock was successful and tries to relock
        automatically using the spectrum that was recorded in the first run of the lock.

        `auto_detected` indicates that the line was selected by automatic line
        detection. In this case, the line may be detected again if relocking to the
        reference line repeatedly fails (see `watch_lock_redetect_line`).
        """
        with self._lock:
            self._stopped = False
            self.parameters.autolock_running.value = True
            self.parameters.autolock_preparing.value = True
            self.parameters.autolock_percentage.value = 0
            self.parameters.fetch_additional_signals.value = False
            self.x0, self.x1 = int(x0), int(x1)
            self.should_watch_lock = should_watch_lock
            self.auto_offset = auto_offset
            self.auto_detected = auto_detected
            self.algorithm = None
            self.autolock_mode_detector = None
            self.watcher = None

            if not is_retry:
                self.parameters.autolock_lost_count.value = 0
                self.parameters.autolock_last_lost_reason.value = ""
                self._failed_relock_attempts = 0

            # collect parameters that should be restored after stopping the lock
            self.parameters.autolock_initial_sweep_amplitude.value = (
                self.parameters.sweep_amplitude.value
            )

            self.additional_spectra = additional_spectra or []

            (
                first_err,
                first_err_rolled,
                self.line_width,
                self.peak_idxs,
            ) = self.record_first_error_signal(spectrum, auto_offset)
            self.first_error_signal = first_err
            self.first_error_signal_rolled = first_err_rolled

            # half peak-to-peak amplitude of the target line, used for lock detection
            self.line_amplitude = get_line_amplitude(first_err, self.peak_idxs)

            try:
                detector = AutolockAlgorithmSelector(
                    self.parameters.autolock_mode_preference.value,
                    spectrum,
                    additional_spectra,
                    self.line_width,
                )
                self.autolock_mode_detector = detector

                if detector.done:
                    self.start_autolock(detector.mode)

            except SpectrumUncorrelatedException:
                # This may happen if `additional_spectra` contain uncorrelated data.
                # Then either autolock algorithm selector or `start_autolock` may raise
                # a spectrum uncorrelated exception
                logger.exception("Error while starting autolock")
                self.parameters.autolock_failed.value = True
                self.exposed_stop()
                return

            self.add_data_listener()

    def start_autolock(self, mode, additional_spectra=None):
        logger.debug(f"Start autolock with mode {mode}")
        self.parameters.autolock_mode.value = mode

        self.algorithm = [None, RobustAutolock, SimpleAutolock][mode](
            self.control,
            self.parameters,
            self.first_error_signal,
            self.first_error_signal_rolled,
            self.peak_idxs[0],
            self.peak_idxs[1],
            additional_spectra=(
                self.additional_spectra
                if additional_spectra is None
                else additional_spectra
            ),
        )

    def add_data_listener(self):
        if not self._data_listener_added:
            self._data_listener_added = True
            self.parameters.to_plot.add_callback(self.react_to_new_spectrum)

    def remove_data_listener(self) -> None:
        self._data_listener_added = False
        self.parameters.to_plot.remove_callback(self.react_to_new_spectrum)

    def react_to_new_spectrum(self, plot_data: bytes) -> None:
        """
        React to new spectrum data.

        If this is executed for the first time, a reference spectrum is recorded.

        If the autolock is approaching the desired line, a correlation function of the
        spectrum with the reference spectrum is calculated and the laser current is
        adapted such that the targeted line is centered.

        After this procedure is done, the real lock is turned on and after some time the
        lock is verified.

        If automatic relocking is desired, the control and error signals are
        continuously monitored after locking.
        """
        with self._lock:
            if self._stopped:
                return

            if self.parameters.pause_acquisition.value:
                return

            if plot_data is None or not self.parameters.autolock_running.value:
                return

            plot_data_unpickled = pickle.loads(plot_data)
            if plot_data_unpickled is None:
                return

            is_locked = self.parameters.lock.value

            # check that `plot_data` contains the information we need otherwise skip
            # this round
            if not check_plot_data(is_locked, plot_data_unpickled):
                return

            combined_error_signal = None
            try:
                if not is_locked:
                    combined_error_signal = combine_error_signal(
                        (
                            plot_data_unpickled["error_signal_1"],
                            plot_data_unpickled.get("error_signal_2"),
                        ),
                        self.parameters.dual_channel.value,
                        self.parameters.channel_mixing.value,
                        self.parameters.combined_offset.value,
                    )

                    if (
                        self.autolock_mode_detector is not None
                        and not self.autolock_mode_detector.done
                    ):
                        self.autolock_mode_detector.handle_new_spectrum(
                            combined_error_signal
                        )
                        self.additional_spectra.append(combined_error_signal)

                        if self.autolock_mode_detector.done:
                            self.start_autolock(self.autolock_mode_detector.mode)
                        else:
                            return

                    if self.algorithm is None and self.parameters.autolock_retrying.value:
                        self._restart_algorithm()

                    if self.algorithm is not None:
                        result = self.algorithm.handle_new_spectrum(
                            combined_error_signal
                        )
                        self._start_lock_timeout_if_required()
                        return result

                else:
                    error_signal = plot_data_unpickled["error_signal"]
                    control_signal = plot_data_unpickled["control_signal"]

                    return self.after_lock(
                        error_signal,
                        control_signal,
                        plot_data_unpickled.get("slow_control_signal"),
                    )

            except Exception:
                if self.should_watch_lock and self.parameters.autolock_retrying.value:
                    # we are trying to relock after loss of lock: don't give up but try
                    # again
                    logger.exception("Error while relocking, trying again")
                    self._handle_failed_relock_attempt(plot_data_unpickled)
                    return

                logger.exception("Error while handling new spectrum")
                self.parameters.autolock_failed.value = True
                self.exposed_stop()

    def record_first_error_signal(self, error_signal, auto_offset):
        (
            mean_signal,
            target_slope_rising,
            target_zoom,
            error_signal_rolled,
            line_width,
            peak_idxs,
        ) = get_lock_point(error_signal, self.x0, self.x1)

        self.central_y = int(mean_signal)

        if auto_offset:
            self.control.exposed_pause_acquisition()
            self.parameters.combined_offset.value = -1 * self.central_y
            error_signal -= self.central_y
            error_signal_rolled -= self.central_y
            self.additional_spectra = [
                s - self.central_y for s in self.additional_spectra
            ]
            self.control.exposed_write_registers()
            self.control.exposed_continue_acquisition()

        self.parameters.target_slope_rising.value = target_slope_rising
        self.control.exposed_write_registers()

        return error_signal, error_signal_rolled, line_width, peak_idxs

    def after_lock(self, error_signal, control_signal, slow_out):
        """
        Called for every acquisition while the laser is locked.

        For the first acquisition after locking, it is checked whether the laser really
        is locked (if `check_lock` is enabled). If lock watching is enabled, every
        following acquisition is checked for loss of lock and relocking is initiated
        automatically if required.
        """
        self._stop_lock_timeout()

        if not self.parameters.autolock_watching.value:
            # first acquisition after the lock was engaged
            logger.debug("after lock")

            if self.parameters.check_lock.value and not check_whether_in_lock(
                self.parameters, control_signal
            ):
                logger.warning("Lock check failed: control signal outside sweep range")
                if self.should_watch_lock:
                    return self.relock("locked outside of the expected sweep range")
                self.exposed_stop()
                self.parameters.autolock_failed.value = True
                return

            self.parameters.autolock_locked.value = True
            if self.parameters.autolock_preparing.value:
                self.parameters.autolock_preparing.value = False

            if self.algorithm is not None:
                self.algorithm.after_lock()

            if self.should_watch_lock:
                # from now on, every new acquisition is checked by the watcher
                self.watcher = LockWatcher(self.parameters, self.line_amplitude)
                self.watcher.start(control_signal)
                self._failed_relock_attempts = 0
                if self.parameters.autolock_retrying.value:
                    self.parameters.autolock_retrying.value = False
                self.parameters.autolock_watching.value = True
                logger.info("Locked, watching lock continuously")
            else:
                self.remove_data_listener()
                self.parameters.autolock_running.value = False
            return

        # we are watching the lock
        if self.watcher is None:
            self.watcher = LockWatcher(self.parameters, self.line_amplitude)
            self.watcher.start(control_signal)
            return

        reason = self.watcher.check(error_signal, control_signal, slow_out)
        if reason is not None:
            self.parameters.autolock_lost_count.value += 1
            self.parameters.autolock_last_lost_reason.value = reason
            self.relock(reason)

    def relock(self, reason: str = ""):
        """
        Relock the laser using the reference spectrum recorded in the first locking
        approach.
        """
        with self._lock:
            if self._stopped:
                return

            logger.warning(f"Relocking. Reason: {reason}")

            # we check each parameter before setting it because otherwise this may crash
            # the client if called very often (e.g.if the autolock continuously fails)
            if not self.parameters.autolock_running.value:
                self.parameters.autolock_running.value = True
            if not self.parameters.autolock_retrying.value:
                self.parameters.autolock_retrying.value = True
            if not self.parameters.autolock_preparing.value:
                self.parameters.autolock_preparing.value = True

            self.watcher = None
            self._stop_lock_timeout()
            self._stop_algorithm_timeout()
            self.reset_properties()
            self._reset_scan()
            self._restore_offset()

            # restart the locking algorithm with the reference spectrum
            try:
                self._restart_algorithm()
            except Exception:
                logger.exception("Unable to restart autolock algorithm")
                self.algorithm = None

            # add a listener that listens for new spectrum data and consequently tries
            # to relock.
            self.add_data_listener()

    def handle_lock_timeout(self):
        """
        Called if the FPGA did not engage the lock within the expected time after it
        was requested.
        """
        with self._lock:
            if self._stopped:
                return
            self._stop_lock_timeout()
            if self.should_watch_lock:
                self._failed_relock_attempts += 1
                self.relock("timeout while waiting for the lock to engage")
            else:
                logger.error("Timeout while waiting for lock. Aborting")
                self.exposed_stop()
                self.parameters.autolock_failed.value = True

    def exposed_stop(self) -> None:
        """Abort any operation."""
        with self._lock:
            self._stopped = True
            self._stop_lock_timeout()
            self._stop_algorithm_timeout()
            self.parameters.autolock_preparing.value = False
            self.parameters.autolock_percentage.value = 0
            self.parameters.autolock_running.value = False
            self.parameters.autolock_locked.value = False
            self.parameters.autolock_watching.value = False
            self.parameters.autolock_retrying.value = False
            self.parameters.fetch_additional_signals.value = True
            self.remove_data_listener()

            self._reset_scan()
            self.parameters.task.value = None

    def _restart_algorithm(self):
        """Create a new instance of the locking algorithm for relocking."""
        mode = self.parameters.autolock_mode.value
        if mode not in (AutolockMode.ROBUST, AutolockMode.SIMPLE):
            mode = AutolockMode.SIMPLE

        additional_spectra = []
        if mode == AutolockMode.ROBUST and isinstance(self.algorithm, RobustAutolock):
            # re-use the spectra that were recorded for the first lock. This way the
            # FPGA autolock is re-armed immediately with the same instructions
            additional_spectra = list(self.algorithm.spectra[1:])

        self.algorithm = None
        self.start_autolock(mode, additional_spectra=additional_spectra)

    def _handle_failed_relock_attempt(self, plot_data_unpickled):
        self._failed_relock_attempts += 1
        self.algorithm = None

        if (
            self.auto_detected
            and self.parameters.watch_lock_redetect_line.value
            and self._failed_relock_attempts >= RELOCK_ATTEMPTS_BEFORE_REDETECTION
            and not self.parameters.lock.value
        ):
            try:
                self._redetect_line_and_restart(plot_data_unpickled)
                return
            except LockLineNotFoundException:
                logger.warning("Automatic line detection failed, trying again")
            except Exception:
                logger.exception("Error while re-detecting line")

        # just try again with the reference spectrum
        try:
            self._restart_algorithm()
        except Exception:
            logger.exception("Unable to restart autolock algorithm")
            self.algorithm = None

    def _redetect_line_and_restart(self, plot_data_unpickled):
        """Detect the best line in the current spectrum and restart the autolock."""
        raw_spectrum = combine_error_signal(
            (
                plot_data_unpickled["error_signal_1"],
                plot_data_unpickled.get("error_signal_2"),
            ),
            self.parameters.dual_channel.value,
            self.parameters.channel_mixing.value,
            0,
        )
        x0, x1 = detect_lock_line(raw_spectrum)
        logger.info(f"Re-detected line at {x0}-{x1}, restarting autolock")
        self.parameters.autolock_detected_line.value = (x0, x1)
        self._failed_relock_attempts = 0
        self.control.exposed_pause_acquisition()
        self.parameters.combined_offset.value = 0
        self.control.exposed_write_registers()
        self.control.exposed_continue_acquisition()
        self.run(
            x0,
            x1,
            raw_spectrum.astype(float),
            should_watch_lock=self.should_watch_lock,
            auto_offset=self.auto_offset,
            auto_detected=True,
            is_retry=True,
        )

    def _restore_offset(self):
        """Restart of the sweep resets the offset, restore it for relocking."""
        if self.auto_offset:
            self.control.exposed_pause_acquisition()
            self.parameters.combined_offset.value = -1 * self.central_y
            self.control.exposed_write_registers()
            self.control.exposed_continue_acquisition()

    def _start_lock_timeout_if_required(self):
        """
        The simple autolock just requests the lock, the FPGA then turns it on once the
        sweep reaches the lock point. Make sure we don't wait forever.
        (The robust autolock has its own timeout.)
        """
        if (
            self._lock_timeout_start is None
            and isinstance(self.algorithm, SimpleAutolock)
            and self.algorithm._done
            and self.parameters.lock.value
        ):
            self._lock_timeout_start = time()
            self.parameters.ping.add_callback(self._check_lock_timeout)

    def _check_lock_timeout(self, ping):
        if self._lock_timeout_start is None:
            return
        time_to_wait = max(
            MIN_LOCK_TIMEOUT,
            10 * sweep_speed_to_time(self.parameters.sweep_speed.value),
        )
        if time() - self._lock_timeout_start > time_to_wait:
            self.handle_lock_timeout()

    def _stop_lock_timeout(self):
        self._lock_timeout_start = None
        self.parameters.ping.remove_callback(self._check_lock_timeout)

    def _stop_algorithm_timeout(self):
        stop_timeout = getattr(self.algorithm, "stop_timeout", None)
        if stop_timeout is not None:
            stop_timeout()

    def _reset_scan(self):
        self.control.exposed_pause_acquisition()

        self.parameters.sweep_amplitude.value = (
            self.parameters.autolock_initial_sweep_amplitude.value
        )
        self.control.exposed_start_sweep()

        self.control.exposed_continue_acquisition()


def get_line_amplitude(error_signal: np.ndarray, peak_idxs) -> float:
    """Return the half peak-to-peak amplitude of the line between `peak_idxs`."""
    return abs(float(error_signal[peak_idxs[1]]) - float(error_signal[peak_idxs[0]])) / 2
