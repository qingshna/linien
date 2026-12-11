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

from linien_gui.utils import get_linien_app_instance, param2ui
from PyQt5 import QtCore, QtWidgets


class LockStatusPanel(QtWidgets.QWidget):
    def __init__(self, *args, **kwargs):
        super(LockStatusPanel, self).__init__(*args, **kwargs)
        self.app = get_linien_app_instance()
        self.app.connection_established.connect(self.on_connection_established)
        QtCore.QTimer.singleShot(100, self.ready)

    def ready(self):
        self.parent = self.parent()
        self.parent.stopLockPushButton.clicked.connect(self.on_stop_lock)
        self.parent.controlSignalHistoryLengthSpinBox.setKeyboardTracking(False)
        self.parent.controlSignalHistoryLengthSpinBox.valueChanged.connect(
            self.on_control_signal_history_length_changed
        )

    def on_connection_established(self):
        self.parameters = self.app.parameters
        self.control = self.app.control

        def update_status(_):
            locked = self.parameters.lock.value
            task = self.parameters.task.value
            al_failed = self.parameters.autolock_failed.value
            running = self.parameters.autolock_running.value
            retrying = self.parameters.autolock_retrying.value
            percentage = self.parameters.autolock_percentage.value
            preparing = self.parameters.autolock_preparing.value
            lost_count = self.parameters.autolock_lost_count.value
            last_reason = self.parameters.autolock_last_lost_reason.value

            if locked or (task is not None and not al_failed):
                self.show()
            else:
                self.hide()

            if task:
                watching = self.parameters.autolock_watching.value
            else:
                running = False
                watching = False

            def set_text(text):
                self.parent.lock_status.setText(text)

            if not running and locked:
                set_text("Locked!")
            elif running and watching:
                set_text("Locked! Watching continuously...")
            elif running and not watching and not locked:
                if retrying:
                    set_text("Lock lost — scanning to relock...")
                elif preparing:
                    set_text(f"Autolock is running... Analyzing data ({percentage} %%)")
                else:
                    set_text("Autolock is running...")
            elif running and locked and not watching:
                set_text("Engaging lock...")

            if hasattr(self.parent, "lock_status_details"):
                if lost_count > 0:
                    details = f"Relocks: {lost_count}"
                    if last_reason:
                        details += f" (last: {last_reason})"
                    self.parent.lock_status_details.setText(details)
                    self.parent.lock_status_details.setVisible(True)
                else:
                    self.parent.lock_status_details.setText("")
                    self.parent.lock_status_details.setVisible(False)

        for param in (
            self.parameters.lock,
            self.parameters.task,
            self.parameters.autolock_running,
            self.parameters.autolock_preparing,
            self.parameters.autolock_watching,
            self.parameters.autolock_failed,
            self.parameters.autolock_locked,
            self.parameters.autolock_retrying,
            self.parameters.autolock_percentage,
            self.parameters.autolock_lost_count,
            self.parameters.autolock_last_lost_reason,
        ):
            param.add_callback(update_status)

        param2ui(
            self.parameters.control_signal_history_length,
            self.parent.controlSignalHistoryLengthSpinBox,
        )

    def on_stop_lock(self):
        self.parameters.fetch_additional_signals.value = True
        self.parameters.autolock_detected_line.value = None

        while self.parameters.task.value is not None:
            task = self.parameters.task.value
            task.stop()
            if self.parameters.task.value is task:
                self.parameters.task.value = None

        self.control.exposed_start_sweep()

    def on_control_signal_history_length_changed(self):
        self.parameters.control_signal_history_length.value = (
            self.parent.controlSignalHistoryLengthSpinBox.value()
        )
