"""Single-instance enforcement and foreground activation over Qt local sockets."""

from __future__ import annotations

import ctypes
import sys

from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtNetwork import QAbstractSocket, QLocalServer, QLocalSocket

from utils.logger import get_logger

_logger = get_logger(__name__)

_ACTIVATE_MESSAGE = b"ACTIVATE\n"
_ASFW_ANY = -1


class SingleInstanceGuard(QObject):
    """Ensures only one GUI instance runs and forwards second-launch focus requests."""

    activation_requested = pyqtSignal()

    def __init__(self, server_name: str = "Audix.SingleInstance.v1", parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._server_name = server_name
        self._server: QLocalServer | None = None

    def try_activate_existing(self, timeout_ms: int = 400) -> bool:
        """If another instance is listening, ask it to show its window and return True."""
        socket = QLocalSocket(self)
        socket.connectToServer(self._server_name)
        if not socket.waitForConnected(timeout_ms):
            return False

        if sys.platform == "win32":
            ctypes.windll.user32.AllowSetForegroundWindow(_ASFW_ANY)

        socket.write(_ACTIVATE_MESSAGE)
        socket.flush()
        socket.waitForBytesWritten(timeout_ms)
        socket.disconnectFromServer()
        return True

    def start_listening(self) -> bool:
        """Start listening for activation messages from secondary launches."""
        server = QLocalServer(self)
        server.newConnection.connect(self._on_new_connection)
        if not server.listen(self._server_name):
            if server.serverError() == QAbstractSocket.SocketError.AddressInUseError and not self.try_activate_existing():
                QLocalServer.removeServer(self._server_name)
                if not server.listen(self._server_name):
                    _logger.warning("Failed to bind single-instance server '%s': %s", self._server_name, server.errorString())
                    server.deleteLater()
                    return False
            else:
                _logger.warning("Single-instance server '%s' already active: %s", self._server_name, server.errorString())
                server.deleteLater()
                return False

        self._server = server
        return True

    def _on_new_connection(self) -> None:
        if self._server is None:
            return
        while self._server.hasPendingConnections():
            client = self._server.nextPendingConnection()
            if client is None:
                continue
            client.readyRead.connect(lambda c=client: self._handle_client_data(c))
            client.disconnected.connect(client.deleteLater)
            if client.bytesAvailable() > 0:
                self._handle_client_data(client)

    def _handle_client_data(self, client: QLocalSocket) -> None:
        payload = client.readAll().data()
        if b"ACTIVATE" in payload:
            self.activation_requested.emit()
            client.disconnectFromServer()

    def close(self) -> None:
        """Stop listening and clean up the local server."""
        if self._server is not None:
            self._server.close()
            self._server.deleteLater()
            self._server = None
