#!/Users/ian/.pyenv/versions/3.11.0/bin/python3
"""
Foci Browser Eyes — Native Messaging Host

Bridges Chrome's native messaging protocol (4-byte length-prefixed JSON on
stdin/stdout) to a local TCP server that the BrowserSkill connects to.

Flow:
  BrowserSkill ──TCP──▶ this host ──native-msg──▶ Chrome extension
                                  ◀──native-msg──
  BrowserSkill ◀──TCP──

The host runs in two modes:
  1. Launched by Chrome (native messaging) — binds a TCP server on a free port,
     writes the port to a well-known file, then bridges messages.
  2. (Standalone testing) — just echoes commands for debugging.
"""

import json
import os
import struct
import sys
import socket
import threading
import tempfile

PORT_FILE = os.path.join(tempfile.gettempdir(), "foci_browser_port")

# ── Native messaging I/O ────────────────────────────────────────────

def read_native_message():
    """Read a single native message from stdin."""
    raw_length = sys.stdin.buffer.read(4)
    if not raw_length or len(raw_length) < 4:
        return None
    length = struct.unpack("<I", raw_length)[0]
    data = sys.stdin.buffer.read(length)
    if not data:
        return None
    return json.loads(data.decode("utf-8"))


def write_native_message(msg):
    """Write a single native message to stdout."""
    encoded = json.dumps(msg).encode("utf-8")
    sys.stdout.buffer.write(struct.pack("<I", len(encoded)))
    sys.stdout.buffer.write(encoded)
    sys.stdout.buffer.flush()


# ── TCP bridge ───────────────────────────────────────────────────────

class BridgeServer:
    """TCP server that BrowserSkill connects to.  Forwards requests to Chrome
    and returns responses."""

    def __init__(self):
        self._lock = threading.Lock()
        self._pending = {}  # id -> threading.Event
        self._results = {}  # id -> response dict
        self._next_id = 0

    def send_to_chrome(self, action, params=None):
        """Send a command to Chrome via native messaging and wait for reply."""
        with self._lock:
            cmd_id = self._next_id
            self._next_id += 1

        event = threading.Event()
        self._pending[cmd_id] = event

        write_native_message({
            "id": cmd_id,
            "action": action,
            "params": params or {},
        })

        event.wait(timeout=60)

        result = self._results.pop(cmd_id, {"ok": False, "error": "Timeout"})
        self._pending.pop(cmd_id, None)
        return result

    def receive_from_chrome(self, msg):
        """Called when a response arrives from Chrome."""
        cmd_id = msg.get("id")
        if cmd_id is not None and cmd_id in self._pending:
            self._results[cmd_id] = msg
            self._pending[cmd_id].set()

    def handle_client(self, conn):
        """Handle a single TCP client (BrowserSkill)."""
        buf = b""
        try:
            while True:
                data = conn.recv(65536)
                if not data:
                    break
                buf += data

                # Messages are newline-delimited JSON
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    try:
                        request = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    action = request.get("action", "")
                    params = request.get("params", {})
                    result = self.send_to_chrome(action, params)

                    response = json.dumps(result) + "\n"
                    conn.sendall(response.encode("utf-8"))
        except (ConnectionResetError, BrokenPipeError):
            pass
        finally:
            conn.close()

    def start(self):
        """Start TCP server on a free port, write port to file."""
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        port = srv.getsockname()[1]
        srv.listen(4)

        with open(PORT_FILE, "w") as f:
            f.write(str(port))

        def accept_loop():
            while True:
                conn, _ = srv.accept()
                t = threading.Thread(target=self.handle_client, args=(conn,), daemon=True)
                t.start()

        thread = threading.Thread(target=accept_loop, daemon=True)
        thread.start()
        return port


# ── Main ─────────────────────────────────────────────────────────────

def main():
    bridge = BridgeServer()
    port = bridge.start()

    # Also write a startup ack so BrowserSkill knows we're ready
    sys.stderr.write(f"[foci_browser_host] TCP bridge on port {port}\n")
    sys.stderr.flush()

    # Main loop: read native messages from Chrome, dispatch responses
    while True:
        msg = read_native_message()
        if msg is None:
            break
        bridge.receive_from_chrome(msg)

    # Cleanup
    try:
        os.unlink(PORT_FILE)
    except OSError:
        pass


if __name__ == "__main__":
    main()
