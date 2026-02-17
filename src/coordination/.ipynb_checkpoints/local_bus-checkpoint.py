import zmq
import threading
import json

class LocalBus:
    def __init__(self):
        self.context = zmq.Context()
        self.pub = self.context.socket(zmq.PUB)
        self.pub.bind("tcp://*:5555")  # Pub for progress
        self.sub_thread = threading.Thread(target=self._subscribe)
        self.sub_thread.start()

    def emit_progress(self, task_id, state, message):
        """Emit to swarm (heartbeats, states: Planning, Executing, etc.)"""
        payload = json.dumps({"task_id": task_id, "state": state, "message": message})
        self.pub.send_string(payload)

    def _subscribe(self):
        sub = self.context.socket(zmq.SUB)
        sub.connect("tcp://localhost:5555")
        sub.setsockopt_string(zmq.SUBSCRIBE, "")
        while True:
            msg = sub.recv_string()
            # Handle events (e.g., success signal -> activate dependent)

# MVP: Add sqlite insert for persistence
