"""Reconnect the model transport and resend only the current observation."""
import json
import subprocess
import time

class ModelConnection:
    def __init__(self, command, errors):
        self.command = command
        self.errors = errors
        self.worker = None
        self.ready = None

    def connect(self):
        for attempt in range(6):
            self.worker = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.errors, text=True)
            line = self.worker.stdout.readline()
            if line:
                info = json.loads(line)
                if self.ready and info["sha256"] != self.ready["sha256"]:
                    raise RuntimeError("Adapter changed during reconnection")
                self.ready = info
                return info
            self.close()
            time.sleep(3 + attempt)
        raise ConnectionError("Could not connect to bounded model job")

    def predict(self, request):
        for _ in range(4):
            try:
                self.worker.stdin.write(json.dumps(request) + "\n")
                self.worker.stdin.flush()
                line = self.worker.stdout.readline()
                if line:
                    return json.loads(line)
            except (BrokenPipeError, ConnectionResetError):
                pass
            self.close()
            self.connect()
        raise ConnectionError("Model connection lost repeatedly on the same step")

    def close(self, complete=False):
        if self.worker is None:
            return
        try:
            if complete:
                self.worker.stdin.write("COMPLETE\n")
                self.worker.stdin.flush()
            self.worker.stdin.close()
        except BrokenPipeError:
            pass
        self.worker.wait()
        self.worker = None
