"""Bound a single simulation job to a local Unix socket on the inference host.

The client can retry an image after a network loss because prediction is stateless.
Only the owner of the run directory can access the Unix socket.
"""
from pathlib import Path
import socket
import sys
import subprocess
import time

root = Path(sys.argv[2])
address = str(root / "policy.sock")
if sys.argv[1] == "serve":
    worker = subprocess.Popen([sys.executable, "-u", *sys.argv[3:]], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        ready = worker.stdout.readline()
        if not ready:
            raise RuntimeError("Model initialization failed")
        (root / "model.json").write_bytes(ready)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
            server.bind(address)
            server.listen(1)
            server.settimeout(480)
            budget = 250
            while budget:
                try:
                    conn, _ = server.accept()
                except TimeoutError:
                    break
                with conn:
                    conn.settimeout(480)
                    try:
                        conn.sendall(ready)
                        with conn.makefile("rb") as src:
                            for request in src:
                                if request.strip() == b"COMPLETE":
                                    budget = 0
                                    break
                                worker.stdin.write(request)
                                worker.stdin.flush()
                                prediction = worker.stdout.readline()
                                if not prediction:
                                    raise RuntimeError("Model stopped during prediction")
                                budget -= 1
                                conn.sendall(prediction)
                                if budget == 0:
                                    break
                    except (BrokenPipeError, ConnectionResetError, TimeoutError):
                        continue
    finally:
        worker.stdin.close()
        worker.wait()
        (root / "finished").write_text("complete\n")
elif sys.argv[1] == "connect":
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        for _ in range(900):
            if (root / "finished").exists():
                raise SystemExit("Remote job has ended")
            try:
                client.connect(address)
                break
            except (FileNotFoundError, ConnectionRefusedError):
                time.sleep(2)
        else:
            raise SystemExit("Timed out waiting for model")
        with client.makefile("rb") as answers:
            sys.stdout.buffer.write(answers.readline())
            sys.stdout.buffer.flush()
            for request in sys.stdin.buffer:
                client.sendall(request)
                if request.strip() == b"COMPLETE":
                    break
                result = answers.readline()
                if not result:
                    break
                sys.stdout.buffer.write(result)
                sys.stdout.buffer.flush()
