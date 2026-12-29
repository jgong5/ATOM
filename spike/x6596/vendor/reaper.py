# PID 1 for the spike containers (podman --init has no catatonit on AAC): reap every child, exit on SIGTERM.
import os, signal, time
signal.signal(signal.SIGTERM, lambda *a: os._exit(0))
while True:
    try:
        os.wait()
    except ChildProcessError:
        time.sleep(2)
