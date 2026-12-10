# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""Stand-alone fake benchmark worker (stdlib only): speaks the JSON-lines protocol of worker/main.py, so the
real ``runner.Worker`` (subprocess, reader threads, timeouts, kill) can be tested without a PGM build.

Copied by the tests to ``<tmp>/worker/main.py`` next to a dummy ``gridgen.py``; ``hello`` reports the hashes of
both, like the real worker. Extra commands drive the failure paths: ``fail`` (error reply), ``garbage`` (an
unparsable reply line, then a normal one), ``die`` (exit without reply), ``hang`` (no reply)."""

import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def file_hash(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()[:16]


def reply(obj: dict) -> None:
    sys.stdout.write("@@" + json.dumps(obj) + "\n")
    sys.stdout.flush()


def main() -> None:
    sys.stderr.write("fake worker started\n")
    sys.stderr.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        cmd = msg.get("cmd")
        if cmd == "exit":
            reply({"ok": True})
            return
        if cmd == "hello":
            reply(
                {
                    "ok": True,
                    "pid": os.getpid(),
                    "pgm_file": os.environ.get("FAKEWORKER_PGM_FILE", ""),
                    "platform": os.environ.get("FAKEWORKER_PLATFORM", sys.platform),
                    "affinity": json.loads(os.environ.get("FAKEWORKER_AFFINITY", "null")),
                    "numpy_version": "2.5.5",
                    "worker_files": {f: file_hash(os.path.join(HERE, f)) for f in ("main.py", "gridgen.py")},
                }
            )
        elif cmd == "prepare":
            reply({"ok": True, "fingerprint": "fp-" + msg["case"]["id"]})
        elif cmd == "rep":
            reply({"ok": True, "init_wall": 0.001, "calc_wall": 0.002, "init_cycles": 3000000, "calc_cycles": 6000000})
        elif cmd == "fail":
            reply({"ok": False, "error": "Traceback (most recent call last):\n  ...\nValueError: nope\n\n"})
        elif cmd == "fail_empty":
            reply({"ok": False})
        elif cmd == "garbage":
            sys.stdout.write("@@{not json\n")
            sys.stdout.write("plain output without the marker\n")
            reply({"ok": True, "after": "garbage"})
        elif cmd == "die":
            sys.stderr.write("dying on purpose\n")
            sys.stderr.flush()
            os._exit(3)
        elif cmd == "hang":
            time.sleep(60)
        else:
            reply({"ok": False, "error": f"KeyError: {cmd!r}"})


if __name__ == "__main__":
    main()
