"""Run one controller-validated request inside the isolated training environment."""

import json
import os
import sys
from pathlib import Path


def main():
    recipe, output, payload = sys.argv[1:]
    request = json.loads(payload)
    for name in list(os.environ):
        if name.startswith(("CODEX_", "OPENAI_")):
            del os.environ[name]
    pythonpath = os.environ.get("PYTHONPATH")
    os.environ.update(RSI_RECIPE=recipe, RSI_OUTPUT=output, PYTHONDONTWRITEBYTECODE="1",
                      RSI_RANKS=str(len(os.getenv("ASCEND_RT_VISIBLE_DEVICES", "").split(","))),
                      PYTHONPATH=os.getcwd() + (os.pathsep + pythonpath if pythonpath else ""))
    argv = request["argv"]
    if request["script"]:
        path = Path(output) / "probe.py"
        path.write_text(request["script"], encoding="utf-8")
        argv = [sys.executable, str(path), *argv]
    os.execvp(argv[0], argv)


if __name__ == "__main__":
    main()
