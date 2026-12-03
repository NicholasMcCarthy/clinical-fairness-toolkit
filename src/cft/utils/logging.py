from __future__ import annotations

import datetime as _dt
import json
import sys
from dataclasses import dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class Logger:
    run_id: Optional[str] = None

    def info(self, msg: str, **fields: object) -> None:
        self._log("INFO", msg, fields)

    def warning(self, msg: str, **fields: object) -> None:
        self._log("WARNING", msg, fields)

    def error(self, msg: str, **fields: object) -> None:
        self._log("ERROR", msg, fields)

    def _log(self, level: str, msg: str, fields: Dict[str, object]) -> None:
        payload: Dict[str, object] = {
            "ts": _dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "level": level,
            "msg": msg,
        }
        if self.run_id is not None:
            payload["run_id"] = self.run_id
        for k, v in fields.items():
            payload[k] = v
        sys.stderr.write(json.dumps(payload, sort_keys=True) + "\n")
