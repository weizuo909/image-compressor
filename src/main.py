from __future__ import annotations

import json
import sys
from pathlib import Path


def _source_root() -> Path:
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass)
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def _load_product_config() -> dict:
    root = _source_root()
    candidates = [
        root / "product.json",
        Path(__file__).resolve().parent / "product.json",
        Path(sys.executable).resolve().parent / "product.json",
        Path(sys.executable).resolve().parent / "src" / "product.json",
    ]
    seen: set[Path] = set()
    for path in candidates:
        try:
            resolved = path.resolve()
        except OSError:
            resolved = path
        if resolved in seen:
            continue
        seen.add(resolved)
        if not path.is_file():
            continue
        return json.loads(path.read_text(encoding="utf-8"))
    raise FileNotFoundError("未找到 product.json，无法确定小程序 operation_id。")


SOURCE_ROOT = _source_root()
if str(SOURCE_ROOT) not in sys.path and not getattr(sys, "frozen", False):
    sys.path.insert(0, str(SOURCE_ROOT))

from zt_practice_workbench.mini_apps.toolbox_program import main as run_program


if __name__ == "__main__":
    # 尽量注入 --operation；若配置缺失则交给 toolbox_program 按文件名/钢印名兜底解析。
    argv = list(sys.argv[1:])
    if not any(arg == "--operation" or arg.startswith("--operation=") for arg in argv):
        try:
            operation_id = str(_load_product_config().get("operation_id", "")).strip()
        except (OSError, json.JSONDecodeError, UnicodeError, TypeError, ValueError):
            operation_id = ""
        if operation_id:
            argv = ["--operation", operation_id, *argv]
    raise SystemExit(run_program(argv))
