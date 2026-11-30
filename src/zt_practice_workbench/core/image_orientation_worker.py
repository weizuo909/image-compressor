from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


IMAGE_ORIENTATION_MODEL_NAME = "PP-LCNet_x1_0_doc_ori"

# 模型文件已随小程序提供，不应在离线场景等待外部模型托管站连通性检查。
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")


def _configure_hidden_windows_subprocesses() -> None:
    """Keep Paddle/PaddleOCR helper commands from flashing console windows."""
    if os.name != "nt" or getattr(subprocess.Popen, "_zt_hidden_windows_default", False):
        return

    original_init = subprocess.Popen.__init__

    def hidden_init(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        kwargs["creationflags"] = int(kwargs.get("creationflags") or 0) | subprocess.CREATE_NO_WINDOW
        startup_info = kwargs.get("startupinfo")
        if startup_info is None:
            startup_info = subprocess.STARTUPINFO()
        startup_info.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startup_info.wShowWindow = subprocess.SW_HIDE
        kwargs["startupinfo"] = startup_info
        original_init(self, *args, **kwargs)

    subprocess.Popen.__init__ = hidden_init  # type: ignore[method-assign]
    setattr(subprocess.Popen, "_zt_hidden_windows_default", True)


def _probe_runtime() -> int:
    try:
        import paddle
        import paddleocr

        ok = hasattr(paddleocr, "DocImgOrientationClassification")
        payload = {
            "ok": "true" if ok else "false",
            "python": sys.version.split()[0],
            "paddle": str(getattr(paddle, "__version__", "")),
            "paddleocr": str(getattr(paddleocr, "__version__", "")),
            "error": "" if ok else "PaddleOCR 缺少 DocImgOrientationClassification",
        }
    except Exception as exc:  # noqa: BLE001 - probe must report native runtime failures.
        payload = {
            "ok": "false",
            "error": f"{exc.__class__.__name__}: {exc}",
        }
    print(json.dumps(payload, ensure_ascii=False), flush=True)
    return 0


def _ascii_safe_model_dir(source: Path) -> Path:
    """Paddle 的 Windows 原生层无法稳定打开含中文字符的模型路径。"""
    resolved = source.expanduser().resolve()
    try:
        str(resolved).encode("ascii")
        return resolved
    except UnicodeEncodeError:
        pass
    fingerprint = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:16]
    program_data = Path(os.environ.get("PROGRAMDATA", tempfile.gettempdir()))
    candidates = (
        program_data / "ZhonghanTiandao" / "PracticeWorkbench" / "ModelCache" / fingerprint,
        Path(tempfile.gettempdir()) / "ZhonghanTiandaoModelCache" / fingerprint,
    )
    last_error: OSError | None = None
    for cache_dir in candidates:
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            for item in resolved.iterdir():
                if not item.is_file():
                    continue
                target = cache_dir / item.name
                if target.is_file() and target.stat().st_size == item.stat().st_size:
                    continue
                shutil.copy2(item, target)
            if (cache_dir / "inference.pdiparams").is_file() and (cache_dir / "inference.json").is_file():
                return cache_dir
        except OSError as exc:
            last_error = exc
    raise RuntimeError(f"无法准备 PP-LCNet 英文模型缓存路径：{last_error}")


def _load_image(path: Path):
    from PIL import Image, ImageOps
    import numpy as np

    image = Image.open(path)
    try:
        normalized = ImageOps.exif_transpose(image)
        normalized.load()
        if normalized.mode not in {"RGB", "L"}:
            normalized = normalized.convert("RGB")
        return np.asarray(normalized)
    finally:
        image.close()


def _first_value(value):
    if isinstance(value, (str, bytes)):
        return value
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        if not value:
            raise RuntimeError("PP-LCNet 返回空结果。")
        return value[0]
    try:
        return next(iter(value))
    except StopIteration as exc:
        raise RuntimeError("PP-LCNet 返回空结果。") from exc
    except TypeError:
        return value


def _result_payload(result):
    if isinstance(result, dict):
        value = result.get("res", result)
        if isinstance(value, dict):
            return value
    for attr in ("res", "json", "data"):
        value = getattr(result, attr, None)
        if isinstance(value, dict):
            nested = value.get("res", value)
            return nested if isinstance(nested, dict) else value
    raise RuntimeError("PP-LCNet 返回结果格式无法识别。")


def _normalize_angle(value: int) -> int:
    angle = value % 360
    if angle not in {0, 90, 180, 270}:
        raise RuntimeError(f"PP-LCNet 返回了不支持的方向角度：{value}")
    return angle


def _predict(model, image_path: Path) -> dict[str, object]:
    start = time.perf_counter()
    model_input = _load_image(image_path)
    output = model.predict(input=model_input, batch_size=1)
    first = next(iter(output), None)
    if first is None:
        raise RuntimeError("PP-LCNet 未返回方向识别结果。")
    payload = _result_payload(first)
    label_names = payload.get("label_names")
    scores = payload.get("scores")
    if not label_names or not scores:
        raise RuntimeError("PP-LCNet 返回结果缺少 label_names 或 scores。")
    angle = _normalize_angle(int(str(_first_value(label_names)).replace("°", "").strip()))
    confidence = float(_first_value(scores))
    return {
        "ok": True,
        "angle": angle,
        "confidence": confidence,
        "model_name": IMAGE_ORIENTATION_MODEL_NAME,
        "elapsed_ms": int((time.perf_counter() - start) * 1000),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()

    _configure_hidden_windows_subprocesses()
    if args.probe:
        return _probe_runtime()
    if not args.model_dir:
        parser.error("--model-dir is required unless --probe is used")

    from paddleocr import DocImgOrientationClassification

    model_dir = _ascii_safe_model_dir(Path(args.model_dir))
    model = DocImgOrientationClassification(
        model_name=IMAGE_ORIENTATION_MODEL_NAME,
        model_dir=str(model_dir),
        device=args.device,
        enable_hpi=False,
    )
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
            if payload.get("action") == "shutdown":
                return 0
            image_path = Path(str(payload["image_path"])).expanduser().resolve()
            response = _predict(model, image_path)
        except Exception as exc:  # noqa: BLE001 - worker must return structured errors.
            response = {
                "ok": False,
                "message": str(exc) or exc.__class__.__name__,
                "error_type": exc.__class__.__name__,
            }
        print(json.dumps(response, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
