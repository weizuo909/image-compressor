from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Protocol
import atexit
import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time

IMAGE_ORIENTATION_MODEL_NAME = "PP-LCNet_x1_0_doc_ori"
SUPPORTED_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
SUPPORTED_ORIENTATION_EXTENSIONS = (*SUPPORTED_IMAGE_EXTENSIONS, ".pdf")
DEFAULT_CONFIDENCE_THRESHOLD = 0.80
EXIF_ORIENTATION_TAG = 274
PDF_ORIENTATION_RENDER_DPI = 144


def _hidden_subprocess_kwargs() -> dict[str, object]:
    if os.name != "nt":
        return {}
    startup_info = subprocess.STARTUPINFO()
    startup_info.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startup_info.wShowWindow = subprocess.SW_HIDE
    return {
        "creationflags": subprocess.CREATE_NO_WINDOW,
        "startupinfo": startup_info,
    }


def _sidecar_python_executable(runtime_python: Path) -> Path:
    """Prefer the windowless interpreter while preserving stdio worker pipes."""
    if os.name == "nt" and runtime_python.name.casefold() == "python.exe":
        pythonw = runtime_python.with_name("pythonw.exe")
        if pythonw.is_file():
            return pythonw
    return runtime_python


def _shared_paddleocr_runtime_roots() -> list[Path]:
    roots = [
        Path(os.environ.get("PROGRAMDATA", r"C:\ProgramData"))
        / "ZhonghanTiandao"
        / "PracticeWorkbench"
        / "Runtime"
        / "paddleocr-py312"
    ]
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        roots.append(Path(local_app) / "ZhonghanTiandao" / "PracticeWorkbench" / "Runtime" / "paddleocr-py312")
    return roots


def _shared_doc_orientation_model_dir() -> Path | None:
    env_value = os.getenv("ZT_WORKBENCH_DOC_ORIENTATION_MODEL_DIR")
    candidates = []
    if env_value:
        candidates.append(Path(env_value))
    candidates.append(
        Path(os.environ.get("PROGRAMDATA", r"C:\ProgramData"))
        / "ZhonghanTiandao"
        / "PracticeWorkbench"
        / "Runtime"
        / "models"
        / IMAGE_ORIENTATION_MODEL_NAME
    )
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        candidates.append(
            Path(local_app)
            / "ZhonghanTiandao"
            / "PracticeWorkbench"
            / "Runtime"
            / "models"
            / IMAGE_ORIENTATION_MODEL_NAME
        )
    for candidate in candidates:
        if (candidate / "inference.pdiparams").is_file():
            return candidate
    return None


def _sidecar_environment(runtime_python: Path) -> dict[str, str]:
    try:
        from zt_practice_workbench.core.process_environment import sanitized_subprocess_environment

        env = sanitized_subprocess_environment(prepend_path=runtime_python.parent)
    except Exception:
        env = os.environ.copy()
        for name in ("PYTHONHOME", "PYTHONPATH", "PYTHONUSERBASE"):
            env.pop(name, None)
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    env["PYTHONNOUSERSITE"] = "1"
    extras = [str(runtime_python.parent), str(runtime_python.parent / "DLLs")]
    paddle_libs = runtime_python.parent / "Lib" / "site-packages" / "paddle" / "libs"
    if paddle_libs.is_dir():
        extras.append(str(paddle_libs))
    env["PATH"] = os.pathsep.join([*extras, env.get("PATH", "")])
    return env


class ImageOrientationError(Exception):
    pass


@dataclass(frozen=True)
class ImageOrientationPrediction:
    angle: int
    confidence: float
    model_name: str = IMAGE_ORIENTATION_MODEL_NAME
    backend: str = "paddleocr"
    elapsed_ms: int = 0


@dataclass(frozen=True)
class ImageOrientationItemResult:
    input_path: Path
    status: str
    output_path: Path | None = None
    message: str = ""
    error_code: str = ""
    route: str = "PP-LCNet 文档方向归正"
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ImageOrientationBatchResult:
    items: tuple[ImageOrientationItemResult, ...]
    input_count: int
    success_count: int
    failure_count: int


@dataclass(frozen=True)
class ImageOrientationRuntimeStatus:
    available: bool
    status: str
    title: str
    message: str
    action_hint: str = ""
    model_dir: str = ""
    details: Mapping[str, str] = field(default_factory=dict)


class ImageOrientationClassifier(Protocol):
    def predict(self, input_path: Path) -> ImageOrientationPrediction:
        ...


ProgressCallback = Callable[[int, str], None]


class PaddleOCRDocOrientationClassifier:
    def __init__(
        self,
        *,
        model_dir: str | Path | None = None,
        device: str = "cpu",
        batch_size: int = 1,
    ) -> None:
        self.model_dir = Path(model_dir).expanduser().resolve() if model_dir else default_doc_orientation_model_dir()
        self.device = device
        self.batch_size = max(1, int(batch_size))
        self._model: Any = None
        self._sidecar: PaddleOCRSidecarOrientationClassifier | None = None
        self._lock = threading.Lock()

    def predict(self, input_path: Path) -> ImageOrientationPrediction:
        start = time.perf_counter()
        sidecar = self._sidecar_classifier_if_needed()
        if sidecar is not None:
            return sidecar.predict(input_path)
        model_input = _load_classifier_image(input_path)
        with self._lock:
            model = self._load_model()
            try:
                output = model.predict(input=model_input, batch_size=self.batch_size)
            except TypeError:
                output = model.predict(model_input)
            first_result = next(iter(output), None)
        if first_result is None:
            raise ImageOrientationError("PP-LCNet 未返回方向识别结果。")
        angle, confidence = _parse_paddleocr_orientation_result(first_result)
        return ImageOrientationPrediction(
            angle=angle,
            confidence=confidence,
            elapsed_ms=int((time.perf_counter() - start) * 1000),
        )

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        if not self.model_dir.exists():
            raise ImageOrientationError(
                f"缺少内置 {IMAGE_ORIENTATION_MODEL_NAME} 模型目录：{self.model_dir}"
            )
        if not (self.model_dir / "inference.pdiparams").exists():
            raise ImageOrientationError(
                f"内置 {IMAGE_ORIENTATION_MODEL_NAME} 模型不完整，缺少 inference.pdiparams。"
            )
        runtime_status = check_image_orientation_runtime(self.model_dir)
        if not runtime_status.available:
            hint = f" {runtime_status.action_hint}" if runtime_status.action_hint else ""
            raise ImageOrientationError(f"{runtime_status.message}{hint}")
        if runtime_status.status == "sidecar_available":
            sidecar = self._sidecar_classifier_if_needed()
            if sidecar is None:
                raise ImageOrientationError("内置 PaddleOCR 运行时可用，但 sidecar 初始化失败。")
            self._model = sidecar
            return self._model
        try:
            from paddleocr import DocImgOrientationClassification
        except Exception as exc:  # noqa: BLE001 - PaddleOCR 可能因原生库缺失抛 OSError/RuntimeError。
            raise ImageOrientationError(f"PaddleOCR 运行时导入失败：{exc}") from exc
        kwargs: dict[str, Any] = {
            "model_name": IMAGE_ORIENTATION_MODEL_NAME,
            "model_dir": str(self.model_dir),
            "device": self.device,
            "enable_hpi": False,
        }
        try:
            self._model = DocImgOrientationClassification(**kwargs)
        except TypeError:
            kwargs.pop("enable_hpi", None)
            try:
                self._model = DocImgOrientationClassification(**kwargs)
            except TypeError:
                kwargs.pop("device", None)
            self._model = DocImgOrientationClassification(**kwargs)
        return self._model

    def _sidecar_classifier_if_needed(self) -> "PaddleOCRSidecarOrientationClassifier | None":
        if _module_can_be_imported("paddle") and _module_can_be_imported("paddleocr"):
            return None
        runtime_python = find_bundled_paddleocr_python()
        if runtime_python is None:
            return None
        if self._sidecar is None:
            self._sidecar = PaddleOCRSidecarOrientationClassifier(
                model_dir=self.model_dir,
                runtime_python=runtime_python,
                device=self.device,
            )
        return self._sidecar


class PaddleOCRSidecarOrientationClassifier:
    def __init__(self, *, model_dir: Path, runtime_python: Path, device: str = "cpu") -> None:
        self.model_dir = model_dir
        self.runtime_python = runtime_python
        self.device = device
        self._process: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self._closed = False
        atexit.register(self.close)

    def predict(self, input_path: Path) -> ImageOrientationPrediction:
        start = time.perf_counter()
        with self._lock:
            response = self._predict_locked(input_path)
        return ImageOrientationPrediction(
            angle=int(response["angle"]),
            confidence=float(response["confidence"]),
            model_name=str(response.get("model_name") or IMAGE_ORIENTATION_MODEL_NAME),
            backend="paddleocr-sidecar",
            elapsed_ms=int((time.perf_counter() - start) * 1000),
        )

    def close(self) -> None:
        self._closed = True
        process = self._process
        self._process = None
        if process is None:
            return
        try:
            if process.stdin:
                process.stdin.write(json.dumps({"action": "shutdown"}, ensure_ascii=False) + "\n")
                process.stdin.flush()
        except Exception:
            pass
        try:
            process.wait(timeout=2)
        except Exception:
            process.kill()

    def _predict_locked(self, input_path: Path) -> Mapping[str, Any]:
        if self._closed:
            raise ImageOrientationError("PaddleOCR 方向分类运行时已关闭。")
        process = self._ensure_process()
        payload = {"image_path": str(input_path.expanduser().resolve())}
        try:
            assert process.stdin is not None
            assert process.stdout is not None
            process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            process.stdin.flush()
            line = ""
            for _ in range(50):
                candidate = process.stdout.readline()
                if not candidate:
                    line = ""
                    break
                if candidate.lstrip().startswith("{"):
                    line = candidate
                    break
        except Exception as exc:
            self._restart_process()
            raise ImageOrientationError(f"内置 PaddleOCR 运行时通信失败：{exc}") from exc
        if not line:
            stderr = self._read_process_stderr(process)
            self._restart_process()
            raise ImageOrientationError(f"内置 PaddleOCR 运行时未返回结果。{stderr}")
        try:
            response = json.loads(line)
        except json.JSONDecodeError as exc:
            self._restart_process()
            raise ImageOrientationError(f"内置 PaddleOCR 运行时返回了无法解析的结果：{line[:200]}") from exc
        if not response.get("ok"):
            raise ImageOrientationError(str(response.get("message") or "内置 PaddleOCR 运行时识别失败。"))
        return response

    def _ensure_process(self) -> subprocess.Popen[str]:
        if self._process is not None and self._process.poll() is None:
            return self._process
        worker = image_orientation_worker_path()
        command = [
            str(_sidecar_python_executable(self.runtime_python)),
            "-u",
            str(worker),
            "--model-dir",
            str(self.model_dir),
            "--device",
            self.device,
        ]
        self._process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=str(self.runtime_python.parent),
            env=_sidecar_environment(self.runtime_python),
            **_hidden_subprocess_kwargs(),
        )
        return self._process

    def _restart_process(self) -> None:
        process = self._process
        self._process = None
        if process is None:
            return
        try:
            process.kill()
        except Exception:
            pass

    @staticmethod
    def _read_process_stderr(process: subprocess.Popen[str]) -> str:
        if process.stderr is None:
            return ""
        try:
            return process.stderr.read(1000).strip()
        except Exception:
            return ""


def default_doc_orientation_model_dir() -> Path:
    shared = _shared_doc_orientation_model_dir()
    if shared is not None:
        return shared
    relative = Path("zt_practice_workbench") / "assets" / "models" / IMAGE_ORIENTATION_MODEL_NAME
    if hasattr(sys, "_MEIPASS"):
        return Path(str(getattr(sys, "_MEIPASS"))) / relative
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        internal = exe_dir / "_internal" / relative
        if internal.exists():
            return internal
        return exe_dir / relative
    return Path(__file__).resolve().parents[1] / "assets" / "models" / IMAGE_ORIENTATION_MODEL_NAME


def image_orientation_worker_path() -> Path:
    if hasattr(sys, "_MEIPASS"):
        candidate = Path(str(getattr(sys, "_MEIPASS"))) / "zt_practice_workbench" / "core" / "image_orientation_worker.py"
        if candidate.exists():
            return candidate
    return Path(__file__).resolve().with_name("image_orientation_worker.py")


def find_bundled_paddleocr_python() -> Path | None:
    env_value = os.getenv("ZT_WORKBENCH_PADDLEOCR_PYTHON")
    candidates: list[Path] = []
    if env_value:
        candidates.append(Path(env_value).expanduser())
    repo_root = Path(__file__).resolve().parents[3]
    runtime_roots: list[Path] = list(_shared_paddleocr_runtime_roots())
    marker = runtime_roots[0].parent / "env.json"
    if marker.is_file():
        try:
            payload = json.loads(marker.read_text(encoding="utf-8"))
            marked = Path(str(payload.get("python") or ""))
            if marked.is_file():
                candidates.append(marked)
        except (OSError, json.JSONDecodeError):
            pass
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        if hasattr(sys, "_MEIPASS"):
            runtime_roots.append(
                Path(str(getattr(sys, "_MEIPASS"))) / "runtime" / "paddleocr-py312"
            )
        runtime_roots.extend(
            (
                exe_dir / "runtime" / "paddleocr-py312",
                exe_dir / "_internal" / "runtime" / "paddleocr-py312",
            )
        )
    else:
        runtime_roots.extend(
            (
                Path.cwd() / ".runtime" / "paddleocr-py312",
                repo_root / ".runtime" / "paddleocr-py312",
                (
                    default_doc_orientation_model_dir().parents[4]
                    / ".runtime"
                    / "paddleocr-py312"
                    if len(default_doc_orientation_model_dir().parents) > 4
                    else repo_root / ".runtime" / "paddleocr-py312"
                ),
            )
        )
    for runtime_root in runtime_roots:
        # The packaged runtime is a relocatable base interpreter at the root.
        # Keep the Scripts candidate only for the developer venv.
        candidates.extend(
            (
                runtime_root / "python.exe",
                runtime_root / "Scripts" / "python.exe",
            )
        )
    seen: set[Path] = set()
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            resolved = candidate
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.exists() and resolved.is_file():
            return resolved
    return None


def check_image_orientation_runtime(model_dir: str | Path | None = None) -> ImageOrientationRuntimeStatus:
    target_dir = Path(model_dir).expanduser().resolve() if model_dir else default_doc_orientation_model_dir()
    cache_key = str(target_dir)
    status = _check_image_orientation_runtime_cached(cache_key)
    # A missing sidecar can be transient during startup or immediately after an
    # installation/repair.  Do not let that negative result live forever in the
    # process-wide cache once the bundled interpreter is visible.
    if status.status == "missing_runtime" and find_bundled_paddleocr_python() is not None:
        _check_image_orientation_runtime_cached.cache_clear()
        status = _check_image_orientation_runtime_cached(cache_key)
    return status


def clear_image_orientation_runtime_cache() -> None:
    _check_image_orientation_runtime_cached.cache_clear()


@lru_cache(maxsize=16)
def _check_image_orientation_runtime_cached(model_dir: str) -> ImageOrientationRuntimeStatus:
    model_path = Path(model_dir)
    details = {
        "python": ".".join(str(part) for part in sys.version_info[:3]),
        "model": IMAGE_ORIENTATION_MODEL_NAME,
        "model_dir": str(model_path),
    }
    if not model_path.exists():
        return ImageOrientationRuntimeStatus(
            available=False,
            status="missing_model_dir",
            title="PP-LCNet 模型未内置",
            message=f"缺少内置模型目录：{model_path}",
            action_hint="请重新打包或检查 assets/models/PP-LCNet_x1_0_doc_ori 是否随程序发布。",
            model_dir=str(model_path),
            details=details,
        )
    if not (model_path / "inference.pdiparams").exists():
        return ImageOrientationRuntimeStatus(
            available=False,
            status="missing_model_file",
            title="PP-LCNet 模型不完整",
            message=f"模型目录存在，但缺少 inference.pdiparams：{model_path}",
            action_hint="请重新下载或重新打包官方 PP-LCNet_x1_0_doc_ori 模型文件。",
            model_dir=str(model_path),
            details=details,
        )

    missing: list[str] = []
    if not _module_can_be_imported("paddle"):
        missing.append("paddlepaddle(paddle)")
    if not _module_can_be_imported("paddleocr"):
        missing.append("paddleocr")
    if missing:
        sidecar_status = _check_bundled_paddleocr_runtime(model_path, details)
        if sidecar_status is not None:
            return sidecar_status
        python_text = details["python"]
        action_hint = "请先运行「批量归正环境配置」并选择一键配置，把 PaddleOCR 运行时安装到短路径后再打开本程序。"
        if sys.version_info >= (3, 14):
            action_hint = (
                "当前主程序是 Python 3.14，模型由内置 Python 3.12 运行时加载。"
                "请先运行「批量归正环境配置」完成一键配置，不要在本机临时 pip 安装。"
            )
        return ImageOrientationRuntimeStatus(
            available=False,
            status="missing_runtime",
            title="PaddleOCR 运行时未就绪",
            message=f"当前 Python {python_text} 环境未检测到：{', '.join(missing)}。",
            action_hint=action_hint,
            model_dir=str(model_path),
            details={**details, "missing": ", ".join(missing)},
        )

    try:
        paddle = importlib.import_module("paddle")
        paddleocr = importlib.import_module("paddleocr")
    except Exception as exc:  # noqa: BLE001 - 原生库加载失败通常不是 ImportError。
        return ImageOrientationRuntimeStatus(
            available=False,
            status="runtime_import_failed",
            title="PaddleOCR 运行时加载失败",
            message=f"PaddleOCR 或 PaddlePaddle 已安装但加载失败：{exc}",
            action_hint="请检查 PaddlePaddle CPU 版、VC++ 运行库和 Python 版本是否匹配。",
            model_dir=str(model_path),
            details={**details, "error": f"{exc.__class__.__name__}: {exc}"},
        )

    try:
        getattr(paddleocr, "DocImgOrientationClassification")
    except AttributeError:
        return ImageOrientationRuntimeStatus(
            available=False,
            status="incompatible_paddleocr",
            title="PaddleOCR 版本不兼容",
            message="已安装 PaddleOCR，但未找到 DocImgOrientationClassification。",
            action_hint="请使用 PaddleOCR 3.x 版本，或重新安装包含 PP-LCNet 文档方向分类模块的运行时。",
            model_dir=str(model_path),
            details={
                **details,
                "paddle": str(getattr(paddle, "__version__", "")),
                "paddleocr": str(getattr(paddleocr, "__version__", "")),
            },
        )

    return ImageOrientationRuntimeStatus(
        available=True,
        status="available",
        title="PaddleOCR 运行时已就绪",
        message=f"已检测到 PaddleOCR 运行时和内置 {IMAGE_ORIENTATION_MODEL_NAME} 模型。",
        action_hint="可以开始批量归正。",
        model_dir=str(model_path),
        details={
            **details,
            "paddle": str(getattr(paddle, "__version__", "")),
            "paddleocr": str(getattr(paddleocr, "__version__", "")),
        },
    )


def _check_bundled_paddleocr_runtime(
    model_path: Path,
    details: Mapping[str, str],
) -> ImageOrientationRuntimeStatus | None:
    runtime_python = find_bundled_paddleocr_python()
    if runtime_python is None:
        return None
    probe = _probe_paddleocr_runtime_python(runtime_python)
    probe_details = {
        **details,
        "runtime_python": str(runtime_python),
        "runtime_python_version": probe.get("python", ""),
        "paddle": probe.get("paddle", ""),
        "paddleocr": probe.get("paddleocr", ""),
        "error": probe.get("error", ""),
    }
    if probe.get("ok") == "true":
        return ImageOrientationRuntimeStatus(
            available=True,
            status="sidecar_available",
            title="PaddleOCR 运行时已就绪",
            message=f"已检测到内置 Python 3.12 PaddleOCR 运行时和官方 {IMAGE_ORIENTATION_MODEL_NAME} 模型。",
            action_hint="可以开始批量归正。",
            model_dir=str(model_path),
            details=probe_details,
        )
    return ImageOrientationRuntimeStatus(
        available=False,
        status="sidecar_runtime_failed",
        title="内置 PaddleOCR 运行时加载失败",
        message=f"已找到内置 PaddleOCR Python，但运行时自检失败：{probe.get('error') or '未知错误'}",
        action_hint="请先以管理员运行「批量归正环境配置」，把内置 PaddleOCR 运行时复制到短路径后再试。",
        model_dir=str(model_path),
        details=probe_details,
    )


def _probe_paddleocr_runtime_python(runtime_python: Path) -> dict[str, str]:
    worker = image_orientation_worker_path()
    if not worker.is_file():
        return {"ok": "false", "error": f"方向识别 worker 不存在：{worker}"}
    try:
        completed = subprocess.run(
            [str(_sidecar_python_executable(runtime_python)), "-u", str(worker), "--probe"],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            cwd=str(runtime_python.parent),
            env=_sidecar_environment(runtime_python),
            **_hidden_subprocess_kwargs(),
        )
    except Exception as exc:  # noqa: BLE001
        return {"ok": "false", "error": f"{exc.__class__.__name__}: {exc}"}
    output = (completed.stdout or "").strip().splitlines()
    if not output:
        return {
            "ok": "false",
            "error": (completed.stderr or f"进程退出码 {completed.returncode}").strip(),
        }
    try:
        payload = json.loads(output[-1])
    except json.JSONDecodeError:
        return {"ok": "false", "error": output[-1][:300]}
    return {str(key): str(value) for key, value in payload.items()}


def _module_can_be_imported(name: str) -> bool:
    if name in sys.modules:
        return True
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def collect_image_inputs(
    input_paths: Iterable[str | Path],
    *,
    recursive: bool = False,
    scan_folders: bool = True,
    extensions: tuple[str, ...] = SUPPORTED_ORIENTATION_EXTENSIONS,
) -> tuple[Path, ...]:
    normalized_extensions = {extension.lower() for extension in extensions}
    files: list[Path] = []
    seen: set[Path] = set()
    for raw_path in input_paths:
        path = Path(raw_path).expanduser()
        if path.is_file() and path.suffix.lower() in normalized_extensions:
            _append_unique_path(files, seen, path)
            continue
        if scan_folders and path.is_dir():
            iterator = path.rglob("*") if recursive else path.iterdir()
            for child in iterator:
                if child.is_file() and child.suffix.lower() in normalized_extensions:
                    _append_unique_path(files, seen, child)
    return tuple(files)


def correct_image_orientation_batch(
    input_paths: Iterable[str | Path],
    *,
    output_dir: str | Path | None = None,
    recursive: bool = False,
    scan_folders: bool = True,
    replace_original: bool = True,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    max_workers: int | str = "auto",
    classifier: ImageOrientationClassifier | None = None,
    progress_callback: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
    pause_event: threading.Event | None = None,
) -> ImageOrientationBatchResult:
    inputs = collect_image_inputs(input_paths, recursive=recursive, scan_folders=scan_folders)
    if not inputs:
        raise ImageOrientationError("批量归正未发现支持的图片或 PDF 文件。")
    resolved_output_dir = Path(output_dir).expanduser().resolve() if output_dir is not None else None
    if not replace_original:
        if resolved_output_dir is None:
            raise ImageOrientationError("非原地归正必须提供输出目录。")
        resolved_output_dir.mkdir(parents=True, exist_ok=True)
    worker_count = resolve_max_workers(max_workers, len(inputs))
    classifier = classifier or PaddleOCRDocOrientationClassifier()
    progress_callback = progress_callback or (lambda _percent, _message: None)
    items: list[ImageOrientationItemResult] = []
    progress_callback(10, f"发现 {len(inputs)} 个文件，准备归正")

    def is_cancelled() -> bool:
        return cancel_event is not None and cancel_event.is_set()

    pause_notice_sent = False

    def wait_if_paused() -> None:
        nonlocal pause_notice_sent
        while pause_event is not None and pause_event.is_set() and not is_cancelled():
            if not pause_notice_sent:
                progress_callback(10 + int(completed / max(1, len(inputs)) * 75), "图片归正已暂停，等待继续")
                pause_notice_sent = True
            time.sleep(0.1)
        if pause_notice_sent and not is_cancelled():
            progress_callback(10 + int(completed / max(1, len(inputs)) * 75), "继续图片归正")
        pause_notice_sent = False

    def cancelled_item(path: Path) -> ImageOrientationItemResult:
        return ImageOrientationItemResult(
            input_path=path,
            status="cancelled",
            message="用户已取消，本文件未执行归正。",
            error_code="cancelled",
            route="PP-LCNet 文档方向归正",
        )

    submitted_index = 0
    completed = 0
    with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="zt-image-orientation") as executor:
        futures: dict[object, Path] = {}

        def submit_until_full() -> None:
            nonlocal submitted_index
            wait_if_paused()
            while len(futures) < worker_count and submitted_index < len(inputs) and not is_cancelled():
                input_path = inputs[submitted_index]
                submitted_index += 1
                future = executor.submit(
                    correct_single_image_orientation,
                    input_path,
                    output_dir=resolved_output_dir,
                    replace_original=replace_original,
                    confidence_threshold=confidence_threshold,
                    classifier=classifier,
                )
                futures[future] = input_path

        submit_until_full()
        while futures:
            if is_cancelled():
                for future in tuple(futures):
                    future.cancel()
            done, _pending = wait(futures, timeout=0.1, return_when=FIRST_COMPLETED)
            if not done:
                continue
            for future in done:
                source = futures.pop(future)
                completed += 1
                if future.cancelled():
                    item = cancelled_item(source)
                else:
                    try:
                        item = future.result()
                    except Exception as exc:  # noqa: BLE001 - 单项失败不能中断批量任务。
                        item = ImageOrientationItemResult(
                            input_path=source,
                            status="failed",
                            message=str(exc) or exc.__class__.__name__,
                            error_code="unknown_error",
                        )
                items.append(item)
                percent = 10 + int(completed / max(1, len(inputs)) * 75)
                progress_callback(percent, f"已归正 {completed} / {len(inputs)} 个文件")
            submit_until_full()
        if is_cancelled() and submitted_index < len(inputs):
            for input_path in inputs[submitted_index:]:
                items.append(cancelled_item(input_path))
            completed = len(inputs)
            progress_callback(85, f"已取消，跳过剩余 {len(inputs) - submitted_index} 个文件")
    items.sort(key=lambda item: str(item.input_path).casefold())
    success_count = sum(1 for item in items if item.status == "success")
    failure_count = len(items) - success_count
    progress_callback(90, f"方向归正完成：成功 {success_count} 个，失败 {failure_count} 个")
    return ImageOrientationBatchResult(
        items=tuple(items),
        input_count=len(inputs),
        success_count=success_count,
        failure_count=failure_count,
    )


def correct_single_image_orientation(
    input_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    replace_original: bool = True,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    classifier: ImageOrientationClassifier | None = None,
) -> ImageOrientationItemResult:
    source = Path(input_path).expanduser().resolve()
    if not source.exists():
        return _failed_item(source, "input_not_found", "图片或 PDF 文件不存在。")
    suffix = source.suffix.lower()
    if suffix == ".pdf":
        return correct_single_pdf_orientation(
            source,
            output_dir=output_dir,
            replace_original=replace_original,
            confidence_threshold=confidence_threshold,
            classifier=classifier,
        )
    if suffix not in SUPPORTED_IMAGE_EXTENSIONS:
        return _failed_item(source, "unsupported_format", f"不支持的图片或 PDF 格式：{source.suffix or '无扩展名'}")
    classifier = classifier or PaddleOCRDocOrientationClassifier()
    try:
        prediction = classifier.predict(source)
    except Exception as exc:  # noqa: BLE001
        return _failed_item(source, "backend_unavailable", str(exc) or exc.__class__.__name__)
    metadata = {
        "orientation_angle": prediction.angle,
        "orientation_confidence": round(float(prediction.confidence), 6),
        "orientation_model": prediction.model_name,
        "orientation_backend": prediction.backend,
        "orientation_elapsed_ms": prediction.elapsed_ms,
        "replaced_original": bool(replace_original),
        "preview_before": str(source),
        "preview_after": str(source if replace_original else _output_path_for(source, Path(output_dir or source.parent))),
    }
    if prediction.confidence < confidence_threshold:
        return ImageOrientationItemResult(
            input_path=source,
            status="failed",
            message=(
                f"方向识别置信度 {prediction.confidence:.2%} 低于阈值 {confidence_threshold:.0%}，已跳过。"
                "如确认模型角度正确，可调低置信度阈值后重试。"
            ),
            error_code="low_confidence",
            metadata=metadata,
        )
    try:
        target = source if replace_original else _output_path_for(source, Path(output_dir or source.parent))
        changed = _write_corrected_image(
            source,
            target,
            angle=prediction.angle,
            replace_original=replace_original,
        )
    except Exception as exc:  # noqa: BLE001
        return _failed_item(
            source,
            "output_write_failed",
            str(exc) or exc.__class__.__name__,
            metadata=metadata,
        )
    action = "已原地替换" if changed and replace_original else ("已输出新图片" if changed else "方向已正确")
    return ImageOrientationItemResult(
        input_path=source,
        status="success",
        output_path=target,
        message=f"{action}，角度 {prediction.angle}°，置信度 {prediction.confidence:.2%}。",
        metadata={**metadata, "changed": changed},
    )


def correct_single_pdf_orientation(
    input_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    replace_original: bool = True,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    classifier: ImageOrientationClassifier | None = None,
) -> ImageOrientationItemResult:
    source = Path(input_path).expanduser().resolve()
    if not source.exists():
        return _failed_item(source, "input_not_found", "PDF 文件不存在。")
    if source.suffix.lower() != ".pdf":
        return _failed_item(source, "unsupported_format", f"PDF 归正只支持 .pdf 文件：{source.suffix or '无扩展名'}")
    try:
        import fitz  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001
        return _failed_item(source, "backend_unavailable", "当前环境缺少 PyMuPDF，无法归正 PDF。", metadata={"exception": str(exc)})

    classifier = classifier or PaddleOCRDocOrientationClassifier()
    metadata: dict[str, Any] = {
        "orientation_model": IMAGE_ORIENTATION_MODEL_NAME,
        "orientation_backend": "paddleocr",
        "replaced_original": bool(replace_original),
        "preview_before": str(source),
        "preview_after": str(source if replace_original else _output_path_for(source, Path(output_dir or source.parent))),
        "pdf_page_count": 0,
        "pdf_changed_pages": [],
        "pdf_skipped_pages": [],
        "pdf_page_predictions": [],
    }
    document: Any | None = None
    temp_output: Path | None = None
    original_stat = None
    changed_pages: list[int] = []
    skipped_pages: list[int] = []
    confident_pages = 0
    page_predictions: list[dict[str, Any]] = []
    try:
        try:
            document = fitz.open(source)
        except Exception as exc:  # noqa: BLE001
            return _failed_item(source, "file_corrupted", f"无法打开 PDF：{exc}", metadata=metadata)
        if bool(getattr(document, "is_encrypted", False) or getattr(document, "needs_pass", False)):
            return _failed_item(source, "password_required", "PDF 已加密，无法归正页面方向。", metadata=metadata)
        page_count = int(document.page_count)
        metadata["pdf_page_count"] = page_count
        if page_count <= 0:
            return _failed_item(source, "file_corrupted", "PDF 没有可归正页面。", metadata=metadata)

        with tempfile.TemporaryDirectory(prefix="zt-pdf-orientation-") as render_dir_name:
            render_dir = Path(render_dir_name)
            for index in range(page_count):
                page_number = index + 1
                page = document.load_page(index)
                current_rotation = int(getattr(page, "rotation", 0) or 0) % 360
                render_path = render_dir / f"page-{page_number:04d}.png"
                try:
                    _render_pdf_page_for_orientation(page, render_path, fitz_module=fitz)
                    prediction = classifier.predict(render_path)
                except Exception as exc:  # noqa: BLE001
                    return _failed_item(
                        source,
                        "backend_unavailable",
                        f"PDF 第 {page_number} 页方向识别失败：{exc}",
                        metadata={**metadata, "pdf_page_predictions": tuple(page_predictions)},
                    )
                target_rotation = _compose_pdf_rotation(current_rotation, prediction.angle)
                page_record = {
                    "page_number": page_number,
                    "orientation_angle": prediction.angle,
                    "orientation_confidence": round(float(prediction.confidence), 6),
                    "orientation_model": prediction.model_name,
                    "orientation_backend": prediction.backend,
                    "orientation_elapsed_ms": prediction.elapsed_ms,
                    "current_rotation": current_rotation,
                    "target_rotation": target_rotation,
                }
                if prediction.confidence < confidence_threshold:
                    skipped_pages.append(page_number)
                    page_predictions.append({**page_record, "status": "skipped_low_confidence"})
                    continue
                confident_pages += 1
                if target_rotation != current_rotation:
                    page.set_rotation(target_rotation)
                    changed_pages.append(page_number)
                    page_predictions.append({**page_record, "status": "changed"})
                else:
                    page_predictions.append({**page_record, "status": "unchanged"})

        if page_predictions:
            best_prediction = max(page_predictions, key=lambda item: float(item.get("orientation_confidence") or 0.0))
            metadata["orientation_angle"] = best_prediction.get("orientation_angle")
            metadata["orientation_confidence"] = best_prediction.get("orientation_confidence")
            metadata["orientation_backend"] = best_prediction.get("orientation_backend")
        metadata["pdf_changed_pages"] = tuple(changed_pages)
        metadata["pdf_skipped_pages"] = tuple(skipped_pages)
        metadata["pdf_page_predictions"] = tuple(page_predictions)
        if confident_pages <= 0:
            return ImageOrientationItemResult(
                input_path=source,
                status="failed",
                message=f"PDF 全部 {page_count} 页方向识别置信度均低于阈值 {confidence_threshold:.0%}，未替换原文件。",
                error_code="low_confidence",
                route="PP-LCNet PDF 文档方向归正",
                metadata=metadata,
            )
        target = source if replace_original else _output_path_for(source, Path(output_dir or source.parent))
        should_write = bool(changed_pages) or not replace_original
        if not should_write:
            return ImageOrientationItemResult(
                input_path=source,
                status="success",
                output_path=source,
                message=_pdf_orientation_message(changed_pages, skipped_pages, page_count, replaced=False),
                route="PP-LCNet PDF 文档方向归正",
                metadata={**metadata, "changed": False},
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        if replace_original:
            original_stat = source.stat()
            # 临时文件放同目录，便于原子替换；名称避免以点开头（部分安全软件/同步盘会锁隐藏临时文件）。
            fd, temp_name = tempfile.mkstemp(
                prefix=f"{source.stem}.orientation-",
                suffix=".pdf",
                dir=str(source.parent),
            )
            os.close(fd)
            temp_output = Path(temp_name)
            save_target = temp_output
        else:
            save_target = target
        document.save(str(save_target), garbage=4, deflate=True)
        document.close()
        document = None
        # Windows 上 fitz 关闭句柄后偶发短暂占用，稍等再替换/校验。
        time.sleep(0.05)
        _verify_pdf(save_target)
        replaced_original = bool(replace_original)
        output_path = target
        access_fallback = False
        if replace_original:
            if original_stat is not None:
                try:
                    os.chmod(save_target, original_stat.st_mode)
                except OSError:
                    pass
            try:
                _atomic_replace_with_retry(save_target, source)
                temp_output = None
                if original_stat is not None:
                    try:
                        os.utime(source, (original_stat.st_atime, original_stat.st_mtime))
                    except OSError:
                        pass
            except OSError as replace_exc:
                # 原文件被预览/占用时不能原地替换：保留归正结果到旁路文件，避免用户白跑。
                if not _is_access_denied(replace_exc):
                    raise
                fallback = _output_path_for(source, source.parent)
                try:
                    os.replace(save_target, fallback)
                except OSError:
                    shutil.copy2(save_target, fallback)
                    try:
                        save_target.unlink()
                    except OSError:
                        pass
                temp_output = None
                replaced_original = False
                access_fallback = True
                output_path = fallback
                metadata["replace_fallback"] = str(fallback)
                metadata["replace_error"] = str(replace_exc)
        return ImageOrientationItemResult(
            input_path=source,
            status="success",
            output_path=output_path,
            message=(
                _pdf_orientation_message(changed_pages, skipped_pages, page_count, replaced=replaced_original)
                + (
                    f" 原文件被占用无法覆盖，结果已保存为：{output_path.name}。"
                    if access_fallback
                    else ""
                )
            ),
            route="PP-LCNet PDF 文档方向归正",
            metadata={**metadata, "changed": bool(changed_pages), "replaced_original": replaced_original},
        )
    except Exception as exc:  # noqa: BLE001
        return _failed_item(source, "output_write_failed", str(exc) or exc.__class__.__name__, metadata=metadata)
    finally:
        if document is not None:
            try:
                document.close()
            except Exception:
                pass
        if temp_output is not None:
            try:
                temp_output.unlink()
            except FileNotFoundError:
                pass


def resolve_max_workers(value: int | str, item_count: int) -> int:
    if isinstance(value, str):
        text = value.strip().lower()
        if not text or text == "auto":
            return max(1, min(4, item_count, os.cpu_count() or 1))
        try:
            parsed = int(text)
        except ValueError:
            return max(1, min(4, item_count, os.cpu_count() or 1))
    else:
        parsed = int(value)
    return max(1, min(8, item_count, parsed))


def _write_corrected_image(source: Path, target: Path, *, angle: int, replace_original: bool) -> bool:
    angle = _normalize_angle(angle)
    original_stat = source.stat()
    image, original_orientation, source_info, source_exif = _open_exif_normalized_image(source)
    should_write = angle != 0 or original_orientation not in (None, 0, 1) or not replace_original or source != target
    if not should_write:
        image.close()
        return False
    corrected = _rotate_image(image, angle)
    target.parent.mkdir(parents=True, exist_ok=True)
    if replace_original:
        fd, temp_name = tempfile.mkstemp(prefix=f".{source.name}.orientation-", suffix=source.suffix, dir=source.parent)
        os.close(fd)
        temp_path = Path(temp_name)
    else:
        temp_path = target
    try:
        _save_image(corrected, source, temp_path, source_info=source_info, source_exif=source_exif)
        _verify_image(temp_path)
        if replace_original:
            try:
                os.chmod(temp_path, original_stat.st_mode)
            except OSError:
                pass
            os.replace(temp_path, source)
            try:
                os.utime(source, (original_stat.st_atime, original_stat.st_mtime))
            except OSError:
                pass
    finally:
        image.close()
        if corrected is not image:
            corrected.close()
        if replace_original:
            try:
                temp_path.unlink()
            except FileNotFoundError:
                pass
    return True


def _open_exif_normalized_image(path: Path):  # type: ignore[no-untyped-def]
    try:
        from PIL import Image, ImageOps
    except ImportError as exc:
        raise ImageOrientationError("Pillow 不可用，无法执行图片方向归正。") from exc
    image = Image.open(path)
    source_info = dict(image.info)
    source_exif = None
    original_orientation = None
    try:
        source_exif = image.getexif()
        original_orientation = source_exif.get(EXIF_ORIENTATION_TAG)
    except Exception:
        source_exif = None
        original_orientation = None
    normalized = ImageOps.exif_transpose(image)
    normalized.load()
    image.close()
    return normalized, original_orientation, source_info, source_exif


def _load_classifier_image(path: Path):  # type: ignore[no-untyped-def]
    try:
        import numpy as np
    except ImportError as exc:
        raise ImageOrientationError("NumPy 不可用，无法准备 PP-LCNet 输入。") from exc
    image, _orientation, _source_info, _source_exif = _open_exif_normalized_image(path)
    try:
        if image.mode not in {"RGB", "L"}:
            image = image.convert("RGB")
        return np.asarray(image)
    finally:
        image.close()


def _rotate_image(image, angle: int):  # type: ignore[no-untyped-def]
    from PIL import Image

    if angle == 0:
        return image.copy()
    transpose = Image.Transpose
    if angle == 90:
        return image.transpose(transpose.ROTATE_90)
    if angle == 180:
        return image.transpose(transpose.ROTATE_180)
    if angle == 270:
        return image.transpose(transpose.ROTATE_270)
    raise ImageOrientationError(f"不支持的方向角度：{angle}")


def _save_image(
    image,
    source: Path,
    target: Path,
    *,
    source_info: Mapping[str, Any] | None = None,
    source_exif: Any | None = None,
) -> None:  # type: ignore[no-untyped-def]
    suffix = target.suffix.lower()
    save_kwargs: dict[str, Any] = {}
    image_info = source_info or image.info
    if "icc_profile" in image_info:
        save_kwargs["icc_profile"] = image_info["icc_profile"]
    if "dpi" in image_info:
        save_kwargs["dpi"] = image_info["dpi"]
    exif = source_exif if source_exif is not None else image.getexif()
    if exif:
        try:
            if EXIF_ORIENTATION_TAG in exif:
                del exif[EXIF_ORIENTATION_TAG]
            save_kwargs["exif"] = exif.tobytes()
        except Exception:
            save_kwargs.pop("exif", None)
    if suffix in {".jpg", ".jpeg"}:
        if image.mode not in {"RGB", "L", "CMYK"}:
            image = image.convert("RGB")
        if source.suffix.lower() in {".jpg", ".jpeg"}:
            save_kwargs["quality"] = "keep"
        else:
            save_kwargs["quality"] = 95
        save_kwargs["optimize"] = True
    try:
        image.save(target, **save_kwargs)
    except ValueError:
        if save_kwargs.get("quality") != "keep":
            raise
        save_kwargs["quality"] = 95
        image.save(target, **save_kwargs)


def _verify_image(path: Path) -> None:
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImageOrientationError("Pillow 不可用，无法校验归正结果。") from exc
    with Image.open(path) as image:
        image.verify()
    if path.stat().st_size <= 0:
        raise ImageOrientationError("归正结果为空文件。")


def _render_pdf_page_for_orientation(page: Any, target: Path, *, fitz_module: Any) -> None:
    scale = max(0.2, float(PDF_ORIENTATION_RENDER_DPI) / 72.0)
    rect = page.rect
    longest_side = max(float(rect.width), float(rect.height), 1.0)
    scale = min(scale, 1800.0 / longest_side)
    matrix = fitz_module.Matrix(scale, scale)
    pixmap = page.get_pixmap(matrix=matrix, alpha=False)
    if int(pixmap.width) <= 0 or int(pixmap.height) <= 0:
        raise ImageOrientationError("PDF 页面渲染为空图。")
    pixmap.save(str(target))
    if not target.exists() or target.stat().st_size <= 0:
        raise ImageOrientationError("PDF 页面渲染结果为空文件。")


def _compose_pdf_rotation(current_rotation: int, image_correction_angle: int) -> int:
    """Map the image correction angle to PDF /Rotate semantics.

    The image path applies positive angles counter-clockwise via Pillow
    transpose operations. PDF /Rotate is clockwise and absolute, so the
    correction must be sign-flipped and composed with the existing page
    rotation instead of replacing it.
    """

    current = current_rotation % 360
    if current not in {0, 90, 180, 270}:
        current = round(current / 90) * 90 % 360
    delta = (-_normalize_angle(image_correction_angle)) % 360
    return (current + delta) % 360


def _pdf_orientation_message(changed_pages: list[int], skipped_pages: list[int], page_count: int, *, replaced: bool) -> str:
    skipped_text = f"，跳过低置信度 {len(skipped_pages)} 页" if skipped_pages else ""
    if changed_pages:
        action = "已原地替换" if replaced else "已输出新 PDF"
        return f"{action}，归正 {len(changed_pages)} / {page_count} 页{skipped_text}。"
    return f"可识别页面方向已正确，未改动 PDF{skipped_text}。"


def _verify_pdf(path: Path) -> None:
    try:
        import fitz  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001
        raise ImageOrientationError("PyMuPDF 不可用，无法校验 PDF 归正结果。") from exc
    if path.stat().st_size <= 0:
        raise ImageOrientationError("PDF 归正结果为空文件。")
    try:
        with fitz.open(path) as document:
            if bool(getattr(document, "is_encrypted", False) or getattr(document, "needs_pass", False)):
                raise ImageOrientationError("PDF 归正结果需要密码，无法校验。")
            if int(document.page_count) <= 0:
                raise ImageOrientationError("PDF 归正结果没有页面。")
    except ImageOrientationError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ImageOrientationError(f"PDF 归正结果无法打开：{exc}") from exc


def _is_access_denied(exc: BaseException) -> bool:
    if isinstance(exc, PermissionError):
        return True
    winerror = getattr(exc, "winerror", None)
    if winerror == 5:
        return True
    text = str(exc)
    return "拒绝访问" in text or "Access is denied" in text or "WinError 5" in text


def _atomic_replace_with_retry(temp_path: Path, target: Path, *, attempts: int = 8, delay_seconds: float = 0.15) -> None:
    """Windows 上原 PDF 常被预览/同步盘短暂占用，替换需重试。"""
    last_error: OSError | None = None
    for attempt in range(1, max(1, attempts) + 1):
        try:
            os.replace(temp_path, target)
            return
        except OSError as exc:
            last_error = exc
            if not _is_access_denied(exc) or attempt >= attempts:
                raise
            time.sleep(delay_seconds * attempt)
    if last_error is not None:
        raise last_error


def _parse_paddleocr_orientation_result(result: object) -> tuple[int, float]:
    payload = _result_payload(result)
    label_names = payload.get("label_names")
    scores = payload.get("scores")
    if not label_names or not scores:
        raise ImageOrientationError("PP-LCNet 返回结果缺少 label_names 或 scores。")
    label = _first_value(label_names)
    score = _first_value(scores)
    try:
        angle = _normalize_angle(int(str(label).replace("°", "").strip()))
        confidence = float(score)
    except (TypeError, ValueError) as exc:
        raise ImageOrientationError("PP-LCNet 返回的方向或置信度无法解析。") from exc
    return angle, confidence


def _result_payload(result: object) -> Mapping[str, Any]:
    if isinstance(result, Mapping):
        value = result.get("res", result)
        if isinstance(value, Mapping):
            return value
    for attr in ("res", "json", "data"):
        value = getattr(result, attr, None)
        if isinstance(value, Mapping):
            return value.get("res", value) if isinstance(value.get("res", value), Mapping) else value
    try:
        value = result["res"]  # type: ignore[index]
        if isinstance(value, Mapping):
            return value
    except Exception:
        pass
    raise ImageOrientationError("PP-LCNet 返回结果格式无法识别。")


def _first_value(value: object) -> object:
    if isinstance(value, (str, bytes)):
        return value
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        if not value:
            raise ImageOrientationError("PP-LCNet 返回空结果。")
        return value[0]
    try:
        iterator = iter(value)  # type: ignore[arg-type]
    except TypeError:
        return value
    try:
        return next(iterator)
    except StopIteration as exc:
        raise ImageOrientationError("PP-LCNet 返回空结果。") from exc


def _normalize_angle(angle: int) -> int:
    normalized = angle % 360
    if normalized not in {0, 90, 180, 270}:
        raise ImageOrientationError(f"PP-LCNet 返回了不支持的方向角度：{angle}")
    return normalized


def _output_path_for(source: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    candidate = output_dir / f"{source.stem}_归正{_normalized_output_suffix(source)}"
    if not candidate.exists():
        return candidate
    for index in range(2, 1000):
        candidate = output_dir / f"{source.stem}_归正_{index}{_normalized_output_suffix(source)}"
        if not candidate.exists():
            return candidate
    raise ImageOrientationError(f"无法为 {source.name} 分配输出文件名。")


def _normalized_output_suffix(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return ".pdf"
    if suffix in {".jpg", ".jpeg"}:
        return ".jpg"
    if suffix in SUPPORTED_IMAGE_EXTENSIONS:
        return suffix
    return ".jpg"


def _append_unique_path(files: list[Path], seen: set[Path], path: Path) -> None:
    resolved = path.expanduser().resolve()
    if resolved in seen:
        return
    seen.add(resolved)
    files.append(resolved)


def _failed_item(
    path: Path,
    error_code: str,
    message: str,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> ImageOrientationItemResult:
    return ImageOrientationItemResult(
        input_path=path,
        status="failed",
        message=message,
        error_code=error_code,
        metadata=metadata or {},
    )


__all__ = [
    "DEFAULT_CONFIDENCE_THRESHOLD",
    "IMAGE_ORIENTATION_MODEL_NAME",
    "SUPPORTED_IMAGE_EXTENSIONS",
    "SUPPORTED_ORIENTATION_EXTENSIONS",
    "ImageOrientationBatchResult",
    "ImageOrientationClassifier",
    "ImageOrientationError",
    "ImageOrientationItemResult",
    "ImageOrientationPrediction",
    "PaddleOCRDocOrientationClassifier",
    "collect_image_inputs",
    "correct_image_orientation_batch",
    "correct_single_image_orientation",
    "correct_single_pdf_orientation",
    "default_doc_orientation_model_dir",
    "resolve_max_workers",
]
