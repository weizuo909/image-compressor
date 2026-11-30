from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

TASK_STATUS_SUCCESS = "success"
TASK_STATUS_PARTIAL = "partial"
TASK_STATUS_FAILED = "failed"
TASK_STATUS_CANCELLED = "cancelled"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
DEFAULT_CONFIDENCE_THRESHOLD = 0.80


@dataclass(frozen=True)
class ToolboxOperationRequest:
    operation_id: str
    input_paths: tuple[Path, ...]
    output_root: Path
    recursive: bool = False
    overwrite: bool = False
    parameters: Mapping[str, Any] = field(default_factory=dict)
    request_id: str = ""
    timeout_seconds: int = 900

    def __post_init__(self) -> None:
        object.__setattr__(self, "input_paths", tuple(Path(path) for path in self.input_paths))
        object.__setattr__(self, "output_root", Path(self.output_root))

    @property
    def output_dir(self) -> Path:
        subdirs = {
            "images_to_pdf": ("图片处理", "图片批量转PDF"),
            "image_deskew": ("模型工具", "批量归正"),
            "image_compress": ("图片处理", "压缩图片"),
        }
        return self.output_root.joinpath(*subdirs[self.operation_id])


@dataclass(frozen=True)
class ToolboxOperationItemResult:
    input_path: Path
    status: str
    output_path: Path | None = None
    message: str = ""
    error_code: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolboxOperationResult:
    request_id: str
    operation_id: str
    status: str
    output_dir: Path
    items: tuple[ToolboxOperationItemResult, ...]
    output_paths: tuple[Path, ...] = ()
    message: str = ""
    log_path: Path | None = None


ProgressCallback = Callable[[int, str], None]


def get_default_output_dir() -> Path:
    user_profile = Path(os.environ.get("USERPROFILE", Path.home()))
    return user_profile / "Documents" / "中翰天道执业工作台输出"


def run_toolbox_operation(
    request: ToolboxOperationRequest,
    progress_callback: ProgressCallback | None = None,
) -> ToolboxOperationResult:
    progress = progress_callback or (lambda _percent, _message: None)
    request.output_dir.mkdir(parents=True, exist_ok=True)
    progress(5, "准备处理")
    if request.operation_id == "images_to_pdf":
        result = _run_images_to_pdf(request, progress)
    elif request.operation_id == "image_compress":
        result = _run_image_compress(request, progress)
    elif request.operation_id == "image_deskew":
        result = _run_image_deskew(request, progress)
    else:
        raise ValueError(f"未知操作：{request.operation_id}")
    progress(95, "写入运行日志")
    log_path = _write_log(request, result)
    progress(100, "处理完成")
    return ToolboxOperationResult(
        request_id=result.request_id,
        operation_id=result.operation_id,
        status=result.status,
        output_dir=result.output_dir,
        items=result.items,
        output_paths=result.output_paths,
        message=result.message,
        log_path=log_path,
    )


def _run_images_to_pdf(request: ToolboxOperationRequest, progress: ProgressCallback) -> ToolboxOperationResult:
    inputs = _collect_inputs(request.input_paths, IMAGE_EXTENSIONS, recursive=request.recursive)
    if not inputs:
        raise ValueError("未发现支持的图片文件。")
    output_stem = _safe_stem(str(request.parameters.get("output_stem") or "图片批量转PDF"))
    output_path = _available_path(request.output_dir, output_stem, ".pdf", request.overwrite)
    progress(25, f"正在读取 {len(inputs)} 张图片")
    _images_to_pdf(inputs, output_path)
    progress(85, "PDF 已生成")
    items = tuple(
        ToolboxOperationItemResult(path, TASK_STATUS_SUCCESS, output_path=output_path)
        for path in inputs
    )
    return ToolboxOperationResult(
        request_id=request.request_id,
        operation_id=request.operation_id,
        status=TASK_STATUS_SUCCESS,
        output_dir=request.output_dir,
        items=items,
        output_paths=(output_path,),
        message=f"成功转换 {len(inputs)} 张图片。",
    )


def _images_to_pdf(inputs: list[Path], output_path: Path) -> None:
    from PIL import Image, ImageOps

    pages: list[Image.Image] = []
    try:
        for path in inputs:
            with Image.open(path) as raw:
                image = ImageOps.exif_transpose(raw)
                if image.mode != "RGB":
                    if "A" in image.getbands():
                        background = Image.new("RGB", image.size, "white")
                        background.paste(image, mask=image.getchannel("A"))
                        image = background
                    else:
                        image = image.convert("RGB")
                pages.append(image.copy())
        pages[0].save(output_path, format="PDF", save_all=True, append_images=pages[1:], resolution=150.0)
    finally:
        for page in pages:
            page.close()


def _run_image_compress(request: ToolboxOperationRequest, progress: ProgressCallback) -> ToolboxOperationResult:
    inputs = _collect_inputs(request.input_paths, IMAGE_EXTENSIONS, recursive=request.recursive)
    if not inputs:
        raise ValueError("未发现支持的图片文件。")
    target_bytes = _target_size_bytes(request.parameters)
    quality = max(5, min(95, int(request.parameters.get("quality", 85))))
    items: list[ToolboxOperationItemResult] = []
    outputs: list[Path] = []
    for index, input_path in enumerate(inputs, start=1):
        progress(15 + int(index / len(inputs) * 70), f"正在压缩 {input_path.name}")
        output_path = _available_path(request.output_dir, f"{input_path.stem}_压缩", ".jpg", request.overwrite)
        try:
            used_quality, scale, met = _compress_to_target(input_path, output_path, target_bytes, quality)
            outputs.append(output_path)
            status = TASK_STATUS_SUCCESS if met else TASK_STATUS_FAILED
            message = "" if met else f"未能压缩到目标体积，当前 {output_path.stat().st_size / 1024:.1f} KB。"
            items.append(
                ToolboxOperationItemResult(
                    input_path,
                    status,
                    output_path=output_path,
                    message=message,
                    error_code="" if met else "target_not_met",
                    metadata={"quality": used_quality, "scale_ratio": scale, "target_size_bytes": target_bytes},
                )
            )
        except Exception as exc:  # noqa: BLE001 - 单文件失败不终止整批
            items.append(ToolboxOperationItemResult(input_path, TASK_STATUS_FAILED, message=str(exc), error_code="compress_failed"))
    return _result_from_items(request, items, outputs, "图片压缩")


def _target_size_bytes(parameters: Mapping[str, Any]) -> int:
    value = max(1, int(parameters.get("target_size_value", 500)))
    unit = str(parameters.get("target_size_unit", "KB")).upper()
    return value * (1024 * 1024 if unit == "MB" else 1024)


def _compress_to_target(input_path: Path, output_path: Path, target: int, start_quality: int) -> tuple[int, float, bool]:
    from PIL import Image, ImageOps

    with Image.open(input_path) as raw:
        image = ImageOps.exif_transpose(raw)
        if image.mode not in {"RGB", "L"}:
            if "A" in image.getbands():
                background = Image.new("RGB", image.size, "white")
                background.paste(image, mask=image.getchannel("A"))
                image = background
            else:
                image = image.convert("RGB")
        if image.mode == "L":
            image = image.convert("RGB")
        original = image.copy()
    scale = 1.0
    best_quality = 5
    try:
        for _ in range(18):
            width = max(16, int(original.width * scale))
            height = max(16, int(original.height * scale))
            resized = original if scale >= 0.999 else original.resize((width, height), Image.Resampling.LANCZOS)
            low, high = 5, start_quality
            local_best = 5
            local_met = False
            while low <= high:
                current = (low + high) // 2
                _save_jpeg(resized, output_path, current)
                if output_path.stat().st_size <= target:
                    local_met = True
                    local_best = current
                    low = current + 1
                else:
                    high = current - 1
            _save_jpeg(resized, output_path, local_best)
            best_quality = local_best
            if output_path.stat().st_size <= target:
                return best_quality, scale, True
            scale *= 0.85
            if scale < 0.08:
                break
        tiny = original.copy()
        tiny.thumbnail((64, 64), Image.Resampling.LANCZOS)
        _save_jpeg(tiny, output_path, 5)
        scale = min(64 / max(original.width, 1), 64 / max(original.height, 1), 1.0)
        return 5, scale, output_path.stat().st_size <= target
    finally:
        original.close()


def _save_jpeg(image: Any, output_path: Path, quality: int) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, "JPEG", quality=quality, optimize=True, progressive=True)


def _run_image_deskew(request: ToolboxOperationRequest, progress: ProgressCallback) -> ToolboxOperationResult:
    from zt_practice_workbench.core.image_orientation import correct_image_orientation_batch

    threshold = float(request.parameters.get("confidence_threshold", DEFAULT_CONFIDENCE_THRESHOLD))
    replace_original = bool(request.parameters.get("replace_original", True))
    batch = correct_image_orientation_batch(
        request.input_paths,
        output_dir=request.output_dir,
        recursive=request.recursive,
        scan_folders=True,
        replace_original=replace_original,
        confidence_threshold=threshold,
        max_workers=request.parameters.get("max_workers", "auto"),
        progress_callback=progress,
    )
    items = [
        ToolboxOperationItemResult(
            item.input_path,
            TASK_STATUS_SUCCESS if item.status == "success" else TASK_STATUS_CANCELLED if item.status == "cancelled" else TASK_STATUS_FAILED,
            output_path=item.output_path,
            message=item.message,
            error_code=item.error_code,
            metadata=item.metadata,
        )
        for item in batch.items
    ]
    outputs = [item.output_path for item in batch.items if item.output_path is not None]
    return _result_from_items(request, items, outputs, "批量归正")


def _result_from_items(
    request: ToolboxOperationRequest,
    items: list[ToolboxOperationItemResult],
    outputs: list[Path],
    label: str,
) -> ToolboxOperationResult:
    success_count = sum(item.status == TASK_STATUS_SUCCESS for item in items)
    failed_count = sum(item.status == TASK_STATUS_FAILED for item in items)
    status = TASK_STATUS_SUCCESS if items and failed_count == 0 else TASK_STATUS_PARTIAL if success_count else TASK_STATUS_FAILED
    return ToolboxOperationResult(
        request_id=request.request_id,
        operation_id=request.operation_id,
        status=status,
        output_dir=request.output_dir,
        items=tuple(items),
        output_paths=tuple(outputs),
        message=f"{label}完成：成功 {success_count}，失败 {failed_count}。",
    )


def _collect_inputs(paths: Iterable[Path], extensions: tuple[str, ...], *, recursive: bool) -> list[Path]:
    supported = {suffix.casefold() for suffix in extensions}
    found: list[Path] = []
    seen: set[str] = set()
    for raw in paths:
        path = Path(raw).expanduser().resolve()
        candidates: Iterable[Path]
        if path.is_dir():
            candidates = path.rglob("*") if recursive else path.glob("*")
        else:
            candidates = (path,)
        for candidate in candidates:
            if not candidate.is_file() or candidate.suffix.casefold() not in supported:
                continue
            key = str(candidate).casefold()
            if key not in seen:
                seen.add(key)
                found.append(candidate)
    return found


def _available_path(directory: Path, stem: str, suffix: str, overwrite: bool) -> Path:
    candidate = directory / f"{stem}{suffix}"
    if overwrite or not candidate.exists():
        return candidate
    for index in range(2, 10_000):
        candidate = directory / f"{stem}_{index}{suffix}"
        if not candidate.exists():
            return candidate
    raise OSError("无法生成可用输出文件名。")


def _safe_stem(value: str) -> str:
    forbidden = '<>:"/\\|?*'
    text = "".join("_" if char in forbidden else char for char in value).strip(" .")
    return text or "输出文件"


def _write_log(request: ToolboxOperationRequest, result: ToolboxOperationResult) -> Path:
    log_path = request.output_dir / f"运行日志_{datetime.now():%Y%m%d_%H%M%S}.json"
    payload = {
        "request_id": request.request_id,
        "operation_id": request.operation_id,
        "status": result.status,
        "message": result.message,
        "output_paths": [str(path) for path in result.output_paths],
        "items": [
            {
                "input_path": str(item.input_path),
                "status": item.status,
                "output_path": str(item.output_path) if item.output_path else "",
                "message": item.message,
                "error_code": item.error_code,
                "metadata": dict(item.metadata),
            }
            for item in result.items
        ],
    }
    log_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return log_path


__all__ = [
    "TASK_STATUS_SUCCESS",
    "ToolboxOperationRequest",
    "ToolboxOperationResult",
    "get_default_output_dir",
    "run_toolbox_operation",
]
