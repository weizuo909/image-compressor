from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from tkinter import Listbox, StringVar, filedialog, messagebox
from typing import Any, Iterable

import customtkinter as ctk
from PIL import Image, ImageTk

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
except ImportError:  # pragma: no cover - 打包配置会携带 tkinterdnd2
    DND_FILES = "DND_Files"
    TkinterDnD = None  # type: ignore[assignment]

from zt_practice_workbench.mini_apps.toolbox_backend import (
    TASK_STATUS_SUCCESS,
    ToolboxOperationRequest,
    ToolboxOperationResult,
    get_default_output_dir,
    run_toolbox_operation,
)


@dataclass(frozen=True)
class ProgramSpec:
    operation_id: str
    title: str
    subtitle: str
    accent: str
    accent_hover: str
    icon_name: str
    extensions: tuple[str, ...]
    file_types: tuple[tuple[str, str], ...]


PROGRAM_SPECS: dict[str, ProgramSpec] = {
    "images_to_pdf": ProgramSpec(
        operation_id="images_to_pdf",
        title="图片批量转 PDF",
        subtitle="按列表顺序合并图片，一键输出 PDF",
        accent="#0f9f92",
        accent_hover="#0b7d74",
        icon_name="images_to_pdf.png",
        extensions=(".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"),
        file_types=(("图片文件", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp"), ("所有文件", "*.*")),
    ),
    "image_deskew": ProgramSpec(
        operation_id="image_deskew",
        title="批量归正",
        subtitle="使用 PP-LCNet 识别并归正图片、PDF 方向",
        accent="#07858b",
        accent_hover="#056b70",
        icon_name="model_deskew.png",
        extensions=(".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".pdf"),
        file_types=(("图片与 PDF", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.pdf"), ("所有文件", "*.*")),
    ),
    "image_compress": ProgramSpec(
        operation_id="image_compress",
        title="压缩图片",
        subtitle="批量压缩图片体积，保留清晰观感",
        accent="#ea580c",
        accent_hover="#c2410c",
        icon_name="image_compress.png",
        extensions=(".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"),
        file_types=(("图片文件", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp"), ("所有文件", "*.*")),
    ),
}

EXECUTABLE_NAME_TO_OPERATION = {
    "图片批量转 pdf": "images_to_pdf",
    "批量归正": "image_deskew",
    "压缩图片": "image_compress",
}

# 版权钢印会把真实程序改名为 *.zhcore.exe，并另建启动器/叠加进程。
_STAMP_NAME_SUFFIXES = (".zhcore", ".zhstamp_rt", ".zhstamp")


def operation_for_executable_name(name: str) -> str | None:
    """根据启动器/可执行文件名解析功能，兼容版权钢印后缀。"""
    stem = Path(name).stem.casefold()
    while True:
        stripped = False
        for suffix in _STAMP_NAME_SUFFIXES:
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                stripped = True
        if not stripped:
            break
    direct = EXECUTABLE_NAME_TO_OPERATION.get(stem)
    if direct:
        return direct
    for key, operation_id in EXECUTABLE_NAME_TO_OPERATION.items():
        if stem.startswith(key) or key in stem:
            return operation_id
    return None


def _product_json_candidates() -> list[Path]:
    candidates: list[Path] = []
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        meipass = Path(getattr(sys, "_MEIPASS", exe_dir))
        candidates.extend(
            [
                exe_dir / "product.json",
                exe_dir / "src" / "product.json",
                meipass / "product.json",
            ]
        )
    else:
        entry = Path(sys.argv[0]).resolve() if sys.argv else Path(__file__).resolve()
        here = Path(__file__).resolve()
        candidates.extend(
            [
                entry.parent / "product.json",
                entry.parent.parent / "product.json",
                here.parents[2] / "product.json",
            ]
        )
    # 去重并保持顺序
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in candidates:
        try:
            resolved = path.resolve()
        except OSError:
            resolved = path
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(path)
    return unique


def resolve_operation_id(explicit: str | None = None) -> str | None:
    """按显式参数、环境变量、可执行文件名、product.json 依次解析工具 ID。"""
    if explicit in PROGRAM_SPECS:
        return explicit
    for key in ("ZT_TOOLBOX_OPERATION", "ZHSTAMP_OPERATION_ID"):
        env_value = os.environ.get(key, "").strip()
        if env_value in PROGRAM_SPECS:
            return env_value
    # 版权钢印启动器写入的原名（进程实际为 *.zhcore.exe）
    stamp_name = os.environ.get("ZHSTAMP_ORIGINAL_NAME", "").strip()
    if stamp_name:
        operation_id = operation_for_executable_name(stamp_name)
        if operation_id:
            return operation_id
        operation_id = operation_for_executable_name(f"{stamp_name}.exe")
        if operation_id:
            return operation_id
    for candidate in (sys.executable, sys.argv[0] if sys.argv else ""):
        if not candidate:
            continue
        operation_id = operation_for_executable_name(Path(candidate).name)
        if operation_id:
            return operation_id
    for path in _product_json_candidates():
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeError):
            continue
        operation_id = str(data.get("operation_id", "")).strip()
        if operation_id in PROGRAM_SPECS:
            return operation_id
    return None


def configure_bundled_runtime() -> None:
    """使用当前小程序文件夹内自带的模型与运行时。"""
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    if getattr(sys, "frozen", False):
        root = Path(sys.executable).resolve().parent
    else:
        entrypoint = Path(sys.argv[0]).resolve()
        root = entrypoint.parent.parent if entrypoint.parent.name.casefold() == "src" else entrypoint.parent
    vendor = root / "src" / "vendor"
    runtime_python = vendor / "runtime" / "paddleocr-py312" / "python.exe"
    model_dir = vendor / "models" / "PP-LCNet_x1_0_doc_ori"
    if runtime_python.is_file():
        os.environ.setdefault("ZT_WORKBENCH_PADDLEOCR_PYTHON", str(runtime_python))
    if model_dir.is_dir():
        os.environ.setdefault("ZT_WORKBENCH_DOC_ORIENTATION_MODEL_DIR", str(model_dir))
        return
    os.environ.setdefault(
        "ZT_WORKBENCH_DOC_ORIENTATION_MODEL_DIR",
        str(root / "_internal" / "zt_practice_workbench" / "assets" / "models" / "PP-LCNet_x1_0_doc_ori"),
    )


class ToolboxMiniApp(ctk.CTk):
    def __init__(self, spec: ProgramSpec) -> None:
        super().__init__()
        self.spec = spec
        self.paths: list[Path] = []
        self.events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.worker: threading.Thread | None = None
        self.last_output_dir: Path | None = None
        self.output_root = StringVar(value=str(get_default_output_dir()))
        self.status_text = StringVar(value="请选择文件或文件夹")
        self._icon_image: ImageTk.PhotoImage | None = None

        self.title(spec.title)
        self.geometry("1040x720")
        self.minsize(860, 620)
        self.configure(fg_color=("#eef4f9", "#071727"))
        ctk.set_appearance_mode("system")
        ctk.set_default_color_theme("blue")
        self._set_window_icon()
        self._build_ui()
        self._install_drop_target()
        self.after(80, self._poll_events)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _asset_path(self, name: str) -> Path:
        if getattr(sys, "frozen", False):
            return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent)) / "assets" / name
        return Path(__file__).resolve().parents[1] / "assets" / "toolbox_icons" / name

    def _set_window_icon(self) -> None:
        path = self._asset_path(self.spec.icon_name)
        if not path.is_file():
            return
        try:
            image = Image.open(path).convert("RGBA")
            self._icon_image = ImageTk.PhotoImage(image)
            self.iconphoto(True, self._icon_image)
        except Exception:
            self._icon_image = None

    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        header = ctk.CTkFrame(self, corner_radius=0, fg_color=("#ffffff", "#0b2035"))
        header.grid(row=0, column=0, sticky="ew")
        header.grid_columnconfigure(1, weight=1)
        icon_path = self._asset_path(self.spec.icon_name)
        if icon_path.is_file():
            icon = ctk.CTkImage(Image.open(icon_path), size=(64, 64))
            icon_label = ctk.CTkLabel(header, text="", image=icon)
            icon_label.image = icon
        else:
            icon_label = ctk.CTkLabel(header, text="工具", width=64, height=64, corner_radius=16, fg_color=self.spec.accent)
        icon_label.grid(row=0, column=0, rowspan=2, padx=(28, 18), pady=22)
        ctk.CTkLabel(
            header,
            text=self.spec.title,
            font=ctk.CTkFont(family="Microsoft YaHei UI", size=28, weight="bold"),
            anchor="w",
        ).grid(row=0, column=1, sticky="sew", pady=(20, 0))
        ctk.CTkLabel(
            header,
            text=self.spec.subtitle,
            text_color=("#52657a", "#a9bdd2"),
            font=ctk.CTkFont(family="Microsoft YaHei UI", size=14),
            anchor="w",
        ).grid(row=1, column=1, sticky="new", pady=(2, 20))
        ctk.CTkLabel(
            header,
            text="灵感工坊 · 独立程序",
            fg_color=("#e7f7f5", "#11374b"),
            text_color=(self.spec.accent, "#77e4d9"),
            corner_radius=14,
            padx=14,
            pady=7,
        ).grid(row=0, column=2, rowspan=2, padx=28)

        body = ctk.CTkFrame(self, fg_color="transparent")
        body.grid(row=1, column=0, padx=24, pady=22, sticky="nsew")
        body.grid_columnconfigure(0, weight=3)
        body.grid_columnconfigure(1, weight=2)
        body.grid_rowconfigure(0, weight=1)

        left = ctk.CTkFrame(body, corner_radius=16, fg_color=("#ffffff", "#0b2035"))
        left.grid(row=0, column=0, padx=(0, 12), sticky="nsew")
        left.grid_columnconfigure(0, weight=1)
        left.grid_rowconfigure(2, weight=1)
        ctk.CTkLabel(left, text="待处理文件", font=ctk.CTkFont(size=18, weight="bold"), anchor="w").grid(
            row=0, column=0, padx=18, pady=(16, 8), sticky="ew"
        )
        controls = ctk.CTkFrame(left, fg_color="transparent")
        controls.grid(row=1, column=0, padx=14, pady=(0, 10), sticky="ew")
        for column in range(5):
            controls.grid_columnconfigure(column, weight=1)
        self._small_button(controls, "添加文件", self._choose_files).grid(row=0, column=0, padx=3, sticky="ew")
        self._small_button(controls, "添加文件夹", self._choose_folder).grid(row=0, column=1, padx=3, sticky="ew")
        self._small_button(controls, "上移", lambda: self._move_selected(-1)).grid(row=0, column=2, padx=3, sticky="ew")
        self._small_button(controls, "下移", lambda: self._move_selected(1)).grid(row=0, column=3, padx=3, sticky="ew")
        self._small_button(controls, "清空", self._clear_paths).grid(row=0, column=4, padx=3, sticky="ew")
        self.file_list = Listbox(
            left,
            selectmode="extended",
            activestyle="none",
            borderwidth=0,
            highlightthickness=1,
            highlightcolor=self.spec.accent,
            highlightbackground="#7b91a8",
            bg="#f4f7fb",
            fg="#172b40",
            selectbackground=self.spec.accent,
            selectforeground="white",
            font=("Microsoft YaHei UI", 11),
        )
        self.file_list.grid(row=2, column=0, padx=16, pady=(0, 8), sticky="nsew")
        self.drop_hint = ctk.CTkLabel(
            left,
            text="可将文件或文件夹拖到这里",
            text_color=("#61788f", "#91a8bf"),
            font=ctk.CTkFont(size=12),
        )
        self.drop_hint.grid(row=3, column=0, padx=16, pady=(0, 14))

        right = ctk.CTkFrame(body, corner_radius=16, fg_color=("#ffffff", "#0b2035"))
        right.grid(row=0, column=1, padx=(12, 0), sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(6, weight=1)
        ctk.CTkLabel(right, text="处理设置", font=ctk.CTkFont(size=18, weight="bold"), anchor="w").grid(
            row=0, column=0, padx=18, pady=(16, 10), sticky="ew"
        )
        output_frame = ctk.CTkFrame(right, fg_color="transparent")
        output_frame.grid(row=1, column=0, padx=18, sticky="ew")
        output_frame.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(output_frame, text="输出根目录", anchor="w").grid(row=0, column=0, columnspan=2, sticky="ew")
        self.output_entry = ctk.CTkEntry(output_frame, textvariable=self.output_root)
        self.output_entry.grid(row=1, column=0, padx=(0, 8), pady=(5, 12), sticky="ew")
        self._small_button(output_frame, "选择", self._choose_output).grid(row=1, column=1, pady=(5, 12))

        self.options_frame = ctk.CTkFrame(right, fg_color=("#f3f7fb", "#102a42"), corner_radius=12)
        self.options_frame.grid(row=2, column=0, padx=18, pady=(0, 14), sticky="ew")
        self.options_frame.grid_columnconfigure(0, weight=1)
        self._build_operation_options()

        self.progress = ctk.CTkProgressBar(right, progress_color=self.spec.accent)
        self.progress.grid(row=3, column=0, padx=18, pady=(2, 6), sticky="ew")
        self.progress.set(0)
        ctk.CTkLabel(right, textvariable=self.status_text, anchor="w", wraplength=350).grid(
            row=4, column=0, padx=18, pady=(0, 8), sticky="ew"
        )
        self.log_box = ctk.CTkTextbox(right, height=130, activate_scrollbars=True)
        self.log_box.grid(row=6, column=0, padx=18, pady=(0, 14), sticky="nsew")
        self.log_box.insert("end", "等待开始。\n")
        self.log_box.configure(state="disabled")
        actions = ctk.CTkFrame(right, fg_color="transparent")
        actions.grid(row=7, column=0, padx=18, pady=(0, 18), sticky="ew")
        actions.grid_columnconfigure(0, weight=1)
        actions.grid_columnconfigure(1, weight=1)
        self.open_button = ctk.CTkButton(
            actions, text="打开输出目录", command=self._open_output, fg_color=("#6c7f92", "#456078"), hover_color="#364f67"
        )
        self.open_button.grid(row=0, column=0, padx=(0, 6), sticky="ew")
        self.run_button = ctk.CTkButton(
            actions,
            text="开始处理",
            command=self._start,
            fg_color=self.spec.accent,
            hover_color=self.spec.accent_hover,
            font=ctk.CTkFont(size=15, weight="bold"),
        )
        self.run_button.grid(row=0, column=1, padx=(6, 0), sticky="ew")

    def _small_button(self, parent: Any, text: str, command: Any) -> ctk.CTkButton:
        return ctk.CTkButton(
            parent,
            text=text,
            command=command,
            height=32,
            fg_color=("#e7eef5", "#18344d"),
            hover_color=("#d7e2ec", "#21445f"),
            text_color=("#20364b", "#e2edf7"),
        )

    def _build_operation_options(self) -> None:
        if self.spec.operation_id == "images_to_pdf":
            self.pdf_name = StringVar(value="图片批量转PDF")
            ctk.CTkLabel(self.options_frame, text="PDF 文件名", anchor="w").grid(row=0, column=0, padx=14, pady=(12, 4), sticky="ew")
            ctk.CTkEntry(self.options_frame, textvariable=self.pdf_name).grid(row=1, column=0, padx=14, pady=(0, 12), sticky="ew")
        elif self.spec.operation_id == "image_deskew":
            self.replace_original = ctk.BooleanVar(value=True)
            self.recursive = ctk.BooleanVar(value=False)
            self.confidence = StringVar(value="0.80")
            ctk.CTkCheckBox(
                self.options_frame,
                text="归正后替换原文件（处理前请确认备份）",
                variable=self.replace_original,
                fg_color=self.spec.accent,
            ).grid(row=0, column=0, padx=14, pady=(12, 7), sticky="w")
            ctk.CTkCheckBox(
                self.options_frame, text="递归扫描子文件夹", variable=self.recursive, fg_color=self.spec.accent
            ).grid(row=1, column=0, padx=14, pady=7, sticky="w")
            confidence_row = ctk.CTkFrame(self.options_frame, fg_color="transparent")
            confidence_row.grid(row=2, column=0, padx=14, pady=(7, 12), sticky="ew")
            confidence_row.grid_columnconfigure(1, weight=1)
            ctk.CTkLabel(confidence_row, text="置信度阈值").grid(row=0, column=0, padx=(0, 10))
            ctk.CTkEntry(confidence_row, textvariable=self.confidence, width=90).grid(row=0, column=1, sticky="e")
        else:
            self.target_size = StringVar(value="500")
            self.target_unit = StringVar(value="KB")
            self.quality = ctk.IntVar(value=85)
            size_row = ctk.CTkFrame(self.options_frame, fg_color="transparent")
            size_row.grid(row=0, column=0, padx=14, pady=(12, 8), sticky="ew")
            size_row.grid_columnconfigure(1, weight=1)
            ctk.CTkLabel(size_row, text="目标体积").grid(row=0, column=0, padx=(0, 10))
            ctk.CTkEntry(size_row, textvariable=self.target_size).grid(row=0, column=1, padx=(0, 8), sticky="ew")
            ctk.CTkOptionMenu(size_row, values=["KB", "MB"], variable=self.target_unit, width=78).grid(row=0, column=2)
            self.quality_label = ctk.CTkLabel(self.options_frame, text="起始质量：85%", anchor="w")
            self.quality_label.grid(row=1, column=0, padx=14, sticky="ew")
            ctk.CTkSlider(
                self.options_frame,
                from_=5,
                to=95,
                number_of_steps=90,
                variable=self.quality,
                progress_color=self.spec.accent,
                command=lambda value: self.quality_label.configure(text=f"起始质量：{int(value)}%"),
            ).grid(row=2, column=0, padx=14, pady=(4, 12), sticky="ew")

    def _install_drop_target(self) -> None:
        if TkinterDnD is None:
            self.drop_hint.configure(text="可通过上方按钮添加文件或文件夹")
            return
        try:
            TkinterDnD._require(self)
            self.file_list.drop_target_register(DND_FILES)
            self.file_list.dnd_bind("<<Drop>>", self._on_drop)
        except Exception:
            self.drop_hint.configure(text="可通过上方按钮添加文件或文件夹")

    def _on_drop(self, event: Any) -> str:
        try:
            values = self.tk.splitlist(event.data)
        except Exception:
            values = (str(event.data),)
        self._add_paths(Path(value.strip("{}")) for value in values)
        return "break"

    def _choose_files(self) -> None:
        values = filedialog.askopenfilenames(title=f"选择{self.spec.title}文件", filetypes=self.spec.file_types)
        self._add_paths(Path(value) for value in values)

    def _choose_folder(self) -> None:
        value = filedialog.askdirectory(title="选择文件夹")
        if value:
            self._add_paths((Path(value),))

    def _choose_output(self) -> None:
        value = filedialog.askdirectory(title="选择输出根目录", initialdir=self.output_root.get())
        if value:
            self.output_root.set(value)

    def _add_paths(self, values: Iterable[Path]) -> None:
        seen = {str(path).casefold() for path in self.paths}
        changed = False
        for value in values:
            path = value.expanduser()
            try:
                path = path.resolve(strict=True)
            except OSError:
                continue
            if path.is_file() and path.suffix.casefold() not in self.spec.extensions:
                continue
            key = str(path).casefold()
            if key in seen:
                continue
            seen.add(key)
            self.paths.append(path)
            changed = True
        if changed:
            self._refresh_list()

    def _refresh_list(self) -> None:
        self.file_list.delete(0, "end")
        for index, path in enumerate(self.paths, start=1):
            kind = "文件夹" if path.is_dir() else path.suffix.upper().lstrip(".")
            self.file_list.insert("end", f"{index:02d}  [{kind}]  {path}")
        self.status_text.set(f"已选择 {len(self.paths)} 个项目")

    def _move_selected(self, offset: int) -> None:
        selection = list(self.file_list.curselection())
        if len(selection) != 1:
            return
        source = selection[0]
        target = source + offset
        if target < 0 or target >= len(self.paths):
            return
        self.paths[source], self.paths[target] = self.paths[target], self.paths[source]
        self._refresh_list()
        self.file_list.selection_set(target)
        self.file_list.see(target)

    def _clear_paths(self) -> None:
        if self.worker is not None and self.worker.is_alive():
            return
        self.paths.clear()
        self._refresh_list()
        self.status_text.set("请选择文件或文件夹")

    def _parameters(self) -> dict[str, Any]:
        if self.spec.operation_id == "images_to_pdf":
            return {"output_stem": self.pdf_name.get().strip() or "图片批量转PDF"}
        if self.spec.operation_id == "image_deskew":
            confidence = float(self.confidence.get().strip())
            if not 0.0 <= confidence <= 1.0:
                raise ValueError("置信度阈值必须在 0 到 1 之间。")
            return {
                "replace_original": bool(self.replace_original.get()),
                "scan_folders": True,
                "confidence_threshold": confidence,
                "max_workers": "auto",
            }
        target = int(self.target_size.get().strip())
        if target <= 0:
            raise ValueError("目标体积必须大于 0。")
        return {
            "compress_mode": "target_size",
            "quality": int(self.quality.get()),
            "target_size_value": target,
            "target_size_unit": self.target_unit.get(),
        }

    def _start(self) -> None:
        if self.worker is not None and self.worker.is_alive():
            return
        if not self.paths:
            messagebox.showwarning(self.spec.title, "请先添加需要处理的文件或文件夹。", parent=self)
            return
        output_root = Path(self.output_root.get().strip()).expanduser()
        try:
            output_root.mkdir(parents=True, exist_ok=True)
            parameters = self._parameters()
        except (OSError, ValueError) as exc:
            messagebox.showerror(self.spec.title, str(exc), parent=self)
            return
        if self.spec.operation_id == "image_deskew" and bool(self.replace_original.get()):
            if not messagebox.askyesno(
                self.spec.title,
                "当前设置会替换原文件。请确认重要文件已经备份。\n\n是否继续？",
                icon="warning",
                parent=self,
            ):
                return
        request = ToolboxOperationRequest(
            request_id=uuid.uuid4().hex,
            operation_id=self.spec.operation_id,
            input_paths=tuple(self.paths),
            output_root=output_root,
            recursive=bool(self.recursive.get()) if hasattr(self, "recursive") else False,
            overwrite=False,
            parameters=parameters,
            timeout_seconds=900,
        )
        self.last_output_dir = request.output_dir
        self.run_button.configure(state="disabled", text="处理中…")
        self.progress.set(0.02)
        self._write_log("开始处理。")
        self.worker = threading.Thread(target=self._run_request, args=(request,), daemon=True)
        self.worker.start()

    def _run_request(self, request: ToolboxOperationRequest) -> None:
        try:
            result = run_toolbox_operation(
                request,
                progress_callback=lambda percent, text: self.events.put(("progress", (percent, text))),
            )
            self.events.put(("done", result))
        except Exception as exc:  # noqa: BLE001 - UI 线程统一展示可读错误
            self.events.put(("error", str(exc)))

    def _poll_events(self) -> None:
        while True:
            try:
                event_type, payload = self.events.get_nowait()
            except queue.Empty:
                break
            if event_type == "progress":
                percent, text = payload
                self.progress.set(max(0.0, min(1.0, float(percent) / 100.0)))
                self.status_text.set(str(text))
                self._write_log(str(text))
            elif event_type == "done":
                self._finish_result(payload)
            elif event_type == "error":
                self._finish_error(str(payload))
        self.after(80, self._poll_events)

    def _finish_result(self, result: ToolboxOperationResult) -> None:
        self.run_button.configure(state="normal", text="开始处理")
        self.progress.set(1.0)
        successful = sum(1 for item in result.items if item.status == TASK_STATUS_SUCCESS)
        failed = len(result.items) - successful
        summary = f"{result.message or '处理完成'} 成功 {successful}，失败 {failed}。"
        self.status_text.set(summary)
        self._write_log(summary)
        for item in result.items:
            if item.status != TASK_STATUS_SUCCESS:
                self._write_log(f"失败：{item.input_path.name} — {item.message or item.error_code}")
        if failed:
            messagebox.showwarning(self.spec.title, summary, parent=self)
        else:
            messagebox.showinfo(self.spec.title, summary, parent=self)

    def _finish_error(self, message: str) -> None:
        self.run_button.configure(state="normal", text="开始处理")
        self.progress.set(0)
        self.status_text.set("处理失败")
        self._write_log(f"处理失败：{message}")
        messagebox.showerror(self.spec.title, message, parent=self)

    def _write_log(self, text: str) -> None:
        self.log_box.configure(state="normal")
        self.log_box.insert("end", text.rstrip() + "\n")
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def _open_output(self) -> None:
        path = self.last_output_dir or Path(self.output_root.get().strip()).expanduser()
        try:
            path.mkdir(parents=True, exist_ok=True)
            os.startfile(str(path))  # type: ignore[attr-defined]
        except OSError as exc:
            messagebox.showerror(self.spec.title, f"无法打开输出目录：\n{exc}", parent=self)

    def _on_close(self) -> None:
        if self.worker is not None and self.worker.is_alive():
            if not messagebox.askyesno(self.spec.title, "任务仍在处理中，确定要关闭程序吗？", parent=self):
                return
        self.destroy()


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="灵感工坊独立小程序")
    parser.add_argument("--operation", choices=tuple(PROGRAM_SPECS))
    parser.add_argument("--smoke-timeout", type=float, default=0.0, help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    configure_bundled_runtime()
    args = _parse_args(list(sys.argv[1:] if argv is None else argv))
    operation_id = resolve_operation_id(args.operation)
    if operation_id is None:
        messagebox.showerror(
            "灵感工坊",
            "无法识别要启动的工具。\n\n"
            "可尝试：\n"
            "1. 使用文件夹内正式名称的 EXE 启动\n"
            "2. 命令行加参数：--operation images_to_pdf\n"
            "3. 确认 product.json 与程序在同一产品目录",
        )
        return 2
    app = ToolboxMiniApp(PROGRAM_SPECS[operation_id])
    if args.smoke_timeout > 0:
        app.after(max(100, int(args.smoke_timeout * 1000)), app.destroy)
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
