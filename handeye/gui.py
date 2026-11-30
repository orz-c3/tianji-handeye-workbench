"""Configure a calibration experiment and inspect its saved acquisition sequence."""
from collections import deque
from datetime import datetime
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from experiments.board_factorial.policy import ONLINE_METHOD
from .experiment import DEFAULT_RESULTS, ROOT, VALIDATION_DEPTH_FRAMES
from .method_labels import CRV_LABELS, DEPTH_PLANE_LABEL, HISTORICAL_CENTER_LABELS
from .orbit import OrbitPanel
from .playback import PlaybackView
from .quality_library import DEFAULT_LIBRARY_ROOT, condition_metadata, create_library, library_info
from .robot_versions import DEFAULT_VERSION, ROBOT_VERSIONS, get_robot_version, version_from_metadata


METHODS = {
    ONLINE_METHOD: CRV_LABELS[ONLINE_METHOD],
    "depth_plane": DEPTH_PLANE_LABEL,
    "cvg25_grid": "CVG25（固定网格 RGB-D）",
    "cvg25_nbv": "信息增益 NBV + CVG25（RGB-D）",
    "dvqf": "DVQF（板系多朝向）",
    "cvg25_dvqf": "DVQF 评分 + CVG25（固定网格）",
    **CRV_LABELS,
    "information": "信息增益 NBV + Park–Martin",
    "diversity": "位姿多样性 + Park–Martin",
    "random": "随机选点 + Park–Martin",
    "custom": "我的选点策略 + Park–Martin",
}
NO_SECONDARY = "无"
BACKENDS = {
    "isaac-live": "Isaac 实时采图（每次重新拍摄）",
    "replay": "回放已保存图库",
    "pinhole": "快速针孔仿真",
}
DEFAULT_BANK_LABEL = "自动匹配所选方法的图库"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


class ExperimentWindow:
    def __init__(self, window):
        self.window = window
        window.title("主动手眼标定 · 天机 M6 双臂")
        width = min(1240, window.winfo_screenwidth() - 32)
        height = min(850, window.winfo_screenheight() - 90)
        window.geometry(f"{width}x{height}")
        window.minsize(min(825, width), min(555, height))
        self.messages = queue.Queue()
        self.output = deque(maxlen=12)
        self.process = None
        self.result = None
        self.completed = None
        self.capture_bank = None
        self.training_library = None
        self.library_choices = {}
        self.import_source_dir = DEFAULT_RESULTS
        self.chart_image = None
        self.files = {}

        self.method = tk.StringVar(value=METHODS[ONLINE_METHOD])
        self.secondary = tk.StringVar(value=NO_SECONDARY)
        self.third = tk.StringVar(value=NO_SECONDARY)
        self.fourth = tk.StringVar(value=NO_SECONDARY)
        isaac_python = Path(os.environ.get("ISAAC_SIM_PATH", "D:/Isaac/Sim")) / "python.bat"
        default_backend = "isaac-live" if isaac_python.is_file() else "pinhole"
        self.backend = tk.StringVar(value=BACKENDS[default_backend])
        self.robot_version = tk.StringVar(value=DEFAULT_VERSION)
        self.budget = tk.StringVar(value="36")
        self.validation_budget = tk.StringVar(value="12")
        self.validation_depth_frames = tk.StringVar(value=str(VALIDATION_DEPTH_FRAMES))
        self.total_shots = tk.StringVar()
        self.quality_alarm = tk.BooleanVar(value=False)
        self.alarm_image = None
        self.bank_name = tk.StringVar(value=DEFAULT_BANK_LABEL)
        self.reuse_library = tk.BooleanVar(value=False)
        self.library_name = tk.StringVar(value="选择同一工况的照片库")
        self.library_details = tk.StringVar()
        self.condition_note = tk.StringVar()
        self.status = tk.StringVar(value="选择实验方法，点击「运行实验」开始采图。")

        outer = ttk.Frame(window, padding=(12, 9))
        outer.pack(fill="both", expand=True)
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(2, weight=1)
        controls = ttk.Frame(outer)
        controls.grid(row=0, column=0, sticky="ew")
        controls.columnconfigure((1, 3), weight=1)
        ttk.Label(controls, text="主方法").grid(row=0, column=0, sticky="w", padx=(0, 8))
        self.method_control = ttk.Combobox(controls, textvariable=self.method, values=list(METHODS.values()),
                                           state="readonly", width=18)
        self.method_control.grid(row=0, column=1, sticky="ew", padx=(0, 10))
        ttk.Label(controls, text="副方法").grid(row=0, column=2, sticky="w", padx=(0, 8))
        self.secondary_control = ttk.Combobox(controls, textvariable=self.secondary, state="readonly", width=18)
        self.secondary_control.grid(row=0, column=3, sticky="ew", padx=(0, 10))
        ttk.Label(controls, text="第三方法").grid(row=1, column=0, sticky="w", padx=(0, 8))
        self.third_control = ttk.Combobox(controls, textvariable=self.third, state="readonly", width=18)
        self.third_control.grid(row=1, column=1, sticky="ew", padx=(0, 10))
        ttk.Label(controls, text="第四方法").grid(row=1, column=2, sticky="w", padx=(0, 8))
        self.fourth_control = ttk.Combobox(controls, textvariable=self.fourth, state="readonly", width=18)
        self.fourth_control.grid(row=1, column=3, sticky="ew", padx=(0, 10))
        ttk.Label(controls, text="机械臂型号").grid(row=0, column=4, sticky="e", padx=(6, 5))
        self.robot_control = ttk.Combobox(controls, textvariable=self.robot_version, values=ROBOT_VERSIONS,
                                          state="readonly", width=6)
        self.robot_control.grid(row=0, column=5, sticky="ew")
        self.run_button = ttk.Button(controls, text="运行实验", command=self.run)
        self.run_button.grid(row=2, column=5, sticky="e", pady=(7, 0))

        ttk.Label(controls, text="采图方式").grid(row=2, column=0, sticky="w", pady=(7, 0), padx=(0, 8))
        self.backend_control = ttk.Combobox(controls, textvariable=self.backend, values=list(BACKENDS.values()),
                                            state="readonly", width=25)
        self.backend_control.grid(row=2, column=1, sticky="ew", padx=(0, 18), pady=(7, 0))
        ttk.Label(controls, text="标定拍数").grid(row=2, column=2, sticky="w", padx=(0, 8), pady=(7, 0))
        shot_controls = ttk.Frame(controls)
        shot_controls.grid(row=2, column=3, sticky="w", pady=(7, 0))
        self.budget_control = ttk.Spinbox(shot_controls, textvariable=self.budget, from_=1, to=48, width=4)
        self.budget_control.pack(side="left")
        ttk.Label(shot_controls, text="验证视点").pack(side="left", padx=(8, 4))
        self.validation_control = ttk.Spinbox(shot_controls, textvariable=self.validation_budget,
                                              from_=1, to=48, width=4)
        self.validation_control.pack(side="left")
        depth_controls = ttk.Frame(controls)
        depth_controls.grid(row=3, column=0, columnspan=6, sticky="w", pady=(4, 0))
        self.depth_label = ttk.Label(depth_controls, text="平面法每视点深度帧数")
        self.depth_label.pack(side="left", padx=(0, 8))
        self.depth_frames_control = ttk.Entry(depth_controls, textvariable=self.validation_depth_frames, width=5)
        self.depth_frames_control.pack(side="left")
        ttk.Label(depth_controls, textvariable=self.total_shots).pack(side="left", padx=(12, 0))
        self.alarm_control = ttk.Checkbutton(controls, text="拍后质量告警", variable=self.quality_alarm,
                                             command=self.settings_changed)
        self.alarm_control.grid(row=1, column=4, columnspan=2, sticky="e")
        scene = ROOT / "Open_HandEye_Isaac.cmd"
        if scene.is_file():
            ttk.Button(controls, text="查看 Isaac 场景", command=lambda: self.open_scene(scene)).grid(
                row=2, column=4, sticky="e", padx=(14, 0), pady=(7, 0))

        self.bank_frame = ttk.Frame(controls)
        self.bank_frame.grid(row=4, column=0, columnspan=6, sticky="ew", pady=(7, 0))
        self.bank_frame.columnconfigure(1, weight=1)
        self.bank_button = ttk.Button(self.bank_frame, text="选择回放图库", command=self.pick_bank)
        self.bank_button.grid(row=0, column=0)
        ttk.Label(self.bank_frame, textvariable=self.bank_name, anchor="w", width=1).grid(
            row=0, column=1, sticky="ew", padx=8)
        self.bank_reset = ttk.Button(self.bank_frame, text="使用默认图库", command=lambda: self.set_bank(None))
        self.bank_reset.grid(row=0, column=2)
        self.bank_frame.grid_remove()

        self.library_frame = ttk.Frame(controls)
        self.library_frame.grid(row=4, column=0, columnspan=6, sticky="ew", pady=(7, 0))
        self.library_frame.columnconfigure(1, weight=1)
        self.reuse_control = ttk.Checkbutton(self.library_frame, text="使用所选工况照片库，并追加本次采集",
                                            variable=self.reuse_library, command=self.settings_changed)
        self.reuse_control.grid(row=0, column=0, sticky="w", padx=(0, 12))
        self.new_library_frame = ttk.Frame(self.library_frame)
        self.new_library_frame.grid(row=0, column=1, sticky="ew")
        self.new_library_frame.columnconfigure(1, weight=1)
        ttk.Label(self.new_library_frame, text="新库工况备注（选填）").grid(row=0, column=0, padx=(0, 5))
        self.note_control = ttk.Entry(self.new_library_frame, textvariable=self.condition_note, width=16)
        self.note_control.grid(row=0, column=1, sticky="ew")
        self.library_create = ttk.Button(self.new_library_frame, text="新建空库", command=self.create_training_library)
        self.library_create.grid(row=0, column=2, padx=(6, 0))
        self.existing_library_frame = ttk.Frame(self.library_frame)
        self.existing_library_frame.grid(row=0, column=1, sticky="ew")
        self.existing_library_frame.columnconfigure(0, weight=1)
        self.library_combo = ttk.Combobox(self.existing_library_frame, textvariable=self.library_name,
                                          state="readonly", postcommand=self.refresh_library_choices)
        self.library_combo.grid(row=0, column=0, sticky="ew")
        self.library_combo.bind("<<ComboboxSelected>>", self.pick_listed_library)
        self.library_browse = ttk.Button(self.existing_library_frame, text="浏览目录…", command=self.browse_library)
        self.library_browse.grid(row=0, column=1, padx=(6, 0))
        self.library_import = ttk.Button(self.existing_library_frame, text="导入旧采集…",
                                         state="disabled", command=self.import_training_run)
        self.library_import.grid(row=0, column=2, padx=(6, 0))
        self.library_detail_label = ttk.Label(self.library_frame, textvariable=self.library_details,
                                              wraplength=max(600, width - 70))
        self.library_detail_label.grid(row=1, column=0, columnspan=2, sticky="w")
        self.library_frame.bind("<Configure>", lambda event: self.library_detail_label.configure(
            wraplength=max(300, event.width - 4)))

        feedback = ttk.Frame(outer)
        feedback.grid(row=1, column=0, sticky="ew", pady=7)
        feedback.columnconfigure(0, weight=1)
        ttk.Label(feedback, textvariable=self.status, anchor="w", wraplength=max(700, width-45)).grid(
            row=0, column=0, columnspan=2, sticky="ew")
        self.alarm_notice = ttk.Label(feedback, foreground="#9b4812", wraplength=max(550, width-155))
        self.alarm_notice.grid(row=1, column=0, sticky="ew")
        self.alarm_open = ttk.Button(feedback, text="查看此拍原图", command=lambda: self.open_path(self.alarm_image))
        self.alarm_open.grid(row=1, column=1, sticky="e")
        self.alarm_notice.grid_remove()
        self.alarm_open.grid_remove()
        self.tabs = ttk.Notebook(outer)
        self.tabs.grid(row=2, column=0, sticky="nsew")
        self.preview = OrbitPanel(self.tabs, robot_version=self.robot_version.get())
        self.tabs.add(self.preview, text="机器人预览")
        self.playback = PlaybackView(self.tabs, method_labels=METHODS)
        self.tabs.add(self.playback, text="采图记录与逐步精度")
        self.overview = ttk.Frame(self.tabs)
        self.tabs.add(self.overview, text="精度曲线总览", state="disabled")
        self.chart = tk.Canvas(self.overview, highlightthickness=0, bg="white", width=320, height=220)
        self.chart.pack(fill="both", expand=True)
        self.chart.bind("<Configure>", self.draw_chart)
        self.chart.bind("<Map>", self.draw_chart)

        footer = ttk.Frame(outer)
        footer.grid(row=3, column=0, sticky="ew", pady=(7, 0))
        self.open_button = ttk.Button(footer, text="打开结果目录", state="disabled",
                                      command=lambda: self.open_path(self.result))
        self.open_button.pack(side="left", padx=(0, 5))
        self.open_library_button = ttk.Button(footer, text="打开工况照片库",
                                              command=lambda: self.open_path(self.files.get("quality_library")))
        self.file_buttons = {}
        for key, label in (("report", "打开实验报告"), ("curve", "打开精度曲线")):
            button = ttk.Button(footer, text=label, state="disabled",
                                command=lambda k=key: self.open_path(self.files.get(k)))
            button.pack(side="left", padx=(0, 5))
            self.file_buttons[key] = button
        self.history_button = ttk.Button(footer, text="查看历史实验…", command=self.pick_history)
        self.history_button.pack(side="right")
        self.policy_button = ttk.Button(footer, text="定位我的策略文件", command=self.locate_policy)
        self.method.trace_add("write", self.method_changed)
        self.secondary.trace_add("write", self.method_changed)
        self.third.trace_add("write", self.method_changed)
        self.fourth.trace_add("write", self.settings_changed)
        self.backend.trace_add("write", self.backend_changed)
        self.robot_version.trace_add("write", self.robot_changed)
        self.budget.trace_add("write", self.settings_changed)
        self.validation_budget.trace_add("write", self.settings_changed)
        self.validation_depth_frames.trace_add("write", self.settings_changed)
        self.condition_note.trace_add("write", self.settings_changed)
        self.method_changed()
        window.protocol("WM_DELETE_WINDOW", self.close)
        self.load_latest_matching()

    def selected_methods(self):
        return [next(key for key, label in METHODS.items() if label == choice)
                for choice in (self.method.get(), self.secondary.get(), self.third.get(), self.fourth.get())
                if choice != NO_SECONDARY]

    def selected_backend(self):
        return next(key for key, label in BACKENDS.items() if label == self.backend.get())

    def parameters(self):
        try:
            budget = int(self.budget.get())
            if not 1 <= budget <= 48:
                raise ValueError
        except ValueError:
            raise ValueError("标定拍数须为 1 到 48 的整数。") from None
        try:
            validation_budget = int(self.validation_budget.get())
            if not 1 <= validation_budget <= 48:
                raise ValueError
        except ValueError:
            raise ValueError("验证视点数须为 1 到 48 的整数。") from None
        methods = self.selected_methods()
        depth_frames = VALIDATION_DEPTH_FRAMES
        if "depth_plane" in methods:
            try:
                depth_frames = int(self.validation_depth_frames.get())
                if depth_frames < 1:
                    raise ValueError
            except ValueError:
                raise ValueError("平面法每视点深度帧数须为正整数。") from None
        return methods, self.selected_backend(), budget, validation_budget, depth_frames

    def method_changed(self, *_):
        used = [self.method.get()]
        for control, variable in ((self.secondary_control, self.secondary), (self.third_control, self.third),
                                  (self.fourth_control, self.fourth)):
            enabled = used[-1] != NO_SECONDARY
            choices = [NO_SECONDARY] + ([name for name in METHODS.values() if name not in used] if enabled else [])
            control.configure(values=choices, state="readonly" if enabled else "disabled")
            if variable.get() not in choices:
                variable.set(NO_SECONDARY)
            used.append(variable.get())
        self.settings_changed()

    def settings_changed(self, *_):
        has_plane = "depth_plane" in self.selected_methods()
        self.depth_frames_control.configure(state="normal" if has_plane else "disabled")
        self.depth_label.configure(state="normal" if has_plane else "disabled")
        try:
            methods, _, budget, validation_budget, depth_frames = self.parameters()
            total = budget + validation_budget
            text = f"每种方法 {budget} 个标定视点，共享 {validation_budget} 个验证视点" if len(methods) > 1 else f"合计 {total} 个视点"
            if has_plane:
                text += f"　平面法计划采集 {budget * depth_frames} 帧标定深度、{validation_budget * depth_frames} 帧验证深度"
            self.total_shots.set(text)
        except ValueError:
            self.total_shots.set("合计 —")
        if "custom" in self.selected_methods():
            self.policy_button.pack(side="right", padx=5)
        else:
            self.policy_button.pack_forget()
        if self.selected_backend() != "replay" and ONLINE_METHOD in self.selected_methods():
            self.library_frame.grid()
            if self.reuse_library.get():
                self.new_library_frame.grid_remove()
                self.existing_library_frame.grid()
                self.library_detail_label.grid()
            else:
                self.existing_library_frame.grid_remove()
                self.library_detail_label.grid_remove()
                self.new_library_frame.grid()
        else:
            self.library_frame.grid_remove()
        if self.result is not None:
            self.clear_result()
        self.status.set("点击「运行实验」使用当前配置。")

    def backend_changed(self, *_):
        if self.selected_backend() == "replay":
            self.bank_frame.grid()
        else:
            self.bank_frame.grid_remove()
        self.settings_changed()

    def robot_changed(self, *_):
        self.set_bank(None)
        self.preview.set_version(self.robot_version.get())
        self.tabs.select(self.preview)

    def set_bank(self, path):
        self.capture_bank = Path(path) if path else None
        self.bank_name.set(str(path) if path else DEFAULT_BANK_LABEL)
        self.settings_changed()

    def pick_bank(self):
        path = filedialog.askdirectory(title="选择本次回放使用的图库文件夹",
                                       initialdir=self.capture_bank or ROOT)
        if path:
            self.set_bank(path)

    def refresh_library_choices(self):
        self.library_choices.clear()
        for path in sorted(DEFAULT_LIBRARY_ROOT.glob("*"), reverse=True):
            if path.is_dir():
                try:
                    info = library_info(path)
                except (OSError, ValueError):
                    continue
                condition = info["condition"]
                caption = " · ".join(filter(None, (
                    f"M6 {condition['robot_version']}", condition["camera"], condition.get("note"), path.name)))
                self.library_choices[caption] = path
        self.library_combo.configure(values=list(self.library_choices))

    def pick_listed_library(self, _event):
        self.set_training_library(self.library_choices[self.library_name.get()])

    def browse_library(self):
        initial = self.training_library or (DEFAULT_LIBRARY_ROOT if DEFAULT_LIBRARY_ROOT.is_dir() else ROOT)
        path = filedialog.askdirectory(title="选择要复用并追加的工况照片库", initialdir=initial)
        if path:
            self.set_training_library(Path(path))

    def create_training_library(self):
        try:
            condition = condition_metadata(self.selected_backend(), self.robot_version.get(),
                                           note=self.condition_note.get().strip())
            path = create_library(DEFAULT_LIBRARY_ROOT, condition)
        except (OSError, ValueError) as exc:
            messagebox.showerror("无法新建工况照片库", str(exc))
            return
        self.reuse_library.set(True)
        self.set_training_library(path)
        self.status.set(f"已新建空库 {path.name}。可以导入同工况的旧采集，也可以直接运行实验。")

    def choose_import_rounds(self, directory):
        from .import_quality_run import discover_runs

        rounds = discover_runs(directory)
        if len(rounds) <= 1:
            return rounds

        dialog = tk.Toplevel(self.window)
        dialog.title("选择要导入的采集轮次")
        dialog.transient(self.window)
        body = ttk.Frame(dialog, padding=10)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(1, weight=1)
        ttk.Label(body, text=f"目标库 {self.training_library.name} · 可用 Ctrl 或 Shift 多选").grid(
            row=0, column=0, sticky="w", pady=(0, 6))
        choices = tk.Listbox(body, selectmode="extended", exportselection=False, width=70,
                             height=min(10, len(rounds)))
        choices.grid(row=1, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(body, orient="vertical", command=choices.yview)
        scroll.grid(row=1, column=1, sticky="ns")
        choices.configure(yscrollcommand=scroll.set)
        for path in rounds:
            choices.insert("end", str(path.relative_to(directory)))
        choices.selection_set(0)
        selected = []

        def accept():
            selected.extend(rounds[i] for i in choices.curselection())
            if selected:
                dialog.destroy()

        buttons = ttk.Frame(body)
        buttons.grid(row=2, column=0, sticky="e", pady=(8, 0))
        ttk.Button(buttons, text="全选", command=lambda: choices.selection_set(0, "end")).pack(side="left")
        ttk.Button(buttons, text="取消", command=dialog.destroy).pack(side="left", padx=5)
        ttk.Button(buttons, text="导入所选轮次", command=accept).pack(side="left")
        dialog.grab_set()
        self.window.wait_window(dialog)
        return selected

    def import_training_run(self):
        from .import_quality_run import import_run

        destination = self.training_library
        if destination is None:
            return
        source = filedialog.askdirectory(title=f"导入至 {destination.name} · 选择单轮采集或配对实验目录",
                                         initialdir=self.import_source_dir)
        if not source:
            return
        directory = Path(source).resolve()
        self.import_source_dir = directory.parent
        try:
            rounds = self.choose_import_rounds(directory)
            if not rounds:
                return
            before = library_info(destination)["batch_count"]
        except (OSError, KeyError, ValueError) as exc:
            messagebox.showerror("无法读取导入目录", str(exc))
            return
        failed = None
        for run in rounds:
            try:
                import_run(run, library=destination)
            except (OSError, KeyError, ValueError) as exc:
                failed = f"失败轮次 {run}\n{exc}"
                break
        try:
            info = library_info(destination)
        except (OSError, ValueError) as exc:
            self.library_details.set(f"无法读取工况库信息 · {exc}")
            messagebox.showerror("无法读取导入结果", f"{failed or destination}\n{exc}")
            return
        self.show_training_library(destination, info)
        result = (f"目标库 {destination.name} · 本次新增 {info['batch_count'] - before} 批 · "
                  f"库内共 {info['batch_count']} 批、{info['frame_count']} 拍。")
        self.status.set(result)
        if failed:
            messagebox.showerror("导入旧采集未完成", f"{result}\n{failed}\n修正后可重新导入所选轮次。")

    def set_training_library(self, path):
        try:
            info = library_info(path)
        except (OSError, ValueError) as exc:
            messagebox.showerror("无法选择工况照片库", str(exc))
            self.training_library = None
            self.library_name.set("选择同一工况的照片库")
            self.library_details.set("")
            self.library_import.configure(state="disabled")
            self.settings_changed()
            return
        self.show_training_library(path, info)
        self.settings_changed()

    def show_training_library(self, path, info):
        self.training_library = path
        self.library_name.set(path.name)
        self.library_import.configure(state="normal" if self.process is None else "disabled")
        condition = info["condition"]
        width, height = condition["resolution"]
        last = datetime.fromisoformat(info["last_capture"]).strftime("%Y-%m-%d %H:%M") if info["last_capture"] else "尚无采集"
        backend = BACKENDS.get(condition["backend"], condition["backend"])
        self.library_details.set(
            f"M6 {condition['robot_version']} · {backend} · {condition['camera']} · {condition['lens']} · "
            f"{width}×{height} · {condition['board']}\n"
            f"工况备注 {condition.get('note') or '未填写'} · {info['batch_count']} 批 / {info['frame_count']} 拍 · "
            f"最近采集 {last}")

    def quality_library_args(self, methods, backend):
        if backend == "replay" or ONLINE_METHOD not in methods:
            return []
        if self.reuse_library.get():
            if self.training_library is None:
                raise ValueError("请先选择要复用的工况照片库。")
            library_info(self.training_library, condition=condition_metadata(backend, self.robot_version.get()))
            return ["--quality-library", str(self.training_library)]
        note = self.condition_note.get().strip()
        return ["--condition-note", note] if note else []

    def load_latest_matching(self):
        methods, backend, budget, validation_budget, depth_frames = self.parameters()
        model = get_robot_version(self.robot_version.get())
        for path in sorted((DEFAULT_RESULTS / "paired").glob("*/run_config.json"), reverse=True):
            try:
                cfg = read_json(path)
                if (cfg.get("schema_version", 0) >= 3 and cfg.get("status") == "completed" and model.matches(cfg) and cfg.get("methods") == methods and
                        len(cfg.get("seeds", [])) == 1 and cfg.get("budget") == budget and cfg.get("backend") == backend
                        and cfg.get("validation_budget", cfg.get("heldout_per_seed", 6)) == validation_budget
                        and ("depth_plane" not in methods or cfg.get("validation_depth_frames", 1) == depth_frames)
                        and cfg.get("quality_alarm", False) == self.quality_alarm.get()):
                    self.load_result(path.parent, previous=True)
                    return
            except (OSError, ValueError, KeyError):
                continue

    def pick_history(self):
        directory = filedialog.askdirectory(title="选择本次要查看的实验结果文件夹", initialdir=DEFAULT_RESULTS)
        if directory:
            try:
                self.load_result(Path(directory), previous=True)
            except (OSError, ValueError, KeyError) as exc:
                messagebox.showerror("无法载入历史实验", str(exc))

    def load_result(self, directory, *, previous=False):
        comparison = directory / "comparison.json"
        labels = {**METHODS, **HISTORICAL_CENTER_LABELS}
        report_files = {}
        report_notice = ""
        if comparison.is_file():
            from .paired_report import METRICS, REPORT, curve_name, generate_report

            stats = read_json(comparison)
            config_path = directory / "run_config.json"
            config = read_json(config_path) if config_path.is_file() else {}
            if config.get("status") not in (None, "completed"):
                raise ValueError("这次实验尚未完成。")
            methods = stats["methods"]
            # The original 48-view report stored its budget only in run_config.json.
            budget = config.get("budget", stats.get("budget", 48))
            backend = BACKENDS.get(config.get("backend"), "")
            report_files = {"curve": directory / curve_name(budget), "report": directory / REPORT}
            if stats.get("accuracy_metrics") != list(METRICS) or not all(p.is_file() for p in report_files.values()):
                try:
                    generate_report(directory)
                except (OSError, ValueError, KeyError) as exc:
                    report_files = {}
                    report_notice = f" · 无法重建精度报告（{exc}）"
        elif (directory / "summary.json").is_file():
            config = read_json(directory / "summary.json")
            methods = [config.get("method") or config["policy"]]
            budget = config["budget"]
            backend = config.get("backend", "")
            if not config.get("method") and config.get("solver") == "cvg25":
                policy = methods[0]
                label = METHODS.get(policy, policy).removesuffix(" + Park–Martin")
                labels[policy] = f"{label} + CVG25（历史混合方法）"
        else:
            raise ValueError("请选择含 comparison.json 或 summary.json 的实验结果目录。")
        model = (version_from_metadata(config)
                 if any(key in config for key in ("robot_version", "model_id", "urdf_sha256")) else None)
        if model and self.robot_version.get() != model.version:
            self.robot_version.set(model.version)
        self.playback.method_labels = labels
        self.playback.load(directory, methods, robot_version=model.version if model else None)
        self.clear_alarm_notice()
        self.tabs.select(self.playback)
        self.result = directory
        self.files = report_files
        self.open_library_button.pack_forget()
        if config.get("quality_library") and Path(config["quality_library"]).is_dir():
            path = Path(config["quality_library"])
            self.files["quality_library"] = path
            self.open_library_button.pack(side="left", after=self.open_button, padx=(0, 5))
            if not previous and self.training_library == path:
                try:
                    self.show_training_library(path, library_info(path))
                except (OSError, ValueError) as exc:
                    self.library_details.set(f"无法读取工况库信息 · {exc}")
        self.open_button.configure(state="normal")
        for key, button in self.file_buttons.items():
            button.configure(state="normal" if key in self.files else "disabled")
        self.tabs.tab(self.overview, state="normal" if "curve" in self.files else "disabled")
        self.chart_image = None
        display = "历史实验" if previous else "本次实验已完成"
        model_label = f"M6 {model.version}" if model else "历史记录未注明型号"
        method_labels = " / ".join(labels.get(m, m) for m in methods)
        groups = len(self.playback.index)
        first_summary = self.playback.panels[0].summary
        validation_budget = first_summary.get("validation_budget", len(first_summary.get("heldout_ids", [])))
        budget_label = f"每种方法标定 {budget} 拍、验证 {validation_budget} 个视点"
        if "depth_plane" in methods:
            for panel in self.playback.panels:
                if panel.summary.get("method") == "depth_plane":
                    budget_label += f" · 平面法每视点计划 {panel.summary['validation_depth_frames']} 帧深度"
                    break
        if groups > 1:
            budget_label = f"{groups} 组 · " + budget_label
        self.status.set(f"{display} · {model_label} · {method_labels} · {budget_label} · {backend}{report_notice}")

    def clear_result(self):
        self.clear_alarm_notice()
        self.playback.clear()
        self.files.clear()
        self.chart.delete("all")
        self.chart_image = self.result = None
        self.open_button.configure(state="disabled")
        self.open_library_button.pack_forget()
        for button in self.file_buttons.values():
            button.configure(state="disabled")
        self.tabs.select(self.preview)
        self.tabs.tab(self.overview, state="disabled")

    def clear_alarm_notice(self):
        self.alarm_image = None
        self.alarm_notice.grid_remove()
        self.alarm_open.grid_remove()

    def show_alarm_notice(self, record):
        if record["status"] == "ok":
            return
        method = record.get("method")
        label = "共享图库" if method == "capture" else METHODS.get(method, method)
        self.alarm_image = record.get("image_path")
        self.alarm_notice.configure(text=f"{label} · 第 {record['attempt']} 拍 · {record['message']}")
        self.alarm_notice.grid()
        self.alarm_open.configure(state="normal" if self.alarm_image else "disabled")
        self.alarm_open.grid()

    def open_path(self, path):
        if path:
            try:
                os.startfile(path)
            except OSError as exc:
                messagebox.showerror("打开失败", str(exc))

    def open_scene(self, path):
        try:
            os.startfile(path, arguments=f"--robot-version {self.robot_version.get()}", cwd=ROOT)
        except OSError as exc:
            messagebox.showerror("打开 Isaac 场景失败", str(exc))

    def draw_chart(self, event=None):
        self.chart.delete("all")
        chart_path = self.files.get("curve")
        width, height = self.chart.winfo_width(), self.chart.winfo_height()
        if chart_path is None or min(width, height) < 2 or not self.chart.winfo_ismapped():
            return
        try:
            with Image.open(chart_path) as source:
                source.thumbnail((width, height), Image.Resampling.LANCZOS)
                self.chart_image = ImageTk.PhotoImage(source)
            self.chart.create_image(width / 2, height / 2, image=self.chart_image)
        except OSError:
            self.chart.create_text(width / 2, height / 2, text="无法读取精度曲线图。")

    def locate_policy(self):
        subprocess.Popen(["explorer.exe", f"/select,{ROOT / 'my_policy.py'}"])

    def lock_controls(self, running):
        for widget in (self.method_control, self.secondary_control, self.backend_control, self.robot_control):
            widget.configure(state="disabled" if running else "readonly")
        self.third_control.configure(state="disabled" if running or self.secondary.get() == NO_SECONDARY else "readonly")
        self.fourth_control.configure(state="disabled" if running or self.third.get() == NO_SECONDARY else "readonly")
        self.depth_frames_control.configure(state="disabled" if running or "depth_plane" not in self.selected_methods() else "normal")
        for widget in (self.run_button, self.budget_control, self.validation_control, self.alarm_control, self.bank_button,
                       self.bank_reset, self.history_button, self.reuse_control, self.note_control,
                       self.library_browse, self.library_create):
            widget.configure(state="disabled" if running else "normal")
        self.library_import.configure(state="disabled" if running or self.training_library is None else "normal")
        self.library_combo.configure(state="disabled" if running else "readonly")

    def run(self):
        if self.process is not None:
            return
        try:
            methods, backend, budget, validation_budget, depth_frames = self.parameters()
            library_args = self.quality_library_args(methods, backend)
        except (OSError, ValueError) as exc:
            messagebox.showerror("检查实验参数", str(exc))
            return
        version = self.robot_version.get()
        command = [sys.executable, "-X", "utf8", "-m", "handeye.paired_experiment", "--robot-version", version, "--methods", *methods,
                   "--budget", str(budget), "--validation-budget", str(validation_budget),
                   "--validation-depth-frames", str(depth_frames), "--backend", backend]
        if self.quality_alarm.get():
            command.append("--quality-alarm")
        if backend == "replay" and self.capture_bank:
            command.extend(["--captures", str(self.capture_bank)])
        command.extend(library_args)
        try:
            self.process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                            text=True, encoding="utf-8", errors="replace",
                                            env={**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"},
                                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as exc:
            messagebox.showerror("启动实验失败", str(exc))
            return
        self.lock_controls(True)
        self.clear_result()
        self.completed = None
        self.output.clear()
        burst = f" · 平面法每视点 {depth_frames} 帧深度" if "depth_plane" in methods else ""
        self.status.set(f"正在准备实验 · M6 {version} · 标定 {budget} 拍、验证 {validation_budget} 个视点{burst} · {self.backend.get()}")
        threading.Thread(target=self.read_output, args=(self.process,), daemon=True).start()
        self.window.after(100, self.poll)

    def read_output(self, proc):
        with proc.stdout as stream:
            for line in stream:
                self.messages.put(("line", line.rstrip()))
        self.messages.put(("end", proc.wait()))

    def poll(self):
        while not self.messages.empty():
            kind, value = self.messages.get_nowait()
            if kind == "line":
                if value:
                    self.output.append(value)
                if value.startswith("PAIR_PROGRESS "):
                    self.status.set(json.loads(value.removeprefix("PAIR_PROGRESS "))["message"])
                elif value.startswith("QUALITY_ALARM "):
                    self.show_alarm_notice(json.loads(value.removeprefix("QUALITY_ALARM ")))
                elif value.startswith("PAIR_DIR "):
                    self.result = Path(value.removeprefix("PAIR_DIR ")).resolve()
                    self.open_button.configure(state="normal")
                elif value.startswith("PAIR_RESULT "):
                    self.completed = Path(value.removeprefix("PAIR_RESULT ")).resolve()
                continue
            self.process = None
            self.lock_controls(False)
            try:
                if value or self.completed is None:
                    cfg = self.result / "run_config.json" if self.result else None
                    detail = read_json(cfg).get("error") if cfg and cfg.is_file() else ""
                    raise ValueError(detail or "\n".join(self.output) or f"进程退出码 {value}")
                self.load_result(self.completed)
            except (OSError, ValueError, KeyError, tk.TclError) as exc:
                self.status.set("本次实验未完成。" + ("可打开结果目录查看运行记录。" if self.result else ""))
                messagebox.showerror("实验未完成", str(exc))
            return
        self.window.after(100, self.poll)

    def close(self):
        if self.process is not None and self.process.poll() is None:
            if not messagebox.askyesno("实验正在运行", "结束本次实验并关闭窗口？"):
                return
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(self.process.pid), "/T", "/F"],
                               capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
            else:
                self.process.terminate()
        self.playback.stop()
        self.window.destroy()


def main():
    window = tk.Tk()
    ExperimentWindow(window)
    window.mainloop()


if __name__ == "__main__":
    main()
