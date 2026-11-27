"""Configure a calibration experiment and inspect its saved acquisition sequence."""
from collections import deque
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

from .experiment import CRV_METHODS, DEFAULT_RESULTS, ROOT
from .kinematics import MODEL_ID, URDF_SHA256
from .playback import PlaybackView


METHODS = {
    "cvg25_grid": "CVG25（固定网格 RGB-D）",
    "cvg25_nbv": "信息增益 NBV + CVG25（RGB-D）",
    "dvqf": "DVQF（板系多朝向）",
    "cvg25_dvqf": "DVQF 评分 + CVG25（固定网格）",
    "crv2023": "CRV 2023",
    "crv2023_quality": "CRV 2023 + 质量评分",
    "crv2023_anneal": "CRV 2023 + 退火",
    "crv2023_quality_anneal": "CRV 2023 + 质量评分与退火",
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
        window.title("整板入镜对照实验 · 天机 M6 双臂")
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
        self.chart_image = None
        self.files = {}

        self.method = tk.StringVar(value=METHODS["crv2023"])
        self.secondary = tk.StringVar(value=METHODS["crv2023_quality"])
        self.third = tk.StringVar(value=METHODS["crv2023_anneal"])
        self.fourth = tk.StringVar(value=METHODS["crv2023_quality_anneal"])
        self.backend = tk.StringVar(value=BACKENDS["isaac-live"])
        self.budget = tk.StringVar(value="48")
        self.full_board = tk.BooleanVar(value=True)
        self.bank_name = tk.StringVar(value=DEFAULT_BANK_LABEL)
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
        self.run_button = ttk.Button(controls, text="运行实验", command=self.run)
        self.run_button.grid(row=2, column=5, sticky="e", pady=(7, 0))

        ttk.Label(controls, text="采图方式").grid(row=2, column=0, sticky="w", pady=(7, 0), padx=(0, 8))
        self.backend_control = ttk.Combobox(controls, textvariable=self.backend, values=list(BACKENDS.values()),
                                            state="readonly", width=25)
        self.backend_control.grid(row=2, column=1, sticky="ew", padx=(0, 18), pady=(7, 0))
        ttk.Label(controls, text="视点预算").grid(row=2, column=2, sticky="w", padx=(0, 8), pady=(7, 0))
        self.budget_control = ttk.Spinbox(controls, textvariable=self.budget, from_=1, to=48, width=4)
        self.budget_control.grid(row=2, column=3, sticky="w", pady=(7, 0))
        self.full_board_control = ttk.Checkbutton(controls, text="要求整块打印板入镜",
                                                  variable=self.full_board, command=self.settings_changed)
        self.full_board_control.grid(row=0, column=4, columnspan=2, sticky="w")
        scene = ROOT / "Open_HandEye_Isaac.cmd"
        if scene.is_file():
            ttk.Button(controls, text="查看 Isaac 场景", command=lambda: self.open_path(scene)).grid(
                row=2, column=4, sticky="e", padx=(14, 0), pady=(7, 0))

        self.bank_frame = ttk.Frame(controls)
        self.bank_frame.grid(row=3, column=0, columnspan=6, sticky="ew", pady=(7, 0))
        self.bank_frame.columnconfigure(1, weight=1)
        self.bank_button = ttk.Button(self.bank_frame, text="选择回放图库", command=self.pick_bank)
        self.bank_button.grid(row=0, column=0)
        ttk.Label(self.bank_frame, textvariable=self.bank_name, anchor="w", width=1).grid(
            row=0, column=1, sticky="ew", padx=8)
        self.bank_reset = ttk.Button(self.bank_frame, text="使用默认图库", command=lambda: self.set_bank(None))
        self.bank_reset.grid(row=0, column=2)
        self.bank_frame.grid_remove()

        ttk.Label(outer, textvariable=self.status, anchor="w", wraplength=max(700, width-45)).grid(
            row=1, column=0, sticky="ew", pady=7)
        self.tabs = ttk.Notebook(outer)
        self.tabs.grid(row=2, column=0, sticky="nsew")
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
        self.file_buttons = {}
        for key, label in (("report", "打开实验报告"), ("curve", "打开精度曲线"), ("audit", "打开增益检验图")):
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
        self.budget.trace_add("write", self.settings_changed)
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
            raise ValueError("视点预算须为 1 到 48 的整数。") from None
        return self.selected_methods(), self.selected_backend(), budget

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
        methods = self.selected_methods()
        can_constrain = set(methods).issubset(CRV_METHODS)
        self.full_board_control.configure(state="normal" if can_constrain else "disabled")
        if not can_constrain:
            self.full_board.set(False)
        if "custom" in methods:
            self.policy_button.pack(side="right", padx=5)
        else:
            self.policy_button.pack_forget()
        if self.result is not None:
            self.clear_result()
        self.status.set("点击「运行实验」使用当前配置。")

    def backend_changed(self, *_):
        if self.selected_backend() == "replay":
            self.bank_frame.grid()
        else:
            self.bank_frame.grid_remove()
        self.settings_changed()

    def set_bank(self, path):
        self.capture_bank = Path(path) if path else None
        self.bank_name.set(str(path) if path else DEFAULT_BANK_LABEL)
        self.settings_changed()

    def pick_bank(self):
        path = filedialog.askdirectory(title="选择本次回放使用的图库文件夹",
                                       initialdir=self.capture_bank or ROOT)
        if path:
            self.set_bank(path)

    def load_latest_matching(self):
        methods, backend, budget = self.parameters()
        for path in sorted((DEFAULT_RESULTS / "full_board").glob("*/run_config.json"), reverse=True):
            try:
                cfg = read_json(path)
                if (cfg.get("status") == "completed" and cfg.get("methods") == methods and
                        cfg.get("full_board", False) == self.full_board.get() and
                        len(cfg.get("seeds", [])) == 1 and cfg.get("budget") == budget and cfg.get("backend") == backend):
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
        labels = METHODS
        if comparison.is_file():
            stats = read_json(comparison)
            config_path = directory / "run_config.json"
            config = read_json(config_path) if config_path.is_file() else {}
            if config.get("status") not in (None, "completed"):
                raise ValueError("这次实验尚未完成。")
            methods = stats["methods"]
            # The original 48-view report stored its budget only in run_config.json.
            budget = config.get("budget", stats.get("budget", 48))
            backend = BACKENDS.get(config.get("backend"), "")
        elif (directory / "summary.json").is_file():
            config = read_json(directory / "summary.json")
            methods = [config.get("method") or config["policy"]]
            budget = config["budget"]
            backend = config.get("backend", "")
            if not config.get("method") and config.get("solver") == "cvg25":
                policy = methods[0]
                label = METHODS.get(policy, policy).removesuffix(" + Park–Martin")
                labels = {**METHODS, policy: f"{label} + CVG25（历史混合方法）"}
        else:
            raise ValueError("请选择含 comparison.json 或 summary.json 的实验结果目录。")
        if config.get("model_id", MODEL_ID) != MODEL_ID or config.get("urdf_sha256", URDF_SHA256) != URDF_SHA256:
            raise ValueError("这次实验使用了另一份机器人模型。")
        self.playback.method_labels = labels
        self.playback.load(directory, methods)
        self.tabs.select(self.playback)
        self.result = directory
        self.files = {"curve": directory / f"{budget}点精度曲线.png",
                      "report": directory / "实验报告.html", "audit": directory / "候选增益检验.png"}
        self.open_button.configure(state="normal")
        for key, button in self.file_buttons.items():
            button.configure(state="normal" if self.files[key].is_file() else "disabled")
        self.tabs.tab(self.overview, state="normal" if self.files["curve"].is_file() else "disabled")
        self.chart_image = None
        display = "历史实验" if previous else "本次实验已完成"
        method_labels = " / ".join(labels.get(m, m) for m in methods)
        groups = len(self.playback.index)
        budget_label = f"{groups} 组 · 每组每种方法 {budget} 次" if groups > 1 else f"每种方法 {budget} 次"
        constraint = " · 整板入镜约束" if config.get("full_board") else ""
        self.status.set(f"{display} · {method_labels} · {budget_label} · {backend}{constraint}")

    def clear_result(self):
        self.playback.clear()
        self.files.clear()
        self.chart.delete("all")
        self.chart_image = self.result = None
        self.open_button.configure(state="disabled")
        for button in self.file_buttons.values():
            button.configure(state="disabled")
        self.tabs.select(self.playback)
        self.tabs.tab(self.overview, state="disabled")

    def open_path(self, path):
        if path:
            try:
                os.startfile(path)
            except OSError as exc:
                messagebox.showerror("打开失败", str(exc))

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
        for widget in (self.method_control, self.secondary_control, self.backend_control):
            widget.configure(state="disabled" if running else "readonly")
        self.third_control.configure(state="disabled" if running or self.secondary.get() == NO_SECONDARY else "readonly")
        self.fourth_control.configure(state="disabled" if running or self.third.get() == NO_SECONDARY else "readonly")
        self.full_board_control.configure(state="disabled" if running or not set(self.selected_methods()).issubset(CRV_METHODS)
                                          else "normal")
        for widget in (self.run_button, self.budget_control, self.bank_button,
                       self.bank_reset, self.history_button):
            widget.configure(state="disabled" if running else "normal")

    def run(self):
        if self.process is not None:
            return
        try:
            methods, backend, budget = self.parameters()
        except ValueError as exc:
            messagebox.showerror("检查实验参数", str(exc))
            return
        command = [sys.executable, "-m", __package__ + ".paired_experiment", "--methods", *methods,
                   "--budget", str(budget), "--backend", backend]
        if self.full_board.get():
            command.append("--full-board")
        if backend == "replay" and self.capture_bank:
            command.extend(["--captures", str(self.capture_bank)])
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
        self.status.set(f"正在准备实验 · 每种方法 {budget} 次 · {self.backend.get()}")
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
