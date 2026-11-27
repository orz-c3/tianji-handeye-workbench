"""Chronological acquisition playback for completed hand–eye experiments."""
import csv
import json
import math
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from PIL import Image, ImageTk

from .method_labels import CRV_LABELS
from .orbit import OrbitPanel


METRICS = {
    "平移误差 (mm)": "translation_mm",
    "旋转误差 (°)": "rotation_deg",
    "留出重投影 RMSE (px)": "heldout_rmse_px",
}
METHOD_NAMES = {
    "cvg25_grid": "CVG25（固定网格 RGB-D）",
    "cvg25_nbv": "信息增益 NBV + CVG25（RGB-D）",
    "dvqf": "DVQF（板系多朝向）",
    "cvg25_dvqf": "DVQF 评分 + CVG25（固定网格）",
    **CRV_LABELS,
    "information": "信息增益（NBV）", "diversity": "位姿多样性",
    "random": "随机选点", "custom": "我的选点策略",
}
FAILURE_NAMES = {
    "Fewer than six usable ChArUco corners or collinear detections": "可用 ChArUco 角点不足或共线",
    "No front-facing planar PnP solution with reprojection RMS below 2 px": "未得到满足重投影误差要求的板位姿",
}


def _json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _run_index(trial):
    """Keep the experiment's configured seed/method order, including old result layouts."""
    config_file = trial / "run_config.json"
    if config_file.is_file():
        config = _json(config_file)
        folders = config.get("run_folders", {})
        if folders:
            return {
                str(seed): {method: trial / folders[str(seed)][method] for method in config["methods"]}
                for seed in config["seeds"]
            }
    summaries = ([trial / "summary.json"] if (trial / "curve.csv").exists()
                 else sorted(trial.glob("runs/seed_*/*/summary.json")))
    index = {}
    for path in summaries:
        summary = _json(path)
        method = summary.get("method") or summary.get("policy")
        index.setdefault(str(summary["seed"]), {})[method] = path.parent
    return dict(sorted(index.items(), key=lambda item: int(item[0])))


def _number(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def _formatted(value):
    return "—" if value is None else f"{value:.3f}"


class _RunPanel(ttk.Frame):
    def __init__(self, owner, method, folder, role, color, metric):
        super().__init__(owner.panel_stack, padding=(4, 3), relief="groove", borderwidth=1)
        self.owner = owner
        self.color = color
        self.metric = metric
        self.folder = folder
        self.index = -1
        self.photo = None
        self.source_image = None
        with (folder / "curve.csv").open(encoding="utf-8-sig", newline="") as handle:
            self.rows = sorted(csv.DictReader(handle), key=lambda r: int(r["attempt"]))
        if not self.rows:
            raise ValueError(f"没有采图记录：{folder}")
        self.attempts = [int(r["attempt"]) for r in self.rows]
        self.successes = sum(r["success"].lower() == "true" for r in self.rows)
        self.summary = _json(folder / "summary.json")
        self.series = {key: [_number(r.get(key)) for r in self.rows] for key in METRICS.values()}
        actions = folder / "actions.json"
        self.poses = {str(a["id"]): a.get("q") for a in _json(actions)} if actions.is_file() else {}

        self.columnconfigure(0, weight=0)
        self.columnconfigure((1, 2), weight=3, uniform="views")
        self.columnconfigure(3, weight=4, uniform="views")
        self.rowconfigure(2, weight=1)
        header = ttk.Frame(self)
        header.grid(row=0, column=0, columnspan=4, sticky="ew", pady=(0, 3))
        header.columnconfigure(1, weight=1)
        ttk.Label(header, text=f"{role}  {owner.method_labels.get(method, method)}",
                  foreground=color).grid(row=0, column=0, sticky="w")
        self.step = tk.StringVar(self)
        ttk.Label(header, textvariable=self.step).grid(row=0, column=1, sticky="e", padx=8)
        self.play = ttk.Button(header, text="播放", width=6, command=lambda: owner.toggle_one(self))
        self.play.grid(row=0, column=2)
        self.metric_button = ttk.Button(header, text="切换指标", command=self.cycle_metric)
        self.metric_button.grid(row=0, column=3, padx=(4, 0))

        records = ttk.Frame(self)
        records.grid(row=1, column=0, rowspan=2, sticky="nsew")
        records.rowconfigure(0, weight=1)
        records.columnconfigure(0, weight=1)
        columns = ("attempt", "id", "result", "corners")
        self.table = ttk.Treeview(records, columns=columns, show="headings", height=3, selectmode="browse")
        for col, title in zip(columns, ("拍次", "视点", "采图", "角点")):
            self.table.heading(col, text=title)
            self.table.column(col, width=46, minwidth=35, anchor="center")
        scroll = ttk.Scrollbar(records, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        self.table.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        self.table.tag_configure("failed", foreground="#a23824")
        for i, row in enumerate(self.rows):
            ok = row["success"].lower() == "true"
            values = (row["attempt"], row["view_id"], "成功" if ok else "失败", row.get("corners") or "0")
            self.table.insert("", "end", iid=str(i), values=values, tags=() if ok else ("failed",))
        self.table.bind("<<TreeviewSelect>>", self._select_record)

        ttk.Label(self, text="腕部相机 · 标定板图像").grid(row=1, column=1, sticky="w", padx=5)
        ttk.Label(self, text="机器人三维视图").grid(row=1, column=2, sticky="w", padx=5)
        self.camera = tk.Canvas(self, width=130, height=85, bg="#19242d", highlightthickness=0)
        self.camera.grid(row=2, column=1, sticky="nsew", padx=(5, 0))
        self.camera.bind("<Configure>", self.draw_image)
        self.orbit = OrbitPanel(self, compact=True)
        self.orbit.grid(row=2, column=2, sticky="nsew", padx=5)
        self.chart = tk.Canvas(self, width=200, height=85, bg="#ffffff", highlightthickness=0)
        self.chart.grid(row=1, column=3, rowspan=2, sticky="nsew")
        self.chart.bind("<Configure>", self.draw_curve)
        self.detail = tk.StringVar(self)
        self.values = tk.StringVar(self)
        ttk.Label(self, textvariable=self.detail).grid(row=3, column=0, columnspan=4, sticky="w", pady=(2, 0))
        ttk.Label(self, textvariable=self.values).grid(row=4, column=0, columnspan=4, sticky="w")

    def _select_record(self, _event):
        selected = self.table.selection()
        if selected and int(selected[0]) != self.index:
            self.owner.seek(self, int(selected[0]))

    def show(self, index):
        self.index = index
        row = self.rows[index]
        attempt = row["attempt"]
        view_id = row["view_id"]
        iid = str(index)
        if self.table.selection() != (iid,):
            self.table.selection_set(iid)
        self.table.focus(iid)
        self.table.see(iid)
        self.step.set(f"成功 {self.successes} · 失败 {len(self.rows) - self.successes}     "
                      f"第 {attempt} / {self.attempts[-1]} 拍")
        status = "采图成功" if row["success"].lower() == "true" else "采图失败"
        fit = {"True": "已更新标定", "False": "未更新标定"}.get(row.get("fit_updated"), "")
        reason = row.get("reason", "")
        details = [f"视点 {view_id}", status, fit, FAILURE_NAMES.get(reason, reason)]
        gain = _number(row.get("predicted_gain"))
        reduction = _number(row.get("heldout_reduction_px"))
        if gain is not None:
            details.append(f"预测增益 {gain:.3g}")
        planning = _number(row.get("planning_ms"))
        if planning is not None:
            details.append(f"选点 {planning:.1f} ms")
        dvqf_score = _number(row.get("dvqf_score"))
        if dvqf_score is not None:
            details.append(f"DVQF 评分 {dvqf_score:.4g}")
        if reduction is not None:
            details.append(f"留出 RMSE 降幅 {reduction:+.3f} px")
        self.detail.set("  ·  ".join(filter(None, details)))
        t, r, h = (_formatted(self.series[k][index]) for k in METRICS.values())
        values = [f"平移 {t} mm", f"旋转 {r} °", f"留出 RMSE {h} px"]
        if index == len(self.rows) - 1:
            scale = _number(self.summary.get("depth_scale"))
            rmse = _number(self.summary.get("registration_rmse_m"))
            if scale is not None:
                values.append(f"深度倍率 {scale:.5f}")
            if rmse is not None:
                values.append(f"配准 RMSE {1000 * rmse:.3f} mm")
        self.values.set("     ".join(values))
        try:
            with Image.open(self.folder / "images" / f"view_{int(view_id):03d}.png") as source:
                self.source_image = source.convert("RGB")
        except (OSError, ValueError):
            self.source_image = None
        self.draw_image()
        self.draw_curve()
        self.orbit.set_q(self.poses.get(view_id))

    def draw_image(self, _event=None):
        canvas = self.camera
        w, h = canvas.winfo_width(), canvas.winfo_height()
        if min(w, h) < 4:
            return
        canvas.delete("all")
        self.photo = None
        if self.source_image is None:
            canvas.create_text(w / 2, h / 2, text="此拍无 RGB 图像", fill="white")
            return
        source = self.source_image
        ratio = min(w / source.width, h / source.height)
        size = (max(1, round(source.width * ratio)), max(1, round(source.height * ratio)))
        self.photo = ImageTk.PhotoImage(source.resize(size, Image.Resampling.BILINEAR), master=canvas)
        canvas.create_image(w / 2, h / 2, image=self.photo)

    def cycle_metric(self):
        labels = tuple(METRICS)
        next_index = (labels.index(self.metric.get()) + 1) % len(labels)
        self.metric.set(labels[next_index])
        self.owner.sync_metric_selector()
        self.draw_curve()

    def draw_curve(self, _event=None):
        canvas = self.chart
        w, h = canvas.winfo_width(), canvas.winfo_height()
        if self.index < 0 or w < 100 or h < 54:
            return
        canvas.delete("all")
        left, right, top, bottom = 39, w - 12, 22, h - 23
        metric = self.metric.get()
        key = METRICS[metric]
        values = self.series[key]
        limit = self.owner.ylims[key]
        end = self.owner.xmax

        def x(step):
            return left + (step - 1) / max(1, end - 1) * (right - left)

        def y(value):
            return bottom - value / limit * (bottom - top)

        canvas.create_text(5, 2, anchor="nw", text=metric, fill="#354756")
        for fraction in (0, 0.5, 1):
            ordinate = y(fraction * limit)
            canvas.create_line(left, ordinate, right, ordinate, fill="#dce3e7")
            canvas.create_text(left - 4, ordinate, anchor="e", text=f"{fraction * limit:.3g}", fill="#586671")
        for step in sorted({1, (end + 1) // 2, end}):
            canvas.create_text(x(step), bottom + 2, anchor="n", text=str(step), fill="#586671")
        if w >= 260:
            canvas.create_text(right, 2, anchor="ne", text="横轴：采图拍次", fill="#586671")
        cursor = x(self.attempts[self.index])
        canvas.create_line(cursor, top, cursor, bottom, dash=(3, 3), fill=self.color)
        previous = None
        has_data = False
        for i in range(self.index + 1):
            value = values[i]
            if value is None:
                previous = None
                continue
            has_data = True
            point = (x(self.attempts[i]), y(value))
            if previous:
                canvas.create_line(*previous, *point, fill=self.color, width=2, tags="trace")
            if previous is None or i == self.index:
                px, py = point
                canvas.create_oval(px - 2, py - 2, px + 2, py + 2, fill=self.color, outline="", tags="trace")
            previous = point
        if not has_data:
            canvas.create_text((left + right) / 2, (top + bottom) / 2,
                               text="截至此拍暂无该项误差", fill="#687988")


class PlaybackView(ttk.Frame):
    """Present a trial directory or one historical method run. All timers belong to this view."""
    interval_ms = 650

    def __init__(self, parent, method_labels=None):
        super().__init__(parent)
        self.method_labels = method_labels or METHOD_NAMES
        self.index = {}
        self.methods = []
        self.panels = []
        self.group_job = None
        self.jobs = {}
        self.ylims = {}
        self.xmax = 1
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        toolbar = ttk.Frame(self)
        toolbar.grid(row=0, column=0, sticky="ew", pady=(1, 4))
        self.history_groups = ttk.Frame(toolbar)
        ttk.Label(self.history_groups, text="历史数据组").pack(side="left")
        self.round_box = ttk.Combobox(self.history_groups, state="readonly", width=8)
        self.round_box.pack(side="left", padx=(4, 12))
        self.round_box.bind("<<ComboboxSelected>>", self._round_changed)
        self.metric = tk.StringVar(self, value=next(iter(METRICS)))
        self.panel_metrics = [tk.StringVar(self, value=self.metric.get()) for _ in range(4)]
        self.metric_label = ttk.Label(toolbar, text="统一切换指标")
        self.metric_label.pack(side="left")
        metric_box = ttk.Combobox(toolbar, state="readonly", textvariable=self.metric, width=19, values=list(METRICS))
        metric_box.pack(side="left", padx=(4, 12))
        metric_box.bind("<<ComboboxSelected>>", self._set_all_metrics)
        self.group_controls = ttk.Frame(toolbar)
        self.together = ttk.Button(self.group_controls, text="一起播放", command=self.play_together)
        self.together.pack(side="left")
        self.pause_together = ttk.Button(self.group_controls, text="一起暂停", command=self.stop)
        self.pause_together.pack(side="left", padx=(4, 0))
        self.orbit_hint = ttk.Label(toolbar, text="拖动三维图环绕 · 滚轮缩放 · 双击复位")
        self.viewport = tk.Canvas(self, width=1, height=1, highlightthickness=0)
        self.scroll = ttk.Scrollbar(self, orient="vertical", command=self.viewport.yview)
        self.viewport.configure(yscrollcommand=self.scroll.set)
        self.panel_stack = ttk.Frame(self.viewport)
        self.panel_stack.columnconfigure(0, weight=1)
        self.panel_window = self.viewport.create_window(0, 0, anchor="nw", window=self.panel_stack)
        self.viewport.bind("<Configure>", self._size_panels)
        self.panel_stack.bind("<Configure>", self._size_panels)
        self.empty = ttk.Label(self, text="完成实验后可逐拍查看采图记录、标定板图像、机器人姿态和精度曲线。",
                               anchor="center")
        self.empty.grid(row=1, column=0, sticky="nsew")

    def _size_panels(self, _event=None):
        if not self.panels:
            return
        width = self.viewport.winfo_width()
        height = self.viewport.winfo_height()
        content_height = max(height, self.panel_stack.winfo_reqheight())
        self.viewport.itemconfigure(self.panel_window, width=width, height=content_height)
        self.viewport.configure(scrollregion=(0, 0, width, content_height))
        if content_height > height:
            self.scroll.grid(row=1, column=1, sticky="ns")
        else:
            self.scroll.grid_remove()

    def load(self, trial, methods=None):
        index = _run_index(Path(trial))
        if not index:
            raise ValueError(f"没有已完成的采图记录：{trial}")
        methods = list(methods) if methods is not None else list(next(iter(index.values())))
        if not 1 <= len(methods) <= 4 or any(m not in folders for folders in index.values() for m in methods):
            raise ValueError("所选方法的采图记录不完整。")
        self.clear()
        self.index, self.methods = index, methods
        self.round_box.configure(values=[f"第 {i} 组" for i in range(1, len(index) + 1)])
        self.round_box.current(0)
        if len(index) > 1:
            self.history_groups.pack(side="left", before=self.metric_label)
        self._round_changed()

    def _round_changed(self, _event=None):
        self._remove_panels()
        self.empty.grid_remove()
        self.viewport.grid(row=1, column=0, sticky="nsew")
        selected = list(self.index)[self.round_box.current()]
        for i, method in enumerate(self.methods):
            panel = _RunPanel(self, method, self.index[selected][method],
                              ("主方法", "副方法", "第三方法", "第四方法")[i],
                              ("#176887", "#ae5128", "#367246", "#72428a")[i], self.panel_metrics[i])
            self.panels.append(panel)
            self.panel_stack.rowconfigure(i, weight=1, uniform="runs")
            panel.grid(row=i, column=0, sticky="nsew", pady=(0, 3))
        self.xmax = max(p.attempts[-1] for p in self.panels)
        for key in METRICS.values():
            values = (v for panel in self.panels for v in panel.series[key] if v is not None)
            self.ylims[key] = max(values, default=0) * 1.05 or 1
        self.sync_metric_selector()
        for panel in self.panels:
            panel.show(len(panel.rows) - 1)
        self._size_panels()
        if len(self.panels) > 1:
            self.group_controls.pack(side="right")
            self._refresh_group_buttons()
        self.orbit_hint.pack(side="left")

    def sync_metric_selector(self):
        labels = {panel.metric.get() for panel in self.panels}
        self.metric.set(labels.pop() if len(labels) == 1 else "各栏分别显示")

    def _set_all_metrics(self, _event=None):
        for selection in self.panel_metrics:
            selection.set(self.metric.get())
        for panel in self.panels:
            panel.draw_curve()

    def _remove_panels(self):
        self.stop()
        for i, panel in enumerate(self.panels):
            panel.destroy()
            self.panel_stack.rowconfigure(i, weight=0, uniform="")
        self.panels.clear()
        self.viewport.yview_moveto(0)
        self.viewport.grid_remove()
        self.scroll.grid_remove()
        self.group_controls.pack_forget()
        self.orbit_hint.pack_forget()

    def clear(self):
        self._remove_panels()
        self.index.clear()
        self.methods.clear()
        self.history_groups.pack_forget()
        self.round_box.set("")
        self.round_box.configure(values=())
        self.empty.grid()

    def stop(self):
        if self.group_job is not None:
            self.after_cancel(self.group_job)
            self.group_job = None
        for job in self.jobs.values():
            self.after_cancel(job)
        self.jobs.clear()
        self._refresh_group_buttons()
        for panel in self.panels:
            panel.play.configure(text="播放")

    def destroy(self):
        self.stop()
        super().destroy()

    def _pause_one(self, panel):
        job = self.jobs.pop(panel, None)
        if job is not None:
            self.after_cancel(job)
        panel.play.configure(text="播放")
        self._refresh_group_buttons()

    def seek(self, panel, index):
        if self.group_job is not None:
            self.stop()
            self._show_together(index)
        else:
            self._pause_one(panel)
            panel.show(index)

    def toggle_one(self, panel):
        if self.group_job is not None:
            self.stop()
            for other in self.panels:
                if other is not panel:
                    self._schedule_one(other)
        elif panel in self.jobs:
            self._pause_one(panel)
        else:
            if panel.index == len(panel.rows) - 1:
                panel.show(0)
            self._schedule_one(panel)

    def _schedule_one(self, panel):
        if panel.index + 1 < len(panel.rows):
            panel.play.configure(text="暂停")
            self.jobs[panel] = self.after(self.interval_ms, lambda: self._advance_one(panel))
        else:
            panel.play.configure(text="播放")
        self._refresh_group_buttons()

    def _advance_one(self, panel):
        self.jobs.pop(panel, None)
        panel.show(panel.index + 1)
        self._schedule_one(panel)

    def _refresh_group_buttons(self):
        self.together.state(["disabled" if self.group_job is not None else "!disabled"])
        playing = self.group_job is not None or bool(self.jobs)
        self.pause_together.state(["!disabled" if playing else "disabled"])

    def play_together(self):
        if len(self.panels) < 2 or self.group_job is not None:
            return
        self.stop()
        at_end = all(p.index == len(p.rows) - 1 for p in self.panels)
        begin = 0 if at_end else min(p.index for p in self.panels)
        self._play_together(begin)

    def _show_together(self, index):
        for panel in self.panels:
            panel.show(min(index, len(panel.rows) - 1))

    def _play_together(self, index):
        self.group_job = None
        self._show_together(index)
        if all(p.index == len(p.rows) - 1 for p in self.panels):
            self.stop()
            return
        for panel in self.panels:
            panel.play.configure(text="暂停")
        self.group_job = self.after(self.interval_ms, lambda: self._play_together(index + 1))
        self._refresh_group_buttons()
