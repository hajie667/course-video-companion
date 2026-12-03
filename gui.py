"""Desktop entry point for the traditional video analysis demo."""
import io
import json
import os
from pathlib import Path
import queue
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from contextlib import redirect_stdout


def bundle_root():
    return Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))


class QueueWriter(io.TextIOBase):
    def __init__(self, messages):
        self.messages = messages

    def write(self, text):
        if text.strip():
            self.messages.put(("log", text.strip()))
        return len(text)

    def flush(self):
        return None


class App:
    def __init__(self, root):
        self.root = root
        self.root.title("视频关键帧与字幕提取 Demo")
        self.root.geometry("760x560")
        self.root.minsize(680, 480)
        self.messages = queue.Queue()
        self.running = False

        self.video = tk.StringVar()
        self.template = tk.StringVar(value="animation")
        self.output = tk.StringVar(value=str(Path.home() / "VideoKeyframeDemo"))
        self.start = tk.StringVar(value="0")
        self.duration = tk.StringVar(value="")
        self.full = tk.BooleanVar(value=True)
        self.skip_ocr = tk.BooleanVar(value=False)

        self.build_ui()
        self.root.after(100, self.poll_messages)

    def build_ui(self):
        outer = ttk.Frame(self.root, padding=18)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text="视频关键帧与字幕提取", font=("Microsoft YaHei UI", 16, "bold")).pack(anchor="w")
        ttk.Label(outer, text="选择视频后开始分析，结果会保存为 HTML 报告、关键帧图片和 SRT 字幕。",
                  foreground="#526b7a").pack(anchor="w", pady=(4, 16))

        form = ttk.Frame(outer)
        form.pack(fill="x")
        form.columnconfigure(1, weight=1)
        self.row_file(form, 0, "视频文件", self.video, self.choose_video, "选择视频")
        self.row_file(form, 1, "输出目录", self.output, self.choose_output, "选择目录")
        ttk.Label(form, text="处理模板").grid(row=2, column=0, sticky="w", pady=7)
        ttk.Combobox(form, textvariable=self.template, values=("animation", "ppt", "classroom"), state="readonly", width=18).grid(
            row=2, column=1, sticky="w", pady=7)
        ttk.Label(form, text="起始时间（秒）").grid(row=3, column=0, sticky="w", pady=7)
        ttk.Entry(form, textvariable=self.start, width=20).grid(row=3, column=1, sticky="w", pady=7)
        ttk.Label(form, text="处理时长（秒）").grid(row=4, column=0, sticky="w", pady=7)
        ttk.Entry(form, textvariable=self.duration, width=20).grid(row=4, column=1, sticky="w", pady=7)

        options = ttk.Frame(outer)
        options.pack(fill="x", pady=(8, 4))
        ttk.Checkbutton(options, text="处理完整视频（忽略起始时间和处理时长）", variable=self.full,
                        command=self.toggle_range).pack(side="left")
        ttk.Checkbutton(options, text="跳过字幕和语音转写", variable=self.skip_ocr).pack(side="left", padx=20)

        actions = ttk.Frame(outer)
        actions.pack(fill="x", pady=(12, 10))
        self.start_button = ttk.Button(actions, text="开始分析", command=self.start_analysis)
        self.start_button.pack(side="left")
        ttk.Button(actions, text="打开输出目录", command=self.open_output).pack(side="left", padx=8)
        self.progress = ttk.Progressbar(actions, mode="indeterminate")
        self.progress.pack(side="right", fill="x", expand=True, padx=(18, 0))

        ttk.Label(outer, text="运行日志").pack(anchor="w")
        log_frame = ttk.Frame(outer)
        log_frame.pack(fill="both", expand=True, pady=(5, 0))
        self.log = tk.Text(log_frame, height=14, wrap="word", state="disabled", font=("Consolas", 10))
        scroll = ttk.Scrollbar(log_frame, orient="vertical", command=self.log.yview)
        self.log.configure(yscrollcommand=scroll.set)
        self.log.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.toggle_range()

    def row_file(self, parent, row, label, variable, command, button):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=7)
        ttk.Entry(parent, textvariable=variable).grid(row=row, column=1, sticky="ew", pady=7, padx=(0, 8))
        ttk.Button(parent, text=button, command=command).grid(row=row, column=2, pady=7)

    def toggle_range(self):
        pass

    def choose_video(self):
        path = filedialog.askopenfilename(title="选择视频", filetypes=[
            ("视频文件", "*.mp4 *.mkv *.avi *.mov *.webm *.flv"), ("所有文件", "*.*")])
        if path:
            self.video.set(path)

    def choose_output(self):
        path = filedialog.askdirectory(title="选择输出目录")
        if path:
            self.output.set(path)

    def append_log(self, text):
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def start_analysis(self):
        if self.running:
            return
        video = Path(self.video.get()).expanduser()
        output = Path(self.output.get()).expanduser()
        if not video.is_file():
            messagebox.showerror("无法开始", "请选择存在的视频文件。")
            return
        if not output:
            messagebox.showerror("无法开始", "请选择输出目录。")
            return
        try:
            start = float(self.start.get() or 0)
            duration = float(self.duration.get()) if self.duration.get().strip() else None
            if start < 0 or (duration is not None and duration <= 0):
                raise ValueError
        except ValueError:
            messagebox.showerror("参数错误", "起始时间必须不小于 0，处理时长必须大于 0。")
            return
        self.running = True
        self.start_button.configure(state="disabled")
        self.progress.start(10)
        self.append_log("开始处理：" + str(video))
        threading.Thread(target=self.worker, args=(video, output, start, duration), daemon=True).start()

    def worker(self, video, output, start, duration):
        try:
            import demo
            argv = ["demo.py", "--template", self.template.get(), "--video", str(video),
                    "--config", str(bundle_root() / "configs" / "templates.json"),
                    "--output", str(output)]
            if self.full.get():
                argv.append("--full")
            else:
                argv.extend(["--start", str(start)])
                if duration is not None:
                    argv.extend(["--duration", str(duration)])
            if self.skip_ocr.get():
                argv.append("--skip-ocr")
            old_argv = sys.argv
            sys.argv = argv
            try:
                with redirect_stdout(QueueWriter(self.messages)):
                    demo.main()
            finally:
                sys.argv = old_argv
            self.messages.put(("done", "分析完成"))
        except Exception as exc:
            self.messages.put(("error", f"处理失败：{exc}"))

    def poll_messages(self):
        try:
            while True:
                kind, message = self.messages.get_nowait()
                if kind == "log":
                    self.append_log(message)
                elif kind == "done":
                    self.finish(True, message)
                else:
                    self.finish(False, message)
        except queue.Empty:
            pass
        self.root.after(100, self.poll_messages)

    def finish(self, success, message):
        self.running = False
        self.start_button.configure(state="normal")
        self.progress.stop()
        self.append_log(message)
        if success:
            messagebox.showinfo("完成", "分析完成，结果已保存到输出目录。")
        else:
            messagebox.showerror("处理失败", message)

    def open_output(self):
        path = Path(self.output.get()).expanduser()
        path.mkdir(parents=True, exist_ok=True)
        os.startfile(str(path))


def main():
    root = tk.Tk()
    try:
        root.iconname("VideoKeyframeDemo")
    except tk.TclError:
        pass
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
