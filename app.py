"""Voice2txt - 離線麥克風語音轉文字 (Windows)
使用 faster-whisper 於本機辨識，不需連網（首次需下載模型一次，之後完全離線）。
"""
import os
import queue
import sys
import threading
import time
import tkinter as tk
from datetime import datetime
from tkinter import filedialog, messagebox, ttk

import numpy as np
import sounddevice as sd

BASE_DIR = os.path.dirname(os.path.abspath(sys.argv[0] if getattr(sys, "frozen", False) else __file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
OUT_DIR = os.path.join(BASE_DIR, "transcripts")
SAMPLE_RATE = 16000
BLOCK = 480  # 30ms
MODELS = ["tiny", "base", "small", "medium"]
LANGS = {"自動偵測": None, "中文": "zh", "English": "en", "日本語": "ja"}


class App:
    def __init__(self, root):
        self.root = root
        root.title("Voice2txt 語音轉文字")
        root.geometry("640x520")
        self.audio_q = queue.Queue()
        self.seg_q = queue.Queue()
        self.running = False
        self.model = None
        self.model_name = None
        self.out_path = None

        top = ttk.Frame(root, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="模型").grid(row=0, column=0)
        self.model_var = tk.StringVar(value="small")
        ttk.Combobox(top, textvariable=self.model_var, values=MODELS, width=8, state="readonly").grid(row=0, column=1, padx=4)
        ttk.Label(top, text="語言").grid(row=0, column=2)
        self.lang_var = tk.StringVar(value="中文")
        ttk.Combobox(top, textvariable=self.lang_var, values=list(LANGS), width=10, state="readonly").grid(row=0, column=3, padx=4)
        self.trad_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(top, text="繁體輸出", variable=self.trad_var).grid(row=0, column=4, padx=4)

        ttk.Label(top, text="麥克風").grid(row=1, column=0, pady=6)
        self.devs = [(i, d["name"]) for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] > 0]
        self.dev_var = tk.StringVar(value=self.devs[0][1] if self.devs else "")
        ttk.Combobox(top, textvariable=self.dev_var, values=[n for _, n in self.devs], width=50, state="readonly").grid(row=1, column=1, columnspan=4, sticky="w", padx=4)

        bar = ttk.Frame(root, padding=(8, 0))
        bar.pack(fill="x")
        self.btn = ttk.Button(bar, text="● 開始錄音", command=self.toggle)
        self.btn.pack(side="left")
        ttk.Button(bar, text="另存新檔", command=self.save_as).pack(side="left", padx=6)
        ttk.Button(bar, text="清除", command=lambda: self.text.delete("1.0", "end")).pack(side="left")
        self.status = tk.StringVar(value="就緒")
        ttk.Label(bar, textvariable=self.status).pack(side="right")

        self.text = tk.Text(root, wrap="word", font=("Microsoft JhengHei", 12))
        self.text.pack(fill="both", expand=True, padx=8, pady=8)
        root.protocol("WM_DELETE_WINDOW", self.on_close)

    # ---------- 控制 ----------
    def toggle(self):
        if self.running:
            self.stop()
        else:
            self.start()

    def start(self):
        os.makedirs(OUT_DIR, exist_ok=True)
        self.out_path = os.path.join(OUT_DIR, datetime.now().strftime("%Y%m%d_%H%M%S") + ".txt")
        self.running = True
        self.btn.config(text="■ 停止")
        self.status.set("載入模型中…（首次需下載）")
        threading.Thread(target=self.worker, daemon=True).start()

    def stop(self):
        self.running = False
        self.btn.config(text="● 開始錄音")
        self.status.set(f"已停止，檔案：{self.out_path}")

    def on_close(self):
        self.running = False
        self.root.destroy()

    def save_as(self):
        p = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("文字檔", "*.txt")])
        if p:
            with open(p, "w", encoding="utf-8") as f:
                f.write(self.text.get("1.0", "end").strip() + "\n")

    # ---------- 背景工作 ----------
    def load_model(self, name):
        from faster_whisper import WhisperModel
        if self.model_name != name:
            self.model = WhisperModel(name, device="cpu", compute_type="int8", download_root=MODEL_DIR)
            self.model_name = name

    def worker(self):
        try:
            self.load_model(self.model_var.get())
        except Exception as e:
            self.root.after(0, lambda: (messagebox.showerror("模型載入失敗", f"{e}\n\n首次使用請連網下載模型，或把模型放到 models 資料夾。"), self.stop()))
            return
        idx = next((i for i, n in self.devs if n == self.dev_var.get()), None)
        lang = LANGS[self.lang_var.get()]
        prompt = "以下是繁體中文的句子。" if (lang in (None, "zh") and self.trad_var.get()) else None
        self.root.after(0, lambda: self.status.set("聆聽中…"))

        def cb(indata, frames, t, status):
            self.audio_q.put(indata[:, 0].copy())

        buf, speech, silence = [], False, 0
        pre = []  # 語音前保留少量音訊
        try:
            with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, blocksize=BLOCK, dtype="float32", device=idx, callback=cb):
                while self.running:
                    try:
                        blk = self.audio_q.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    loud = float(np.sqrt(np.mean(blk ** 2))) > 0.012
                    if loud:
                        if not speech:
                            buf = pre[-8:]
                            speech = True
                        silence = 0
                    elif speech:
                        silence += 1
                    pre.append(blk)
                    pre = pre[-8:]
                    if speech:
                        buf.append(blk)
                        long_enough = len(buf) * BLOCK / SAMPLE_RATE > 25
                        if silence > 27 or long_enough:  # 約 0.8 秒靜音即斷句
                            audio = np.concatenate(buf)
                            buf, speech, silence = [], False, 0
                            if len(audio) > SAMPLE_RATE * 0.4:
                                self.transcribe(audio, lang, prompt)
        except Exception as e:
            self.root.after(0, lambda: (messagebox.showerror("麥克風錯誤", str(e)), self.stop()))

    def transcribe(self, audio, lang, prompt):
        segs, _ = self.model.transcribe(audio, language=lang, initial_prompt=prompt, vad_filter=True, beam_size=1)
        text = "".join(s.text for s in segs).strip()
        if text:
            line = f"[{time.strftime('%H:%M:%S')}] {text}"
            with open(self.out_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
            self.root.after(0, lambda: (self.text.insert("end", line + "\n"), self.text.see("end")))


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
