"""Voice2txt - 離線麥克風語音轉文字 (Windows)
使用 faster-whisper 於本機辨識，不需連網（首次需下載模型一次，之後完全離線）。
"""
import json
import traceback
import os
import queue
import sys
import threading
import time
import subprocess
import tkinter as tk
import urllib.request
from datetime import datetime
from tkinter import filedialog, messagebox, ttk

import numpy as np

VERSION = "dev"
REPO = "rboneone-png/Voice2txt"
BASE_DIR = os.path.dirname(os.path.abspath(sys.argv[0] if getattr(sys, "frozen", False) else __file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
OUT_DIR = os.path.join(BASE_DIR, "transcripts")
LOG_PATH = os.path.join(BASE_DIR, "voice2txt.log")
SAMPLE_RATE = 16000
BLOCK = 480  # 30ms
MODELS = ["tiny", "base", "small", "medium"]
LANGS = {"自動偵測": None, "中文": "zh", "English": "en", "日本語": "ja"}


def log(msg):
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(f"{datetime.now():%H:%M:%S} {msg}\n")
    except Exception:
        pass


def make_feeder(q, rate):
    """把任意取樣率的單聲道音訊轉成 16k，切成 BLOCK 大小放進 q。"""
    state = {"buf": np.zeros(0, dtype=np.float32)}

    def feed(x):
      try:
        x = np.asarray(x, dtype=np.float32)
        if rate != SAMPLE_RATE:
            n = max(1, int(len(x) * SAMPLE_RATE / rate))
            x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
        b = np.concatenate([state["buf"], x])
        while len(b) >= BLOCK:
            q.put(b[:BLOCK].copy())
            b = b[BLOCK:]
        state["buf"] = b
      except Exception as e:  # PortAudio callback 內的例外會被吞掉，改記錄
        log(f"feed error: {e!r}")
    return feed


def _devices(p, pa):
    for i in range(p.get_device_count()):
        yield p.get_device_info_by_index(i)


def list_mics():
    """列出可用麥克風 (index, 名稱)；偏好 WASAPI 以避免重複項目。"""
    import pyaudiowpatch as pa
    p = pa.PyAudio()
    try:
        devs = list(_devices(p, pa))
        for d in devs:
            log(f"device #{d['index']} {d['name']!r} api={d['hostApi']} in={d['maxInputChannels']} "
                f"rate={d['defaultSampleRate']} loopback={d.get('isLoopbackDevice')}")
        ins = [d for d in devs if d["maxInputChannels"] > 0 and not d.get("isLoopbackDevice")]
        try:
            wasapi = p.get_host_api_info_by_type(pa.paWASAPI)["index"]
            w = [d for d in ins if d["hostApi"] == wasapi]
            ins = w or ins
        except Exception:
            pass
        return [(d["index"], d["name"]) for d in ins]
    finally:
        p.terminate()


def _open_any(p, pa, devs, q, label):
    """依序嘗試裝置/聲道/格式/緩衝組合，回傳 close()。每次失敗都記錄。"""
    last = None
    for dev in devs:
        rate = int(dev["defaultSampleRate"])
        mx = int(dev["maxInputChannels"])
        feed = make_feeder(q, rate)
        for ch in dict.fromkeys([mx, min(2, mx), 1]):
            for f, name in ((pa.paInt16, "int16"), (pa.paFloat32, "float32")):
                for fpb in (int(rate * 0.03), 0):
                    cnt = {"n": 0}

                    def cb(data, frames, t, status, f=f, ch=ch, cnt=cnt):
                        try:
                            cnt["n"] += 1
                            if cnt["n"] in (1, 100):
                                log(f"{label} callback #{cnt['n']} bytes={len(data)} frames={frames}")
                            if f == pa.paInt16:
                                x = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
                            else:
                                x = np.frombuffer(data, dtype=np.float32)
                            feed(x.reshape(-1, ch).mean(axis=1))
                        except Exception:
                            log(traceback.format_exc())
                        return (None, pa.paContinue)

                    try:
                        kw = dict(format=f, channels=ch, rate=rate, input=True,
                                  input_device_index=dev["index"], stream_callback=cb)
                        if fpb:
                            kw["frames_per_buffer"] = fpb
                        stream = p.open(**kw)
                        log(f"{label}: opened {dev['name']!r} {name} ch={ch} rate={rate} fpb={fpb or 'default'}")

                        def close(stream=stream):
                            stream.stop_stream(); stream.close(); p.terminate()
                        close.device = dev["name"]
                        return close
                    except Exception as e:
                        last = e
                        log(f"{label}: open failed {dev['name']!r} {name} ch={ch} fpb={fpb or 'default'}: {e!r}")
    p.terminate()
    raise last or RuntimeError("找不到可用的音訊裝置")


def open_mic(q, idx):
    import pyaudiowpatch as pa
    p = pa.PyAudio()
    dev = p.get_device_info_by_index(idx) if idx is not None else p.get_default_input_device_info()
    return _open_any(p, pa, [dev], q, "mic")


def _open_loopback_pa(q):
    import pyaudiowpatch as pa
    p = pa.PyAudio()
    devs = []
    try:
        devs.append(p.get_default_wasapi_loopback())
    except Exception:
        log(traceback.format_exc())
    for d in p.get_loopback_device_info_generator():
        if not any(d["index"] == x["index"] for x in devs):
            devs.append(d)
    log("loopback candidates: " + "; ".join(f"#{d['index']} {d['name']!r}" for d in devs))
    return _open_any(p, pa, devs, q, "loopback")


def _open_loopback_sc(q):
    """備援：用 soundcard 套件（直接呼叫 WASAPI，由 Windows 轉成 16k 單聲道）。"""
    stop, ready, err, info = threading.Event(), threading.Event(), [], {}

    def run():
        try:
            import soundcard as sc
            spk = sc.default_speaker()
            mic = sc.get_microphone(id=str(spk.name), include_loopback=True)
            info["name"] = spk.name
            log(f"soundcard: speaker={spk.name!r}")
            with mic.recorder(samplerate=SAMPLE_RATE, channels=1, blocksize=BLOCK) as rec:
                log("soundcard: recording")
                ready.set()
                while not stop.is_set():
                    data = rec.record(numframes=BLOCK)
                    if stop.is_set():
                        break
                    q.put(np.asarray(data, dtype=np.float32).reshape(len(data), -1)[:, 0].copy())
        except Exception:
            err.append(traceback.format_exc())
            log("soundcard error: " + err[-1])
        finally:
            ready.set()

    threading.Thread(target=run, daemon=True).start()
    ready.wait(15)
    if err or "name" not in info:
        stop.set()
        raise RuntimeError("soundcard 擷取失敗：" + (err[-1].strip().splitlines()[-1] if err else "逾時"))

    def close():
        stop.set()
    close.device = info["name"] + "（soundcard）"
    return close


def _open_stereo_mix(q):
    """最後備援：使用「立體聲混音」輸入裝置（若有啟用）。"""
    import pyaudiowpatch as pa
    p = pa.PyAudio()
    keys = ("立體聲混音", "立体声混音", "stereo mix", "what u hear", "wave out mix")
    devs = [d for d in _devices(p, pa) if d["maxInputChannels"] > 0 and any(k in d["name"].lower() for k in keys)]
    wasapi = None
    try:
        wasapi = p.get_host_api_info_by_type(pa.paWASAPI)["index"]
    except Exception:
        pass
    devs.sort(key=lambda d: d["hostApi"] != wasapi)
    if not devs:
        p.terminate()
        raise RuntimeError("找不到立體聲混音裝置")
    log("stereo mix candidates: " + "; ".join(f"#{d['index']} {d['name']!r}" for d in devs))
    return _open_any(p, pa, devs, q, "stereomix")


def open_loopback(q):
    """擷取系統播放的聲音。先用 PyAudioWPatch，失敗再用 soundcard。"""
    try:
        return _open_loopback_pa(q)
    except Exception as e1:
        log(f"PyAudioWPatch loopback failed: {e1!r}; trying soundcard")
        try:
            return _open_loopback_sc(q)
        except Exception as e2:
            log(f"soundcard failed: {e2!r}; trying Stereo Mix")
            try:
                return _open_stereo_mix(q)
            except Exception as e3:
                raise RuntimeError(f"系統音訊擷取失敗。\nPyAudioWPatch：{e1}\nsoundcard：{e2}\n立體聲混音：{e3}")


class App:
    def __init__(self, root):
        self.root = root
        root.title(f"Voice2txt 語音轉文字 {VERSION}")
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

        ttk.Label(top, text="來源").grid(row=2, column=0)
        self.src_var = tk.StringVar(value="麥克風")
        src_cb = ttk.Combobox(top, textvariable=self.src_var, values=["麥克風", "系統音訊(YouTube等)"], width=18, state="readonly")
        src_cb.grid(row=2, column=1, columnspan=2, sticky="w", padx=4)
        src_cb.bind("<<ComboboxSelected>>", lambda e: self.mic_cb.config(state="disabled" if self.src_var.get().startswith("系統") else "readonly"))
        ttk.Label(top, text="麥克風").grid(row=1, column=0, pady=6)
        self.devs = list_mics()
        self.dev_var = tk.StringVar(value=self.devs[0][1] if self.devs else "")
        self.mic_cb = ttk.Combobox(top, textvariable=self.dev_var, values=[n for _, n in self.devs], width=50, state="readonly")
        self.mic_cb.grid(row=1, column=1, columnspan=4, sticky="w", padx=4)

        bar = ttk.Frame(root, padding=(8, 0))
        bar.pack(fill="x")
        self.btn = ttk.Button(bar, text="● 開始錄音", command=self.toggle)
        self.btn.pack(side="left")
        ttk.Button(bar, text="另存新檔", command=self.save_as).pack(side="left", padx=6)
        ttk.Button(bar, text="檢查更新", command=self.check_update).pack(side="left", padx=6)
        ttk.Button(bar, text="清除", command=lambda: self.text.delete("1.0", "end")).pack(side="left")
        self.status = tk.StringVar(value="就緒")
        ttk.Label(bar, textvariable=self.status).pack(side="right")

        lv = ttk.Frame(root, padding=(8, 4))
        lv.pack(fill="x")
        ttk.Label(lv, text="音量").pack(side="left")
        self.level = ttk.Progressbar(lv, maximum=100, length=300)
        self.level.pack(side="left", padx=6)
        self.info = tk.StringVar(value="")
        ttk.Label(lv, textvariable=self.info).pack(side="left")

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

    # ---------- 更新 ----------
    def check_update(self):
        if not getattr(sys, "frozen", False):
            messagebox.showinfo("更新", "原始碼模式請用 git pull 更新。")
            return
        self.status.set("檢查更新中…")
        threading.Thread(target=self._update_worker, daemon=True).start()

    def _update_worker(self):
        try:
            req = urllib.request.Request(f"https://api.github.com/repos/{REPO}/releases/latest", headers={"User-Agent": "Voice2txt"})
            rel = json.load(urllib.request.urlopen(req, timeout=15))
            tag = rel["tag_name"].lstrip("v")
            if tag == VERSION.lstrip("v"):
                self.root.after(0, lambda: (self.status.set("已是最新版"), messagebox.showinfo("更新", f"目前 {VERSION} 已是最新版。")))
                return
            asset = next((a for a in rel["assets"] if a["name"] == "Voice2txt.exe"), None)
            if not asset:
                raise RuntimeError("最新版沒有 Voice2txt.exe")
            ok = []
            self.root.after(0, lambda: ok.append(messagebox.askyesno("更新", f"發現新版 {tag}（目前 {VERSION}），下載並更新？（{asset['size']//1048576} MB）")))
            while not ok:
                time.sleep(0.1)
            if not ok[0]:
                self.root.after(0, lambda: self.status.set("已取消更新"))
                return
            exe = sys.executable
            new = exe + ".new"
            urllib.request.urlretrieve(asset["browser_download_url"], new)
            bat = os.path.join(BASE_DIR, "update.bat")
            with open(bat, "w", encoding="utf-8") as f:
                f.write(f'@echo off\r\ntimeout /t 2 /nobreak >nul\r\nmove /y "{new}" "{exe}"\r\nstart "" "{exe}"\r\ndel "%~f0"\r\n')
            subprocess.Popen(["cmd", "/c", bat], creationflags=0x08000000)
            self.root.after(0, self.on_close)
        except Exception as e:
            log(traceback.format_exc())
            self.root.after(0, lambda: (self.status.set("更新失敗"), messagebox.showerror("更新失敗", f"{e}\n（更新需要連網）")))

    # ---------- 背景工作 ----------
    def load_model(self, name):
        from faster_whisper import WhisperModel
        if self.model_name != name:
            local = os.path.join(MODEL_DIR, name)
            if not os.path.exists(os.path.join(local, "model.bin")):
                from huggingface_hub import snapshot_download
                snapshot_download(f"Systran/faster-whisper-{name}", local_dir=local)
            self.model = WhisperModel(local, device="cpu", compute_type="int8")
            self.model_name = name

    def worker(self):
        try:
            self.load_model(self.model_var.get())
        except Exception as e:
            log(traceback.format_exc())
            self.root.after(0, lambda: (messagebox.showerror("模型載入失敗", f"{e}\n\n首次使用請連網下載模型，或把模型放到 models 資料夾。"), self.stop()))
            return
        idx = next((i for i, n in self.devs if n == self.dev_var.get()), None)
        lang = LANGS[self.lang_var.get()]
        prompt = "以下是繁體中文的句子。" if (lang in (None, "zh") and self.trad_var.get()) else None
        self.root.after(0, lambda: self.status.set("聆聽中…"))

        buf, speech, silence = [], False, 0
        pre = []  # 語音前保留少量音訊
        loop = self.src_var.get().startswith("系統")
        last = time.time()
        floor, nblk, t0, peak = None, 0, time.time(), 0.0
        log(f"start {VERSION} source={self.src_var.get()} lang={lang}")
        try:
            import pyaudiowpatch as _pa
            log(f"pyaudiowpatch {getattr(_pa, '__version__', '?')}")
        except Exception:
            pass

        def flush():
            nonlocal buf, speech, silence
            audio = np.concatenate(buf)
            buf, speech, silence = [], False, 0
            log(f"segment {len(audio)/SAMPLE_RATE:.1f}s")
            if len(audio) > SAMPLE_RATE * 0.4:
                self.transcribe(audio, lang, prompt)

        try:
            if loop:
                close = open_loopback(self.audio_q)
            else:
                close = open_mic(self.audio_q, idx)
            self.root.after(0, lambda n=close.device: self.status.set(f"擷取：{n}"))
            try:
                while self.running:
                    try:
                        blk = self.audio_q.get(timeout=0.2)
                        last = time.time()
                    except queue.Empty:
                        if nblk == 0 and time.time() - t0 > 3:
                            self.root.after(0, lambda: self.status.set("⚠ 3 秒內沒收到任何音訊資料（見 voice2txt.log）"))
                        # 系統音訊靜音時不會有資料，逾時也要斷句
                        if speech and time.time() - last > 0.8:
                            flush()
                        continue
                    rms = float(np.sqrt(np.mean(blk ** 2)))
                    # 自動適應環境噪音：噪音底 = 近期最小音量
                    floor = rms if floor is None else (min(floor, rms) if rms < floor else floor * 1.0002)
                    thr = min(max(0.003, floor * 3), 0.02)
                    loud = rms > thr
                    nblk += 1
                    peak = max(peak, rms)
                    if nblk % 5 == 0:
                        lvl = min(100, int(rms / 0.1 * 100))
                        self.root.after(0, lambda v=lvl, t=thr, nblk=nblk, peak=peak: (self.level.config(value=v), self.info.set(f"門檻 {t:.3f} 區塊 {nblk} 最大 {peak:.3f}")))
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
                        if silence > 27 or len(buf) * BLOCK / SAMPLE_RATE > (10 if loop else 25):
                            flush()
            finally:
                close()
        except Exception as e:
            log(traceback.format_exc())
            self.root.after(0, lambda: (messagebox.showerror("音訊錯誤", str(e)), self.stop()))

    def transcribe(self, audio, lang, prompt):
        peak = float(np.max(np.abs(audio))) or 1e-3
        audio = np.clip(audio * min(0.6 / peak, 30.0), -1, 1).astype(np.float32)  # 放大過小的聲音
        segs, _ = self.model.transcribe(audio, language=lang, initial_prompt=prompt, vad_filter=False, beam_size=1)
        text = "".join(s.text for s in segs).strip()
        log(f"result: {text!r}")
        if text:
            line = f"[{time.strftime('%H:%M:%S')}] {text}"
            with open(self.out_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
            self.root.after(0, lambda: (self.text.insert("end", line + "\n"), self.text.see("end")))


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
