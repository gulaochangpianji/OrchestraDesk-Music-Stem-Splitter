"""Local orchestral separation. No media uploads, no network requests."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import argparse
import contextlib
import json
import math
import shutil
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
import soxr

FS = 44100
N = 4096
H = 1024
BLOCK = 512
CONTEXT = 52
INST = "Violin Viola Cello Bass Flute Clarinet Oboe Bassoon Horn Trumpet Trombone Tuba Harp Timpani untunedpercussion".split()
ZH = "小提琴 中提琴 大提琴 低音提琴 长笛 单簧管 双簧管 巴松 圆号 小号 长号 大号 竖琴 定音鼓 无固定音高打击乐".split()
GROUPS = ["strings", "woodwinds", "brass", "percussion"]
GZH = ["弦乐", "木管", "铜管", "竖琴与打击乐"]
WINDOW = np.hanning(N + 1)[:-1].astype("f")


def load_models(folder):
    ort.disable_telemetry_events()
    so = ort.SessionOptions()
    so.intra_op_num_threads = min(4, os.cpu_count() or 1)
    so.inter_op_num_threads = 1
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    models = [
        ort.InferenceSession(
            str(Path(folder) / (name + ".onnx")), so, providers=["CPUExecutionProvider"]
        )
        for name in GROUPS
    ]
    if [o.name for m in models for o in m.get_outputs()] != INST:
        raise ValueError("模型声部顺序不匹配")
    return models


def resampled(f, n):
    rs = (
        None
        if f.samplerate == FS
        else soxr.ResampleStream(f.samplerate, FS, f.channels, dtype="float32")
    )
    while n > 0:
        x = f.read(min(4 * f.samplerate, n), dtype="float32", always_2d=True)
        if not len(x):
            break
        if not np.isfinite(x).all():
            raise ValueError("音频含无效采样值")
        n -= len(x)
        yield x if rs is None else rs.resample_chunk(x, last=n == 0)


def labels(mode):
    if mode == "all":
        return INST + ["Residual"], ZH + ["剩余"]
    if mode == "families":
        return GROUPS + ["Residual"], GZH + ["剩余"]
    return [mode, "Rest"], [ZH[INST.index(mode)], "其余伴奏"]


def separate_block(x, models, mode, gain):
    # Full context on both sides. Frame centers lie on a common hop grid.
    frames = np.lib.stride_tricks.sliding_window_view(x, N, axis=0)[::H]
    spec = np.fft.rfft(frames * WINDOW, axis=-1).astype("complex64", copy=False)
    mag = np.abs(spec[:, :, :1487]).mean(axis=1) * gain
    y = np.stack([o for m in models for o in m.run(None, {"magnitude": mag})], axis=0)
    if not np.isfinite(y).all():
        raise ValueError("模型输出异常")
    # Generalized Wiener masks. Never divide a spectral hole between unrelated instruments.
    spec = spec[CONTEXT - 2 : 2 - CONTEXT]
    y = y[:, CONTEXT - 2 : 2 - CONTEXT] ** 1.15
    den = y.sum(0)
    rem = np.maximum(0.0, 0.045 - den)
    y /= den + rem
    if mode == "families":
        masks = [y[i : i + 4].sum(0) for i in (0, 4, 8, 12)]
    elif mode == "all":
        masks = list(y)
    else:
        masks = [y[INST.index(mode)]]
    n = (len(spec) - 1) * H
    result = []
    for mask in masks:
        w = np.fft.irfft(spec * mask[:, None, :], n=N, axis=-1).astype("f", copy=False)
        w *= WINDOW / 1.5
        out = np.zeros((n + N, x.shape[1]), dtype="f")
        for j in range(4):
            a = w[j::4].transpose(0, 2, 1).reshape(-1, x.shape[1])
            out[j * H : j * H + len(a)] += a
        result.append(out[N // 2 + 2 * H : N // 2 + n - 2 * H])
    center = x[CONTEXT * H + N // 2 : CONTEXT * H + N // 2 + n - 4 * H]
    result.append(center - sum(result))
    return result


def split(
    src, dest, models, mode="all", start=0, seconds=0, progress=print, subtype="PCM_24"
):
    dest = Path(dest)
    if start < 0 or seconds < 0 or not math.isfinite(start + seconds):
        raise ValueError("时间须为非负数")
    keys, names = labels(mode)
    files = [f"{i + 1:02}_{z}_{k}.wav" for i, (k, z) in enumerate(zip(keys, names))]
    with sf.SoundFile(str(src)) as f, contextlib.ExitStack() as stack:
        if f.channels not in (1, 2):
            raise ValueError("仅支持单声道或双声道音频")
        pos = round(start * f.samplerate)
        count = (
            min(f.frames - pos, round(seconds * f.samplerate))
            if seconds
            else f.frames - pos
        )
        if count <= 0:
            raise ValueError("没有可处理的音频，请检查起点与时长")
        if (
            count / f.samplerate * FS * f.channels * (4 if subtype == "FLOAT" else 3)
            > 4294900000
        ):
            raise ValueError("单轨将超过 WAV 容量，请分段处理")
        f.seek(pos)
        dest.mkdir(parents=True, exist_ok=False)
        need = int(
            count
            / f.samplerate
            * FS
            * f.channels
            * (4 if subtype == "FLOAT" else 3)
            * len(keys)
        )
        if shutil.disk_usage(dest).free < need + 8000000:
            raise OSError("磁盘空间不足")
        streams = [
            stack.enter_context(
                sf.SoundFile(
                    str(dest / p),
                    "x",
                    samplerate=FS,
                    channels=f.channels,
                    subtype=subtype,
                    format="WAV",
                )
            )
            for p in files
        ]
        pad = CONTEXT * H + N // 2
        buf = np.zeros((pad, f.channels), dtype="f")
        it = iter(resampled(f, count))
        done = False
        written = 0
        power = np.zeros(len(keys))
        peaks = np.zeros(len(keys))
        clipped = np.zeros(len(keys), int)
        gain = None
        while True:
            while len(buf) < BLOCK * H + 2 * pad and not done:
                part = next(it, None)
                if part is None:
                    done = True
                else:
                    buf = np.concatenate((buf, part))
            n = min(BLOCK * H, len(buf) - pad)
            if n <= 0:
                break
            size = ((n + H - 1) // H) * H + 2 * pad
            xx = buf[:size]
            if len(xx) < size:
                xx = np.pad(xx, ((0, size - len(xx)), (0, 0)))
            if gain is None:
                rms = float(np.sqrt(np.mean(xx[pad : pad + n] ** 2)))
                gain = (
                    float(np.clip(0.04 / max(rms, 1e-8), 0.15, 6.0))
                    if rms > 0.0001
                    else 1.0
                )
            parts = separate_block(xx, models, mode, gain)
            for i, (a, out) in enumerate(zip(parts, streams)):
                a = a[:n]
                out.write(a)
                peaks[i] = max(peaks[i], np.max(abs(a)))
                power[i] += np.sum(a.astype("d") ** 2)
                if subtype != "FLOAT":
                    clipped[i] += int(np.count_nonzero(abs(a) >= 1))
            written += n
            buf = buf[n:]
            progress(min(99, round(100 * written / FS / (count / f.samplerate))))
        if not written:
            raise ValueError("解码后音频为空")
        log = dict(
            source=Path(src).name,
            source_rate=f.samplerate,
            start_s=start,
            source_frames=count,
            frames=written,
            seconds=written / FS,
            sample_rate=FS,
            channels=f.channels,
            format=subtype,
            mode=mode,
            analysis_gain=gain,
            note="SynthSOD X-UMX 估计值。输出文件不代表对应乐器实际出现。剩余轨保留未分配的信号。响度单位为 dBFS，静音以 -240 表示。",
            tracks=[
                dict(
                    file=p,
                    peak=float(peaks[i]),
                    rms_db=round(
                        10 * math.log10(max(1e-24, power[i] / written / f.channels)), 2
                    ),
                    clipped=int(clipped[i]),
                )
                for i, p in enumerate(files)
            ],
        )
    (dest / "report.json").write_text(
        json.dumps(log, ensure_ascii=False, indent=2), encoding="utf8"
    )
    progress(100)
    return log


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--models", default=Path(__file__).resolve().parent / "models")
    p.add_argument("--mode", choices=["all", "families"] + INST, default="all")
    p.add_argument("--start", type=float, default=0)
    p.add_argument("--seconds", type=float, default=0)
    p.add_argument("--float", action="store_true")
    a = p.parse_args()
    split(
        a.input,
        a.output,
        load_models(a.models),
        a.mode,
        a.start,
        a.seconds,
        lambda x: print(f"{x}%", flush=True),
        "FLOAT" if a.float else "PCM_24",
    )
