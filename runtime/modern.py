"""Stereo BS-RoFormer inference and overlap-add. No torch or network at runtime."""

import contextlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort
import soundfile as sf
from split import FS, resampled

HERE = Path(__file__).resolve().parent
ALL = ["mega", "digital-piano", "bows", "synth", "drums", "percussion", "bass"]
MODES = {
    "score": (
        "电影配乐 · 6 轨",
        ALL,
        ["电子合成", "弦乐", "钢琴与电钢琴", "鼓与打击乐", "低音", "其余与空间声"],
    ),
    "piano": ("钢琴独奏 + 弦乐与混响", ["mega"], ["钢琴独奏", "弦乐与混响及其他"]),
    "synth": ("电子合成 + 其余", ["synth"], ["电子合成", "其余伴奏"]),
    "bows": ("弓弦乐 + 其余", ["bows"], ["弓弦乐", "其余伴奏"]),
    "digital-piano": ("电钢琴 + 其余", ["digital-piano"], ["电钢琴", "其余伴奏"]),
    "rhythm": (
        "鼓与打击乐 + 其余",
        ["drums", "percussion"],
        ["鼓与打击乐", "其余伴奏"],
    ),
    "bass": ("低音 + 其余", ["bass"], ["低音", "其余伴奏"]),
}
TAGS = ["Synth", "Strings", "PianoKeys", "Rhythm", "Bass", "Other"]


def ffmpeg(path):
    exe = (
        HERE / "ffmpeg.exe"
        if os.name == "nt" and (HERE / "ffmpeg.exe").is_file()
        else shutil.which("ffmpeg")
    )
    if not exe:
        raise RuntimeError("未找到本地 FFmpeg 解码器")
    return [
        str(exe),
        "-hide_banner",
        "-nostdin",
        "-protocol_whitelist",
        "file,pipe",
        "-i",
        str(Path(path).resolve()),
    ]


def runff(args):
    return subprocess.run(
        args,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        creationflags=0x08000000 if os.name == "nt" else 0,
    )


def inspect(path):
    try:
        return sf.info(str(path))
    except RuntimeError:
        t = runff(ffmpeg(path)).stderr.decode("utf8", errors="replace")
        d = re.search(r"Duration: (\d+):(\d+):([\d.]+)", t)
        a = re.search(r"Audio: (\w+).*?(\d+) Hz, ([^,]+)", t)
        if not a or not d:
            raise ValueError("找不到可解码的音轨或时长")
        length = int(d[1]) * 3600 + int(d[2]) * 60 + float(d[3])
        return SimpleNamespace(
            frames=round(length * int(a[2])),
            format=a[1].upper(),
            samplerate=int(a[2]),
            channels=1 if a[3] == "mono" else 2,
            duration=length,
        )


@contextlib.contextmanager
def decode(path):
    try:
        sf.info(str(path))
    except RuntimeError:
        meta = inspect(path)
        with tempfile.TemporaryDirectory(prefix="OrchestraDecode-") as temp:
            wav = Path(temp) / "decoded.wav"
            res = runff(
                ffmpeg(path)
                + [
                    "-map",
                    "0:a:0",
                    "-vn",
                    "-sn",
                    "-dn",
                    "-ac",
                    str(meta.channels),
                    "-ar",
                    "44100",
                    "-c:a",
                    "pcm_f32le",
                    "-rf64",
                    "auto",
                    str(wav),
                ]
            )
            if res.returncode:
                raise RuntimeError("无法解码音频。请检查文件与临时磁盘空间。")
            yield wav
    else:
        yield path


class Network:
    def __init__(self, folder, keys):
        ort.disable_telemetry_events()
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        so.enable_cpu_mem_arena = False
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")

        def load(name):
            return ort.InferenceSession(
                str(Path(folder) / "bs" / (name + ".onnx")),
                so,
                providers=["CPUExecutionProvider"],
            )

        self.first = load("bands")
        self.layers = [load("layer%02d" % i) for i in range(24)]
        self.heads = {k: load(k) for k in keys}

    def predict(self, s, notify):
        b = self.first.run(
            None, {"x": np.ascontiguousarray(s).view("f").reshape(len(s), 4100)}
        )[0]
        with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
            for j, m in enumerate(self.layers):
                b = np.ascontiguousarray(b.transpose(1, 0, 2))
                batch = 2 if j % 2 == 0 else 16

                def layer(y):
                    y[:] = m.run(None, {"x": y})[0]

                list(
                    pool.map(layer, [b[k : k + batch] for k in range(0, len(b), batch)])
                )
                if j % 4 == 3:
                    notify((j + 1) / 27)

            def head(k):
                y = self.heads[k].run(None, {"x": b})[0]
                if not np.isfinite(y).all():
                    raise ValueError("网络输出无效")
                return k, y.view(np.complex64).reshape(s.shape)

            masks = dict(pool.map(head, self.heads.keys()))
        return masks


def stft(x, n, h):
    # periodic Hann, centered
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(x, ((n // 2, n // 2), (0, 0)), mode="reflect"), n, axis=0
    )[::h]
    window = np.hanning(n + 1)[:-1].astype("f")
    return np.ascontiguousarray(
        np.fft.rfft(frames * window).astype("complex64", copy=False).transpose(0, 2, 1)
    )


def istft(s, n, h, length):
    window = np.hanning(n + 1)[:-1].astype("f")
    y = np.fft.irfft(s.transpose(0, 2, 1), n=n).astype("f", copy=False) * window
    out = np.zeros((n + h * (len(s) - 1), 2), "f")
    power = np.zeros(len(out), "f")
    for j in range(n // h):
        a = y[j :: n // h].transpose(0, 2, 1).reshape(-1, 2)
        sl = slice(h * j, h * j + len(a))
        out[sl] += a
        power[sl].reshape(-1, n)[:] += window**2
    sl = slice(n // 2, n // 2 + length)
    return out[sl] / np.maximum(power[sl, None], 1e-9)


def blur(x, fs, ts):
    for axis, sigma in [(1, fs), (0, ts)]:
        r = round(sigma * 3)
        w = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2).astype("f")
        w /= w.sum()
        z = np.pad(
            x, ((r, r), (0, 0)) if axis == 0 else ((0, 0), (r, r)), mode="symmetric"
        )
        y = np.zeros_like(x)
        for j, q in enumerate(w):
            y += q * (z[j : j + x.shape[0]] if axis == 0 else z[:, j : j + x.shape[1]])
        x = y
    return x


def power(a):
    return (a.real**2 + a.imag**2).sum(-1)


def refine(x, p):
    # Preserve slow decays, reduce piano transients in the background.
    a = stft(p, 8192, 1024)
    b = stft(x, 8192, 1024) - a
    ep, eb = (blur(power(u), 0.68, 1.35) for u in (a, b))
    gb = blur((eb / (eb + 0.058 * ep + 1e-15)) ** 0.70, 0.54, 1.10)
    gp = blur((ep / (ep + 0.026 * eb + 1e-15)) ** 0.64, 0.54, 1.10)
    return istft(gp[..., None] * a + (1 - gb[..., None]) * b, 8192, 1024, len(x))


def union(a, b):
    # Related labels can overlap. Keep a soft maximum rather than adding duplicates.
    x, y = power(a), power(b)
    w = (x / (x + y + 1e-12))[..., None]
    return a * w + b * (1 - w)


EXTRA = ALL + ["keys", "brass", "woodwind", "vocal"]
DETAIL = [
    "合成主音",
    "合成铺底",
    "合成脉冲",
    "弓弦",
    "铜管",
    "木管",
    "钢琴与电钢琴",
    "电子鼓候选",
    "其他鼓与打击",
    "合成低音候选",
    "其他低音",
    "中心人声",
    "宽声像人声",
    "低频冲击",
    "上升音效候选",
    "环境铺底",
    "空间尾音",
    "未分类",
]
DTAGS = "Lead Pad Pulse Strings Brass Woodwind PianoKeys EDrums Percussion SynthBass Bass MidVoice WideVoice Impact Rise Ambience Space Other".split()
MODES = {
    "deep": ("电影配乐精细分离 · 18 轨", EXTRA, DETAIL),
    "expand": ("增强电子合成 + 其余", EXTRA, ["增强电子合成", "其余伴奏"]),
    **MODES,
}


def avg(x, size, axis=0):
    z = np.swapaxes(x, 0, axis)
    y = np.pad(z, [(size + 1, size)] + [(0, 0)] * (z.ndim - 1), mode="edge")
    y[0] = 0
    a = np.cumsum(y, axis=0, dtype=np.float64)
    return (
        ((a[2 * size + 1 :] - a[: -2 * size - 1]) / (2 * size + 1))
        .astype("f")
        .swapaxes(axis, 0)
    )


def clip(x):
    return np.clip(x, 0, 1)


def score_plus(x, s, m, net, mode):
    from split import CONTEXT, H, N, separate_block

    length = len(x)

    def inv(a):
        return istft(a, 2048, 512, length)

    amount, room, second = net.options
    amount /= 100
    room /= 100
    # Electric-piano heads often repeat an acoustic piano estimate. Preserve
    # the acoustic phase unless the electric head has independent support.
    acoustic = m["mega"]
    electric = m["digital-piano"]
    ratio = avg(power(electric), 3) / (avg(power(acoustic), 3) + 1e-8)
    w = (ratio / (1 + ratio)) ** 2
    p = acoustic + (electric - acoustic) * w[..., None]
    d = union(m["drums"], m["percussion"])
    masks = [
        m["synth"],
        m["bows"],
        m["brass"],
        m["woodwind"],
        p,
        d,
        m["bass"],
        m["vocal"],
    ]
    scale = np.maximum(1.0, np.sqrt(power(sum(masks)) * 0.5))
    syn, strings, brass, wood, keys, drums, bass, voc = [
        s * (v / scale[..., None]) for v in masks
    ]
    res = s - (syn + strings + brass + wood + keys + drums + bass + voc)
    eps = 1e-10
    freq = np.arange(s.shape[1], dtype="f")[None, :] * FS / 2048

    def diffuse(a):
        side = np.abs(a[:, :, 0] - a[:, :, 1]) ** 2
        return clip(avg(side, 6) / (avg(power(a), 6) * 1.22 + eps))

    def support(v):
        return clip(np.sqrt(avg(avg(power(v) * 0.5, 2, 1), 6)))

    def take(a, w):
        return a * w[..., None]

    hint = support(m["synth"])
    related = clip(support(m["keys"]) - support(p) * 0.9)
    protect = clip(sum(support(v) for v in masks[1:]))
    trust = clip(1.65 * hint + 0.82 * related)
    broad = avg(trust, 5, 1)
    if second:
        # Independent orchestral model on unassigned material with cross-model gating.
        wave = inv(res)
        pad = CONTEXT * H + N // 2
        gain = float(
            np.clip(0.04 / max(float(np.sqrt(np.mean(wave**2))), 1e-6), 0.15, 6)
        )
        o = separate_block(
            np.pad(wave, ((pad, pad), (0, 0)), mode="reflect"),
            net.orch,
            "families",
            gain,
        )
        for out, k, i in [
            (strings, "bows", 0),
            (brass, "brass", 2),
            (wood, "woodwind", 1),
        ]:
            a = stft(o[i][:length], 2048, 512)
            portion = clip(np.sqrt(avg(power(a), 3) / (avg(power(res), 3) + eps)))
            gate = (
                clip((portion - 0.23) * 1.3)
                * clip(0.19 + 1.8 * support(m[k]))
                * (1 - trust)
            )
            add = take(res, gate * portion)
            out += add
            res -= add
    wide = diffuse(res)
    mag = np.sqrt(power(res))
    slow = avg(mag, 19)
    stable = clip((slow + eps) / (mag + eps)) * clip(
        slow / (avg(mag, 4, 1) + eps) * 0.6
    )
    # Tail estimate based on prior energy and stereo diffusion.
    past = np.pad(mag, ((20, 0), (0, 0)), mode="edge")[:-20]
    decay = clip((avg(past, 9) - avg(mag, 4)) / (avg(past, 9) + eps))
    tail = take(res, room * clip(0.16 * wide + decay * (0.36 + 0.56 * wide)))
    res -= tail
    # Only attach nearby bins supported by keyboard / synth evidence.
    extra = clip((1.75 * trust + 0.9 * broad) * (0.65 + 0.35 * stable)) * (
        1 - 0.8 * protect
    )
    add = take(res, amount * extra)
    syn += add
    res -= add
    if getattr(net, "wide_strings", False):
        # Keep the reassignment conservative. Require sustained side energy,
        # narrow spectral ridges and support from a separate string model.
        wave = inv(syn)
        pad = CONTEXT * H + N // 2
        gain = float(
            np.clip(0.04 / max(float(np.sqrt(np.mean(wave**2))), 1e-6), 0.15, 6)
        )
        candidate = separate_block(
            np.pad(wave, ((pad, pad), (0, 0)), mode="reflect"),
            net.orch,
            "families",
            gain,
        )[0]
        estimate = stft(candidate[:length], 2048, 512)
        energy = avg(power(syn), 5)
        side = avg(np.abs(syn[:, :, 0] - syn[:, :, 1]) ** 2, 5)
        width = clip((side / (energy + eps) - 0.65) / 0.9)
        ridge = clip(energy / (avg(energy, 4, 1) + eps) * 0.60)
        sustain = clip(avg(np.sqrt(energy), 12) / (np.sqrt(energy) + eps))
        confidence = clip(np.sqrt(avg(power(estimate), 5) / (energy + eps)))
        gain = avg(width * (0.55 + 0.45 * ridge) * sustain * confidence, 2)
        moved = take(syn, gain)
        strings += moved
        syn -= moved
    sm = np.sqrt(power(syn))
    pulse = clip((avg(sm, 2) - avg(sm, 15)) / (avg(sm, 2) + eps) * 1.55)
    # Support a pulse with a nearby broadband onset, suppress isolated
    # bin-to-bin fluctuations and extend the envelope past the attack.
    flux = avg(np.maximum(0, sm - avg(sm, 10)), 2, 1)
    attack = clip(flux / (avg(sm, 2, 1) + eps) * 2)
    pulse = avg(pulse * (0.25 + 0.75 * attack), 3)
    pulse = np.maximum(pulse, 0.68 * np.pad(pulse, ((4, 0), (0, 0)), mode="edge")[:-4])
    pad = clip(0.65 * diffuse(syn) + 0.55 * clip(avg(sm, 18) / (sm + eps)) - 0.12) * (
        1 - pulse
    )
    lead = 1 - pad - pulse
    # Acoustic/electronic labels are tendencies, not instrument identities.
    context = clip(avg(trust[:, :95].mean(1, keepdims=True), 15) * 3.6)
    ebeat = clip(
        0.75 * context + 0.65 * trust + 0.26 * clip((freq - 6000) / 8000) - 0.12
    )
    ebass = clip(0.7 * context + 0.8 * broad + 0.38 * clip((130 - freq) / 90) - 0.12)
    if mode == "expand":
        return np.stack([inv(syn)])
    impact = clip((avg(mag, 2) - slow) / (avg(mag, 2) + eps) * 1.45) * clip(
        (230 - freq) / 105
    )
    hit = take(res, impact)
    res -= hit
    # Rising spectral centroid with a simultaneous energy build.
    hi = mag[:, 10:450]
    centroid = (hi * freq[:, 10:450]).sum(1, keepdims=True) / (
        hi.sum(1, keepdims=True) + eps
    )

    def growing(v):
        v = avg(v, 9)
        prev = np.pad(v, ((23, 0), (0, 0)), mode="edge")[:-23]
        return clip((v - prev) / (v + eps) * 3)

    swell = avg(growing(centroid) * growing(hi.sum(1, keepdims=True)), 8)
    rise = take(res, swell * clip(freq / 800) * (0.4 + 0.6 * wide))
    res -= rise
    ambient = take(res, clip(0.88 * stable * wide + 0.12 * wide))
    vwide = diffuse(voc)

    def pair(a, g):
        b = take(a, g)
        return [a - b, b]

    layers = [
        take(syn, lead),
        take(syn, pad),
        take(syn, pulse),
        strings,
        brass,
        wood,
        keys,
        *pair(drums, 1 - ebeat),
        *pair(bass, 1 - ebass),
        *pair(voc, vwide),
        hit,
        rise,
        ambient,
        tail,
    ]
    return np.stack([inv(y) for y in layers])


def block(x, net, mode, notify):
    s = stft(x, 2048, 512)
    if getattr(net, "ensemble", False) and not np.array_equal(x[:, 0], x[:, 1]):
        m = net.predict(s, lambda v: notify(v * 0.5))
        reverse = net.predict(s[:, :, ::-1], lambda v: notify(0.5 + v * 0.5))
        for name in m:
            m[name] = (m[name] + reverse[name][:, :, ::-1]) * 0.5
        del reverse
    else:
        m = net.predict(s, notify)
    if mode in ("deep", "expand"):
        return score_plus(x, s, m, net, mode)
    if mode == "score":
        ms = [
            m["synth"],
            m["bows"],
            union(m["mega"], m["digital-piano"]),
            union(m["drums"], m["percussion"]),
            m["bass"],
        ]
        # Limit double assignment when two labels claim the same signal.
        total = sum(ms)
        scale = np.maximum(1.0, np.sqrt(power(total) * 0.5))[..., None]
        parts = [istft(s * (mask / scale), 2048, 512, len(x)) for mask in ms]
    else:
        mask = (
            union(m["drums"], m["percussion"])
            if mode == "rhythm"
            else next(iter(m.values()))
        )
        p = istft(s * mask, 2048, 512, len(x))
        if mode == "piano":
            p = refine(x, p)
        parts = [p]
    return np.stack(parts)


def generate(f, count, net, mode, notify):
    # 0.93 s crossfade. Use the same hop grid throughout the track.
    O = 80 * 512
    L = (730 if mode == "piano" else 608) * 512
    step = L - O
    pad = O // 2
    win = np.sin(np.linspace(0, np.pi / 2, O, dtype="f")) ** 2
    it = iter(resampled(f, count))
    buf = np.empty((0, f.channels), "f")
    prev = None
    done = False
    pos = 0
    while True:
        while len(buf) < L and not done:
            y = next(it, None)
            if y is None:
                done = True
            else:
                buf = np.concatenate((buf, y))
        if prev is None:
            if len(buf) == 0:
                raise ValueError("音频为空")
            buf = np.pad(buf, ((pad, 0), (0, 0)), mode="reflect")
        if done and len(buf) <= pad:
            break
        take = min(step, len(buf) - pad)
        x = buf[:L]
        if len(x) < L:
            x = np.pad(x, ((0, L - len(x)), (0, 0)), mode="reflect")
        if f.channels == 1:
            x = np.repeat(x, 2, axis=1)

        def report(r):
            notify(min(99, int((pos + r * take) * 100 * f.samplerate / (FS * count))))

        if np.max(np.abs(x)) < 1e-9:
            a = np.zeros((len(MODES[mode][2]) - 1, L, 2), "f")
        else:
            a = block(x, net, mode, report)
        if prev is not None:
            a[:, :O] = prev * (1 - win[None, :, None]) + a[:, :O] * win[None, :, None]
        # Save unfinished half of the crossfade and emit it in the following iteration.
        last = done and len(buf) <= step + pad
        lo = pad if prev is None else 0
        hi = pad + take if last else step
        if f.channels == 1:
            a = a.mean(axis=2, keepdims=True)
        selected = a[:, lo:hi]
        mix = buf[lo:hi]
        yield mix, selected
        pos += len(mix)
        report(0)
        if last:
            break
        prev = a[:, step:].copy()
        buf = buf[step:]


def run(
    src,
    dest,
    folder,
    mode="score",
    start=0.0,
    seconds=0.0,
    progress=print,
    subtype="FLOAT",
    sensitivity=65,
    space=50,
    second=True,
    wide_strings=False,
    ensemble=False,
):
    from split import load_models, split

    if not (math.isfinite(start + seconds) and min(start, seconds) >= 0):
        raise ValueError("请检查起点和时长")
    dest = Path(dest)
    with decode(src) as path:
        if mode not in MODES:
            result = split(
                path, dest, load_models(folder), mode, start, seconds, progress, subtype
            )
            result["source"] = Path(src).name
            (dest / "report.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8"
            )
            return result
        with sf.SoundFile(str(path)) as f, contextlib.ExitStack() as stack:
            offset = round(start * f.samplerate)
            count = (
                min(f.frames - offset, round(seconds * f.samplerate))
                if seconds
                else f.frames - offset
            )
            if count <= 0 or f.channels not in (1, 2):
                raise ValueError("请检查声道数和处理范围")
            f.seek(offset)
            _, keys, names = MODES[mode]
            n = len(names)
            tags = (
                DTAGS
                if mode == "deep"
                else TAGS
                if mode == "score"
                else [mode, "Other"]
            )
            files = [
                f"{i + 1:02}_{z}_{t}.wav" for i, (z, t) in enumerate(zip(names, tags))
            ]
            need = (
                math.ceil(count * FS / f.samplerate)
                * f.channels
                * (4 if subtype == "FLOAT" else 3)
            )
            if need > 4294900000:
                raise ValueError("超过单轨 WAV 容量，请分段导出")
            dest.mkdir(parents=True, exist_ok=False)
            if shutil.disk_usage(dest).free < need * n + 8000000:
                raise OSError("输出空间不足")
            net = Network(folder, keys)
            progress(0)
            net.ensemble = ensemble
            if mode in ("deep", "expand"):
                if not 0 <= sensitivity <= 100 or not 0 <= space <= 100:
                    raise ValueError("参数应在 0 至 100 之间")
                net.options = (sensitivity, space, second)
                net.wide_strings = wide_strings
                if second or wide_strings:
                    net.orch = load_models(folder)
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
            written = 0
            energy = np.zeros(n)
            peaks = np.zeros(n)
            clips = np.zeros(n, int)
            for mix, tracks in generate(f, count, net, mode, progress):
                if subtype == "PCM_24":
                    tracks = np.rint(tracks * 8388608.0) / 8388608.0
                    mix = np.rint(mix * 8388608.0) / 8388608.0
                parts = [*tracks, mix.astype("d") - tracks.sum(0, dtype="d")]
                for i, (a, out) in enumerate(zip(parts, streams)):
                    if not np.isfinite(a).all():
                        raise ValueError("无效采样")
                    energy[i] += np.sum(a.astype("d") ** 2)
                    peaks[i] = max(peaks[i], np.abs(a).max())
                    if subtype != "FLOAT":
                        clips[i] += int(np.count_nonzero(abs(a) >= 1))
                    out.write(a)
                written += len(mix)
            if abs(written - count * FS / f.samplerate) > 1.01:
                raise ValueError("输入与输出长度不一致")
            result = dict(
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
                ensemble=ensemble,
                note="BS-RoFormer 估计。电子合成只覆盖模型识别的合成音色，其他音效可能分配至低音、打击乐或剩余轨。钢琴模式的背景轨包含所有非钢琴成分。",
                tracks=[
                    dict(
                        file=p,
                        peak=float(peaks[i]),
                        rms_db=round(
                            10
                            * math.log10(max(1e-24, energy[i] / written / f.channels)),
                            2,
                        ),
                        clipped=int(clips[i]),
                    )
                    for i, p in enumerate(files)
                ],
            )
    if mode in ("deep", "expand"):
        result.update(
            wide_strings=wide_strings,
            sensitivity=sensitivity,
            space=space,
            second=second,
            note="01–03 合成主音、铺底与脉冲相加为增强电子合成。电子鼓、合成低音和音效按特征估计。人声按声像拆分，不等同于独唱与合唱。空间尾音从剩余信号中估计。双轨模式仅导出合成与其余。",
        )
    (dest / "report.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8"
    )
    progress(100)
    return result


if __name__ == "__main__":
    import argparse

    from split import INST

    p = argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--models", default=HERE / "models")
    p.add_argument(
        "--mode", choices=[*MODES, "all", "families", *INST], default="score"
    )
    p.add_argument("--start", type=float, default=0)
    p.add_argument("--seconds", type=float, default=0)
    p.add_argument("--pcm24", action="store_true")
    p.add_argument("--sensitivity", type=int, default=65)
    p.add_argument("--space", type=int, default=50)
    p.add_argument("--no-second", action="store_true")
    p.add_argument("--wide-strings", action="store_true")
    p.add_argument("--ensemble", action="store_true")
    a = p.parse_args()
    run(
        a.input,
        a.output,
        a.models,
        a.mode,
        a.start,
        a.seconds,
        lambda x: print(f"{x}%", flush=True),
        "PCM_24" if a.pcm24 else "FLOAT",
        a.sensitivity,
        a.space,
        not a.no_second,
        a.wide_strings,
        a.ensemble,
    )
