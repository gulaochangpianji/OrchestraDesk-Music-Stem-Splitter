# Orchestra Desk · AI 音乐分轨与乐器分离

**分声** 是一款中文桌面工具，适合拆分交响乐、电影配乐和电子音乐。拖入一首混音，可以单独提取钢琴、弦乐或合成器，也可以一次导出 18 条同步 WAV 音轨。模型准备好后即可用 CPU 离线处理，音频保留在本机。

**Orchestra Desk is an offline AI music stem splitter for orchestral music and film scores.** Isolate piano, strings, brass, woodwinds, synths, drums and vocals, or export 18 synchronized WAV tracks. The desktop app has a Chinese interface. A command-line interface is also available.

[第一次分轨](#第一次分轨) · [减少串音](#怎么减少串音) · [源码安装](#从源码运行) · [English quick start](#english-quick-start)

![分声 3.1 的中文桌面界面，示例选择 18 轨模式并处理 6 秒](docs/desktop.png)

## 第一次分轨

已有 Windows x64 单文件版时，双击运行即可。从本仓库下载的源码需要先按下文安装依赖和准备模型。**此仓库仅发布源码、构建工具和文档**，不随附预训练权重、歌曲或安装包。

1. 把音频拖入窗口，或点击「选择音频」。支持单声道和立体声。AAC、M4A 等格式需要 FFmpeg。
2. 选择有足够空间的保存目录。18 轨立体声浮点 WAV 每分钟约占 381 MB。
3. 先选一段合奏密集的位置。例如起点填 90，时长填 15，即处理 01:30 到 01:45。建议保留 32 位浮点。
4. 选分轨方式，点击「开始分轨」。完成后点击「打开结果」，试听各 WAV。每次导出会新建子目录。
5. 满意后将**起点与时长都改为 0**，再处理整曲。只将时长设为 0 会从指定起点一直处理到曲末。

| 想听什么 | 选择的模式 | 输出 |
|---|---|---|
| 合成器和背景 | 增强电子合成 + 其余 | 两轨。鼓和低音通常在背景中 |
| 合成器、弦乐、鼓、低音等细节 | 电影配乐精细分离 | 18 轨，详见下表 |
| 快速检查电影配乐的主要声部 | 电影配乐 | 6 轨 |
| 钢琴与伴奏 | 钢琴独奏 + 弦乐与混响 | 背景保留其他乐器和部分混响 |
| 交响乐 | 管弦乐 | 15 类乐器加剩余，或 4 组加剩余 |
| 单一乐器 | 对应乐器 + 其余伴奏 | 目标与其余两轨 |

### 18 轨怎么听

| 轨号 | 内容 |
|---|---|
| 01–03 | 合成主音、铺底、脉冲。三轨相加即为同设置下的增强电子合成 |
| 04–07 | 弓弦、铜管、木管、钢琴与电钢琴 |
| 08–11 | 电子鼓候选、其他鼓与打击、合成低音候选、其他低音 |
| 12–13 | 中心人声、宽声像人声。声像宽度无法可靠区分独唱和合唱 |
| 14–18 | 低频冲击、上升音效候选、环境铺底、空间尾音、未分类 |

在音频工作站内把各轨对齐同一起点，推子保持 0 dB，关闭自动归一化和变速。要听电子节奏，可一起播放 01–03、08 和 10。想检查遗漏的音效，可独听 16–18。

### 怎么减少串音

- **电子灵敏度** 默认 65%。合成器遗漏较多时可试 80%，混入其他乐器时调低。0% 关闭额外吸收。
- **尾音分离量** 默认 50%。调高会从未分配信号中分出更多扩散或衰减成分。它无法消除全部混响。
- **二次分离** 默认开启。另一套管弦乐模型会复查剩余声音。
- **宽声场弦乐保护** 是 3.1 新增选项，默认关闭。若合成器里混入持续的宽声场弦乐，勾选后对比同一片段的 01–04 轨。若合成器铺底也变薄，请关闭。单声道没有可用的左右差异。
- **左右声道交叉复核** 默认关闭。交换左右声道再推理一次，恢复顺序后平均两次结果。适合检查声像偏差，立体声模型计算量接近翻倍。单声道自动跳过。

输出为 44.1 kHz WAV 和记录电平、时长与参数的 report.json。浮点文件可以保留超过 0 dBFS 的峰值，转成整数格式前先检查电平。模型会产生串音，尤其是齐奏、长混响、声学乐器采样和合成音色重叠时。某一轨有声音不能证明该乐器真实出现。

## 从源码运行

推荐 64 位 Python 3.12。以下为 Windows PowerShell 示例，在项目根目录执行。Linux 上把 .venv 里的解释器路径替换为 .venv/bin/python。将 FFmpeg 加入 PATH，或在 Windows 下放置 runtime/ffmpeg.exe。

~~~powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m pip install "torch>=2.6" "onnx==1.17.0"
& $py runtime/prepare.py runtime/models
& $py build/weights.py
& $py runtime/app.py
~~~

首次转换需要网络和数 GB 临时空间。仅使用管弦乐模式时可跳过 PyTorch 和 build/weights.py。若已有可合法使用的转换模型，可直接将四个管弦乐 ONNX 文件和 bs 子目录放在 runtime/models/ 下，跳过两步转换。转换脚本会核对下载的 SHA-256，校验失败时请先核对来源。

### 命令行

输出目录必须尚不存在。命令行默认采用六轨模式。下面的示例导出 18 轨并检查重建误差。

~~~powershell
& $py runtime/modern.py "music.wav" "output" --mode deep --start 90 --seconds 15 --sensitivity 65 --space 50 --wide-strings
& $py runtime/verify.py "music.wav" "output"
~~~

可用 --ensemble 开启左右声道交叉复核，--no-second 关闭剩余信号复查。--mode expand 导出增强合成器和伴奏，--mode piano 提取钢琴。更多选项见 --help。verify.py 只检查同步和相加误差，分离纯度需要单独测试。

## English quick start

Use 64-bit Python 3.12 and FFmpeg. The [setup commands](#从源码运行) install dependencies and prepare the ONNX models. On Linux, use `.venv/bin/python` in place of the PowerShell interpreter variable. This repository does not include model weights or Windows binaries.

Try a 15-second excerpt before processing a full track. Choose a new output directory for each run.

~~~bash
python runtime/modern.py "music.wav" "preview" --mode deep --start 90 --seconds 15
python runtime/verify.py "music.wav" "preview"
~~~

Run these commands in the activated virtual environment. Use `deep` for 18 tracks, `score` for six, `piano` for piano and accompaniment, or `expand` for synths and accompaniment. Omit both time options for a full song. The verifier checks timing and reconstruction. Listen for bleed between instruments, especially with heavy reverb or layered synths.

## 测试与打包

~~~powershell
& $py -m unittest discover -s tests -v
~~~

基础测试不需要下载模型。[开发说明](docs/development.md) 包含已知分轨的对照实验、模型来源和 Windows 打包步骤。图形界面和推理已在 Linux 测试，Windows 单文件程序经过交叉编译与内容核验，尚未完成 Windows 真机启动测试。

## 许可与致谢

项目原创代码使用 [AGPL-3.0-or-later](LICENSE)。管弦乐模型来自 [SynthSOD Baseline](https://github.com/repertorium/SynthSOD-Baseline)，配乐分离使用 [MVSep Mega 的 BS-RoFormer 单目标权重](https://huggingface.co/noblebarkrr/BS-Roformer-MVSep-Mega-53-stems/tree/main/v1)。模型及第三方组件各自遵循原条款，项目许可不授予权重再分发权。详见 [NOTICE.txt](NOTICE.txt)。
