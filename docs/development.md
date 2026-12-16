# 开发与验证

## 分离流程

runtime/modern.py 把 44.1 kHz 音频分块，计算立体声复数频谱。11 个目标共享 BS-RoFormer 编码器。模型估计合成器、钢琴、电钢琴、键盘、弓弦、铜管、木管、人声、低音、鼓和打击乐。18 轨模式再用信号特征划分音色、声像和尾音，最后一轨接收重建余量。管弦乐模式由 runtime/split.py 独立处理。

3.1 对钢琴和电钢琴的重叠预测按局部能量比加权。合成脉冲要求附近频带也有起音变化。开启宽声场弦乐保护时，程序在合成器估计上额外运行一次 X-UMX，结合左右差异、频谱峰和持续程度，把疑似弓弦成分转给第 04 轨。关闭剩余信号二次分离不影响这次弦乐复查。

## 可复现实验

准备 README 中的模型，另安装系统版 FluidSynth、TimGM6mb.sf2 和 Python 包 pyfluidsynth。下面是在 Linux 上的示例。

~~~bash
.venv/bin/python -m pip install pyfluidsynth
export SOUNDFONT=/usr/share/sounds/sf2/TimGM6mb.sf2
.venv/bin/python tests/benchmark.py
~~~

每组用相同的 6 秒钢琴和宽声场采样弦乐，混入不同合成器演奏。三轨分别归一到相同均方根值。按同一组模型输出切换弦乐保护，保持灵敏度 65、尾音分离量 50、二次分离开启、交叉复核关闭。指标为 10 log10(参考信号能量 / 估计误差能量)，不做增益拟合。合成器取前 3 轨之和，单位 dB。

| 合成器测试 | 保护关 | 保护开 |
|---|---:|---:|
| 0 | 0.15 | 7.53 |
| 1 | −0.18 | 3.59 |
| 2 | −2.13 | 0.43 |

这三组是针对宽声场串音设计的合成测试，音色、声像与编曲范围有限。第 2 组开启后误差能量仍接近目标能量。实际录音、偏宽的合成器、单声道素材可能没有收益，甚至会损失部分目标。单元测试另检查短文件、跨块长度、频谱往返与双轨和精细模式的一致性。

## 模型与打包

- runtime/prepare.py 按固定摘要校验并转换 SynthSOD 发布包。build/weights.py 按 build/checkpoints.sha256 核对 11 个权重，再用 build/convert.py 转换成共享的 ONNX 网络。只处理有权使用的文件。转换完成后可移走 runtime/models/synthsod.zip，避免把原始压缩包打入程序。
- 运行源码不需要 Go。制作 Windows 单文件程序需要 Go 1.23+、Python 3.11+ 和完整 Windows x64 运行目录 win-runtime。打包脚本会收录该目录中的文件，使用前请单独检查内容和依赖授权。
- 若已经持有兼容单文件包，可在项目根目录执行下面的命令提取运行环境。目标文件夹须尚不存在。若自行组装，则在该目录准备 Windows 嵌入式 Python 3.12 x64、匹配的依赖和 VC 运行库、Qt 平台插件、ffmpeg.exe、许可证与 models。应用入口使用根目录的 python.exe。依赖布局见 runtime/app.py。
- 构建时会复制应用代码、许可、说明和构建脚本，再生成附带 SHA-256 校验的启动程序。资源图标可选，需要时在 build 目录用 rsrc v0.10.2 执行下列可选步骤。

~~~powershell
.\OrchestraDesk_3.1.exe --extract win-runtime
# 可选图标
go install github.com/akavel/rsrc@v0.10.2
Push-Location build
rsrc -arch amd64 -manifest app.manifest -ico desk.ico -o desk_windows_amd64.syso
Pop-Location
python build/make.py
~~~

成品写到 deliver。校验用于检测资源损坏，程序未签名。发布二进制前请独立核对模型和依赖可否再分发，并在原生 Windows 上测试。
