"""Orchestra Desk • local Windows desktop interface."""

import datetime
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if sys.platform == "win32" and (ROOT / "PySide6").is_dir():
    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(ROOT / "PySide6/plugins/platforms")
    os.environ["QT_PLUGIN_PATH"] = str(ROOT / "PySide6/plugins")
    os.environ.pop("QT_QPA_PLATFORM", None)
    dll_handles = [
        os.add_dll_directory(str(ROOT / p))
        for p in [
            "PySide6",
            "shiboken6",
            "numpy.libs",
            "onnxruntime/capi",
            "_soundfile_data",
        ]
    ]
from modern import MODES, inspect, run
from PySide6.QtCore import QStandardPaths, Qt, QThread, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QFont, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)
from split import INST, ZH


class Stopped(Exception):
    pass


class Job(QThread):
    update = Signal(int)

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.result = None
        self.error = ""
        self.clips = 0

    def check(self, x):
        if self.isInterruptionRequested():
            raise Stopped()
        self.update.emit(x)

    def run(self):
        src, base, mode, start, length, depth, sens, space, second, wide, ensemble = (
            self.args
        )
        try:
            base.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=base, prefix="Orchestra-") as temp:
                models = ROOT / "models"
                self.check(0)
                tmp = Path(temp) / "audio"
                log = run(
                    src,
                    tmp,
                    models,
                    mode,
                    start,
                    length,
                    self.check,
                    depth,
                    sens,
                    space,
                    second,
                    wide,
                    ensemble,
                )
                self.clips = sum(t["clipped"] for t in log["tracks"])
                self.check(100)
                dst = base / (
                    src.stem[:55]
                    + "_"
                    + datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                )
                tmp.rename(dst)
                self.result = dst
        except Stopped:
            pass
        except Exception as exc:
            self.error = str(exc)


def row(*widgets):
    box = QHBoxLayout()
    box.setSpacing(10)
    for w in widgets:
        if w is None:
            box.addStretch()
        else:
            box.addWidget(w)
    return box


def label(text, name=""):
    x = QLabel(text)
    x.setObjectName(name)
    x.setTextFormat(Qt.PlainText)
    return x


def button(t, fn, name=""):
    b = QPushButton(t)
    b.setObjectName(name)
    b.clicked.connect(fn)
    b.setCursor(Qt.PointingHandCursor)
    return b


def logo():
    pic = QPixmap(64, 64)
    pic.fill(Qt.transparent)
    p = QPainter(pic)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor("#176853"))
    p.drawRoundedRect(0, 0, 64, 64, 16, 16)
    for j, h in enumerate([15, 32, 46, 27, 17]):
        p.setBrush(QColor("#dcf7df" if j != 2 else "#f3c475"))
        p.drawRoundedRect(11 + 9 * j, 32 - h / 2, 5, h, 2.5, 2.5)
    p.end()
    return pic


CSS = """
QWidget{background:#F4F5F1;color:#193931;font-size:14px}
QLabel#title{font-size:25px;font-weight:700;letter-spacing:1px}
QLabel#mini{font-size:12px;color:#647871}
QLabel#head{font-size:14px;font-weight:600}
QLabel#badge{background:#dfebe3;color:#155a49;padding:6px 11px;border-radius:12px;font-size:12px}
QFrame#card{background:#FFFFFF;border:1px solid #DCE4DE;border-radius:15px}
QFrame#card QLabel{background:transparent}
QLineEdit,QComboBox,QSpinBox{border:1px solid #d6dfd9;border-radius:7px;background:#fafbf9;padding:5px 9px;min-height:25px;selection-background-color:#24765f}
QComboBox QAbstractItemView{background:white;selection-background-color:#176853;selection-color:white}
QPushButton{border:1px solid #c8d6cf;border-radius:8px;background:#fff;color:#185543;min-height:25px;padding:6px 16px;font-weight:600}
QPushButton:hover{background:#e6f0e8}
QPushButton#primary{background:#16654f;color:white;border-color:#16654f;min-width:110px}
QPushButton#primary:hover{background:#0b513e}
QPushButton:disabled,QPushButton#primary:disabled{background:#e4e8e3;color:#889891;border-color:#e0e5df}
QProgressBar{border:0;background:#dce4df;border-radius:4px;max-height:8px}
QProgressBar::chunk{background:#197456;border-radius:4px}
"""


class Desk(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("分声 · Orchestra Desk 3.1")
        self.resize(845, 646)
        self.setMinimumWidth(730)
        self.setWindowIcon(QIcon(logo()))
        self.setAcceptDrops(True)
        self.task = None
        self.dest = None
        self.meta = None
        self.setStyleSheet(CSS)
        master = QVBoxLayout(self)
        master.setSpacing(8)
        master.setContentsMargins(25, 14, 25, 14)
        icon = QLabel()
        icon.setPixmap(
            logo().scaled(40, 40, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        )
        master.addLayout(
            row(
                icon,
                label("分声   /   Orchestra Desk 3.1", "title"),
                None,
                label("离线处理   /   CPU", "badge"),
            )
        )
        master.addWidget(
            label("分离合成器和弦乐时，可先试听 15 秒，再按需启用弦乐保护。", "mini")
        )
        self.card = card = QFrame()
        card.setObjectName("card")
        master.addWidget(card)
        layout = QVBoxLayout(card)
        layout.setSpacing(6)
        layout.setContentsMargins(19, 16, 19, 18)
        self.src = QLineEdit()
        self.src.setReadOnly(True)
        self.src.setPlaceholderText("将音频拖到这里，或选择本地文件")
        layout.addWidget(label("输入音频", "head"))
        layout.addLayout(row(self.src, button("选择音频", self.pick)))
        self.info = label(
            "支持 WAV、FLAC、MP3、M4A、AAC、MP4、OGG、AIFF，自动识别容器。", "mini"
        )
        layout.addWidget(self.info)
        self.folder = QLineEdit(
            QStandardPaths.writableLocation(QStandardPaths.MusicLocation)
            or str(Path.home())
        )
        layout.addSpacing(2)
        layout.addWidget(label("保存位置", "head"))
        layout.addLayout(row(self.folder, button("更换目录", self.browse)))
        g = QGridLayout()
        g.setHorizontalSpacing(12)
        g.setVerticalSpacing(7)
        self.mode = QComboBox()
        for k, (name, _, _) in MODES.items():
            self.mode.addItem(name, k)
        self.mode.insertSeparator(self.mode.count())
        self.mode.addItem("管弦乐  ·  15 轨 + 剩余", "all")
        self.mode.addItem("管弦乐  ·  4 组 + 剩余", "families")
        for k, z in zip(INST, ZH):
            self.mode.addItem(z + " + 其余伴奏", k)
        self.depth = QComboBox()
        self.depth.addItems(["24 位 PCM", "32 位浮点"])
        self.depth.setCurrentIndex(1)
        self.start = QSpinBox()
        self.length = QSpinBox()
        for a in [self.start, self.length]:
            a.setRange(0, 360000)
            a.setSuffix(" 秒")
        self.length.setSpecialValueText("直到结尾")
        for j, (name, w, stretch) in enumerate(
            [
                ("分轨方式", self.mode, 5),
                ("位深", self.depth, 3),
                ("起点", self.start, 2),
                ("时长", self.length, 2),
            ]
        ):
            g.addWidget(label(name, "head"), 0, j)
            g.addWidget(w, 1, j)
            g.setColumnStretch(j, stretch)
        layout.addSpacing(3)
        layout.addLayout(g)
        self.sens = QSpinBox()
        self.space = QSpinBox()
        for a, v in [(self.sens, 65), (self.space, 50)]:
            a.setRange(0, 100)
            a.setValue(v)
            a.setSuffix(" %")
        self.sens.setToolTip(
            "越高，越多与合成器或键盘相似的声音归入电子轨。0 表示不扩展。"
        )
        self.space.setToolTip("越高，越多扩散和衰减成分单列为空间尾音。0 表示不单列。")
        self.second = QCheckBox("二次分离")
        self.second.setChecked(True)
        self.second.setToolTip("用另一套管弦乐模型复查剩余声部。需要更多内存和时间。")
        self.controls = QWidget()
        opts = row(
            label("电子灵敏度"),
            self.sens,
            None,
            label("尾音分离量"),
            self.space,
            None,
            self.second,
        )
        opts.setContentsMargins(0, 0, 0, 0)
        self.controls.setLayout(opts)
        layout.addWidget(self.controls)
        self.mode.currentIndexChanged.connect(
            lambda *_: self.controls.setVisible(
                self.mode.currentData() in ("deep", "expand")
            )
        )
        self.wide = QCheckBox("宽声场弦乐保护")
        self.wide.setToolTip(
            "仅在宽声像的持续弦乐混入合成器时启用。宽立体声合成器也可能被分走。"
        )
        self.ensemble = QCheckBox("左右声道交叉复核")
        self.ensemble.setToolTip(
            "交换左右声道再推理一次，取对称平均。立体声推理时间约翻倍。"
        )
        self.mode.currentIndexChanged.connect(
            lambda *_: self.wide.setVisible(
                self.mode.currentData() in ("deep", "expand")
            )
        )
        self.mode.currentIndexChanged.connect(
            lambda *_: self.ensemble.setVisible(self.mode.currentData() in MODES)
        )
        layout.addLayout(row(self.wide, self.ensemble, None))
        self.estimate = label("首次建议先试 15 秒。时长设为 0 即处理到结尾。", "mini")
        layout.addWidget(self.estimate)
        self.mode.currentIndexChanged.connect(self.calc)
        self.depth.currentIndexChanged.connect(self.calc)
        self.start.valueChanged.connect(self.calc)
        self.length.valueChanged.connect(self.calc)
        self.status = label("等待选择音频", "head")
        self.pct = label("0%", "mini")
        master.addLayout(row(self.status, None, self.pct))
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setValue(0)
        master.addWidget(self.bar)
        self.cancel = button("取消", self.stop)
        self.cancel.setEnabled(False)
        self.openbtn = button("打开结果", self.showfiles)
        self.openbtn.setEnabled(False)
        self.go = button("开始分轨", self.begin, "primary")
        self.go.setEnabled(False)
        master.addLayout(row(self.openbtn, None, self.cancel, self.go))
        note = label(
            "精细模式下，01 至 03 合为增强电子合成。鼓、低音与音效按特征估计，人声按声像区分，可能串音。",
            "mini",
        )
        note.setWordWrap(True)
        master.addWidget(note)

    def dragEnterEvent(self, e):
        if (
            not self.task
            and e.mimeData().hasUrls()
            and e.mimeData().urls()[0].isLocalFile()
        ):
            e.acceptProposedAction()

    def dropEvent(self, e):
        if not self.task:
            self.select(e.mimeData().urls()[0].toLocalFile())

    def pick(self):
        v = QFileDialog.getOpenFileName(
            self,
            "选择音频",
            "",
            "音频 (*.wav *.flac *.mp3 *.ogg *.aif *.aiff *.mp4 *.aac *.m4a *.mov *.mkv);;所有文件 (*)",
        )[0]
        if v:
            self.select(v)

    def browse(self):
        v = QFileDialog.getExistingDirectory(self, "选择保存位置", self.folder.text())
        if v:
            self.folder.setText(v)

    def select(self, v):
        try:
            m = inspect(v)
            if m.channels not in [1, 2] or not m.frames:
                raise ValueError("需提供单声道或双声道音频")
        except Exception as exc:
            QMessageBox.warning(
                self, "无法打开音频", "请尝试 WAV 或 FLAC 格式。\n" + str(exc)
            )
            return
        self.meta = m
        self.src.setText(str(v))
        self.src.setToolTip(str(v))
        self.go.setEnabled(True)
        self.info.setText(
            f"{int(m.duration // 60):02}:{int(m.duration % 60):02}   /   {m.samplerate:,} Hz   /   {m.channels} 声道   /   {m.format}"
        )
        self.start.setMaximum(max(0, int(m.duration - 0.00001)))
        self.start.setValue(0)
        self.status.setText("可以开始分轨")
        self.showprogress(0)
        self.calc()

    def calc(self):
        if not self.meta:
            return
        t = self.meta.duration - self.start.value()
        t = min(self.length.value() or t, t)
        key = self.mode.currentData()
        count = {"deep": 18, "all": 16, "families": 5, "score": 6}.get(key, 2)
        mb = (
            t
            * 44100
            * (3 + self.depth.currentIndex())
            * count
            * self.meta.channels
            / 1e6
        )
        self.estimate.setText(
            f"预计 {count} 个音频文件  ·  44.1 kHz  ·  约 {mb:,.1f} MB     时长设为 0 即处理到结尾。"
        )

    def begin(self):
        if self.task or not self.meta:
            return
        if not Path(self.folder.text()).is_absolute():
            QMessageBox.warning(self, "保存位置", "请先选择保存目录。")
            return
        self.go.setEnabled(False)
        self.openbtn.setEnabled(False)
        self.cancel.setEnabled(True)
        self.card.setEnabled(False)
        self.showprogress(0)
        self.status.setText("正在解码并加载模型…")
        self.task = Job(
            (
                Path(self.src.text()),
                Path(self.folder.text()),
                self.mode.currentData(),
                self.start.value(),
                self.length.value(),
                ["PCM_24", "FLOAT"][self.depth.currentIndex()],
                self.sens.value(),
                self.space.value(),
                self.second.isChecked(),
                self.wide.isChecked(),
                self.ensemble.isChecked(),
            )
        )
        self.task.update.connect(self.showprogress)
        self.task.finished.connect(self.finish)
        self.task.start()

    def showprogress(self, p):
        self.bar.setValue(p)
        self.pct.setText(str(p) + "%")
        if self.task and not self.task.isInterruptionRequested():
            self.status.setText("正在分轨…" if p < 100 else "正在保存…")

    def stop(self):
        if self.task:
            self.task.requestInterruption()
            self.cancel.setEnabled(False)
            self.status.setText("将在本段处理完成后取消…")

    def finish(self):
        job = self.task
        self.task = None
        job.deleteLater()
        self.go.setEnabled(True)
        self.card.setEnabled(True)
        self.cancel.setEnabled(False)
        self.dest = job.result
        self.openbtn.setEnabled(bool(self.dest))
        if job.error:
            self.status.setText("处理失败")
            QMessageBox.warning(self, "处理失败", job.error)
        elif self.dest:
            self.status.setText(
                "已完成，检测到削波，建议改用 32 位浮点。"
                if job.clips
                else "已完成，可打开结果文件夹试听。"
            )
        else:
            self.status.setText("已取消")
            self.showprogress(0)

    def showfiles(self):
        if self.dest:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.dest)))

    def closeEvent(self, e):
        if self.task:
            self.stop()
            e.ignore()
        else:
            e.accept()


if __name__ == "__main__":
    app = QApplication([sys.argv[0]])
    app.setStyle("Fusion")
    app.setFont(
        QFont(
            "Microsoft YaHei UI" if sys.platform == "win32" else "Noto Sans CJK SC", 10
        )
    )
    desk = Desk()
    desk.show()
    if len(sys.argv) > 1 and Path(sys.argv[1]).is_file():
        desk.select(sys.argv[1])
    sys.exit(app.exec())
