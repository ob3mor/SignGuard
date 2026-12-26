"""Offline desktop demo. No network calls or saved signature images."""
import json, sys
from datetime import datetime
from pathlib import Path
from zipfile import BadZipFile
import numpy as np
import torch
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap, QFontDatabase, QIcon
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QLabel, QHBoxLayout,
    QVBoxLayout, QPushButton, QFileDialog, QFrame, QComboBox, QListWidget, QMessageBox)
from reportlab.pdfgen.canvas import Canvas
from src.model import Siamese
from src.data import ROOT, CACHE, load, preprocess

RESULT=ROOT/"results"
REPORT=json.loads((RESULT/"metrics.json").read_text())
THRESHOLD=REPORT["chosen"]["threshold"]


def model():
    torch.set_num_threads(2)
    net=Siamese()
    net.load_state_dict(torch.load(RESULT/"model.pt",map_location="cpu",weights_only=True))
    return net.eval()


@torch.inference_mode()
def compare(net,a,b):
    images=torch.from_numpy(np.stack([a,b])).float()[:,None]/255
    return float(net(images[:1],images[1:]).sigmoid().item())


def read_history(file):
    """A missing or damaged history file must not stop the app from opening."""
    try:rows=json.loads(file.read_text())
    except (OSError,ValueError):return []
    if not isinstance(rows,list):return []
    return [e for e in rows if isinstance(e,dict) and isinstance(e.get("score"),(int,float))
            and all(isinstance(e.get(k),str) for k in ("time","source","decision"))]


def pdf(path,entry):
    c=Canvas(str(path),pagesize=(595,842))
    c.setTitle("SignGuard comparison")
    c.setFillColorRGB(.02,.23,.22)
    c.rect(0,700,595,142,fill=1,stroke=0)
    c.setFillColorRGB(1,1,1)
    c.setFont("Helvetica-Bold",30)
    c.drawString(45,765,"SignGuard")
    c.setFont("Helvetica",12)
    c.drawString(46,733,"Computer Vision   /   Signature comparison")
    c.drawImage(str(ROOT/"assets/mark.png"),470,732,74,74,mask="auto")
    c.setAuthor("SignGuard")
    c.setFillColorRGB(.08,.16,.21)
    lines=[("Comparison time",entry["time"]),("Input",entry["source"]),
           ("Model similarity",f"{entry['score']:.2%}"),("Validation threshold",f"{THRESHOLD:.0%}"),
           ("Review signal",entry["decision"])]
    for i,(key,value) in enumerate(lines):
        c.setFont("Helvetica",12)
        c.drawString(45,638-i*47,key)
        c.setFont("Helvetica-Bold",13)
        c.drawRightString(545,638-i*47,value)
    c.setFont("Helvetica-Bold",15)
    c.drawString(45,361,"Interpretation")
    c.setFont("Helvetica",11)
    for i,s in enumerate(["This is a model score on two images. It does not establish identity.",
                          "Review the original documents and supporting evidence independently.",
                          "The CEDAR test set contained 4,416 pairs from eight target writers.",
                          "453 imitations crossed the threshold and 305 genuine pairs fell below it.",
                          "No signature images, subject names or input paths are stored in this report."]):
        c.drawString(45,328-i*21,s)
    c.setStrokeColorRGB(.75,.84,.83)
    c.line(45,91,550,91)
    c.setFillColorRGB(.02,.32,.28)
    c.setFont("Helvetica-Bold",10)
    c.drawString(45,69,"SignGuard")
    c.setFont("Helvetica",10)
    c.drawRightString(550,69,"Offline comparison   /   1 of 1")
    c.save()


class Desk(QMainWindow):
    def __init__(self, history=None):
        super().__init__()
        for font in ("segoeui.ttf","segoeuib.ttf"):
            path=Path("C:/Windows/Fonts")/font
            if path.exists():QFontDatabase.addApplicationFont(str(path))
        self.net=model()
        self.file=history or Path.home()/".signguard"/"history.json"
        self.rows=read_history(self.file)
        self.images=[None,None]
        self.views=[]
        self.captions=[]
        self.entry=None
        self.dark=True
        self.source="Local files"
        self.setWindowTitle("SignGuard")
        self.setWindowIcon(QIcon(str(ROOT/"assets/mark.png")))
        self.resize(1030,780)
        core=QWidget()
        self.setCentralWidget(core)
        layout=QVBoxLayout(core)
        layout.setContentsMargins(32,22,32,24)
        layout.setSpacing(13)
        def line():
            box=QHBoxLayout()
            layout.addLayout(box)
            return box
        def text(s,role=""):
            item=QLabel(s)
            item.setObjectName(role)
            return item
        def button(s,func,primary=False):
            item=QPushButton(s)
            item.setCursor(Qt.PointingHandCursor)
            item.setObjectName("primary" if primary else "button")
            item.clicked.connect(func)
            return item
        header=line()
        symbol=QLabel()
        symbol.setPixmap(QPixmap(str(ROOT/"assets/mark.png")).scaledToWidth(42,Qt.SmoothTransformation))
        header.addWidget(symbol)
        header.addWidget(text("SignGuard","brand"))
        header.addWidget(text("Offline signature comparison","muted"))
        header.addStretch()
        self.mode=button("Light theme",self.toggle)
        header.addWidget(self.mode)
        title=line()
        title.addWidget(text("Compare two signatures","heading"))
        title.addStretch()
        self.demo=QComboBox()
        self.demo.addItems(["Choose a CEDAR example","Two genuine samples","Genuine and imitation","False acceptance example"])
        self.demo.setEnabled(CACHE.exists())
        if not CACHE.is_file():
            self.demo.setToolTip("See data/README.md to enable examples. Local scans work offline.")
        self.demo.activated.connect(self.example)
        title.addWidget(self.demo)
        layout.addWidget(text("Select two scans. Both previews show the normalized ink used by the network.","muted"))
        cards=line()
        cards.setSpacing(18)
        for i,caption in enumerate(["01    REFERENCE","02    CANDIDATE"]):
            card=QFrame()
            card.setObjectName("card")
            box=QVBoxLayout(card)
            box.setContentsMargins(19,14,19,14)
            box.addWidget(text(caption,"accent"))
            view=text("No image selected","paper")
            view.setAlignment(Qt.AlignCenter)
            view.setMinimumSize(300,153)
            self.views.append(view)
            box.addWidget(view)
            cap=text("PNG, JPEG or BMP","muted")
            self.captions.append(cap)
            box.addWidget(cap)
            box.addWidget(button("Choose image",lambda checked=False,index=i:self.pick(index)))
            cards.addWidget(card,1)
        actions=line()
        self.go=button("Run comparison",self.evaluate,True)
        self.go.setEnabled(False)
        self.download=button("Export PDF",self.export)
        self.download.setEnabled(False)
        actions.addWidget(self.go)
        actions.addWidget(self.download)
        actions.addStretch()
        actions.addWidget(text(f"Validation threshold    {THRESHOLD:.0%}","muted"))
        result=line()
        self.score=text("—","heading")
        self.status=text("Waiting for two images","accent")
        result.addWidget(self.score)
        result.addSpacing(12)
        result.addWidget(self.status)
        result.addStretch()
        layout.addWidget(text("Use the score as a review signal only. It cannot establish identity or legal authenticity.","muted"))
        layout.addWidget(text("Recent comparisons    /    saved locally without images","accent"))
        self.log=QListWidget()
        self.log.setMinimumHeight(85)
        layout.addWidget(self.log,1)
        self.render_log()
        self.theme()

    def toggle(self):
        self.dark=not self.dark
        self.mode.setText("Light theme" if self.dark else "Dark theme")
        self.theme()

    def theme(self):
        bg,fg,card,border,muted,green=("#0a1319","#f0f6fa","#11232b","#29404a","#a8b9c5","#73e3bd") if self.dark else ("#f3f8fa","#122630","#ffffff","#c5d7df","#4a6370","#006b50")
        self.setStyleSheet(f"""
        QWidget{{color:{fg};font:14px 'Segoe UI'}}
        QMainWindow,QComboBox QAbstractItemView{{background:{bg}}}
        QFrame#card,QListWidget,QPushButton,QComboBox{{background:{card};border:1px solid {border};border-radius:9px}}
        QPushButton,QComboBox{{padding:9px 16px;font-weight:600}} QPushButton:hover{{border-color:{green}}}
        QPushButton#primary{{background:#69eab7;color:#09221e}}
        QPushButton:disabled,QPushButton#primary:disabled{{background:{card};color:{muted}}}
        QLabel#brand{{font:bold 22px 'Segoe UI';color:{green}}} QLabel#heading{{font:bold 30px 'Segoe UI'}}
        QLabel#muted{{color:{muted}}} QLabel#accent{{color:{green};font:bold 14px 'Segoe UI'}}
        QLabel#paper{{color:#4a6570;background:#fafcfc;border-radius:6px}}
        QListWidget::item{{padding:7px 12px}} QMessageBox{{background:{bg}}}
        """)

    def set_image(self,i,arr,caption):
        self.images[i]=arr
        paper=np.ascontiguousarray(255-arr)
        img=QImage(paper.data,96,48,96,QImage.Format_Grayscale8).copy()
        self.views[i].setPixmap(QPixmap.fromImage(img).scaled(300,150,Qt.KeepAspectRatio,Qt.SmoothTransformation))
        self.captions[i].setText(caption)
        self.go.setEnabled(all(a is not None for a in self.images))
        self.entry=None
        self.download.setEnabled(False)
        self.score.setText("—")
        self.status.setText("Ready to compare" if self.go.isEnabled() else "Waiting for two images")

    def pick(self,index):
        path,_=QFileDialog.getOpenFileName(self,"Choose scan","","Images (*.png *.jpg *.jpeg *.bmp)")
        if not path:return
        try:
            arr=preprocess(Path(path).read_bytes())
        except Exception as exc:
            QMessageBox.warning(self,"Unable to read image",str(exc))
            return
        self.demo.setCurrentIndex(0)
        self.source="User-selected comparison"
        self.set_image(index,arr,Path(path).name[:38])

    def example(self,n):
        if not n:return
        try:
            images, labels, writers, samples, _ = load()
            selected = []
            for label, sample in [(0,1), {1:(0,2),2:(1,1),3:(1,2)}[n]]:
                mask = (writers == 2) & (labels == label) & (samples == sample)
                scan = images[mask][0]
                if scan.shape != (48, 96) or scan.dtype != np.uint8:
                    raise ValueError("Invalid scan format")
                kind = "Imitation" if label else "Genuine"
                selected.append((scan, f"CEDAR 02   /   {kind}   {sample}"))
        except (OSError, ValueError, IndexError, KeyError, EOFError, TypeError, BadZipFile):
            self.demo.setCurrentIndex(0)
            QMessageBox.warning(self, "Example unavailable",
                                "Rebuild the CEDAR cache using data/README.md or choose local images.")
            return
        self.source="CEDAR example"
        for i, (scan, caption) in enumerate(selected):
            self.set_image(i, scan, caption)

    def evaluate(self):
        value=compare(self.net,*self.images)
        decision="Above threshold" if value>=THRESHOLD else "Below threshold"
        self.score.setText(f"{value:.1%}")
        self.status.setText(decision+"   /   Review required")
        self.entry=dict(time=datetime.now().isoformat(timespec="seconds"),score=value,
                        decision=decision,source=self.source)
        self.download.setEnabled(True)
        self.rows=[self.entry,*self.rows][:50]
        self.render_log()
        try:
            self.file.parent.mkdir(exist_ok=True,parents=True)
            self.file.write_text(json.dumps(self.rows,indent=2))
        except OSError:
            QMessageBox.warning(self,"History unavailable",
                                "The comparison is ready, but the local history could not be saved.")

    def render_log(self):
        self.log.clear()
        for e in self.rows:
            self.log.addItem(f"{e['time'].replace('T','   ')}       {e['source']}       {e['score']:.1%}       {e['decision']}")
        if not self.rows:self.log.addItem("Your first result will appear here.")

    def export(self):
        path,_=QFileDialog.getSaveFileName(self,"Export report","SignGuard.pdf","PDF (*.pdf)")
        if path and self.entry:
            try:pdf(path,self.entry)
            except OSError as exc:QMessageBox.warning(self,"Cannot save",str(exc))


if __name__=="__main__":
    app=QApplication(sys.argv)
    desk=Desk()
    desk.show()
    sys.exit(app.exec())
