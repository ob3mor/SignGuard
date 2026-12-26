import json,os,unittest,tempfile
from unittest.mock import patch
from io import BytesIO
from pathlib import Path
from PIL import Image,ImageDraw
os.environ['QT_QPA_PLATFORM']='offscreen'
from app import QApplication,Desk,pdf,compare,CACHE,ROOT
from src.train import pairs,metrics,scores
from src.data import load,preprocess
from app import REPORT,THRESHOLD
import torch


class TestDesk(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([])
        cls.temp=tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.file=Path(cls.temp.name)/"log.json"

    @unittest.skipUnless(CACHE.is_file(),"Prepare CEDAR to test the three examples")
    def test_sample(self):
        d=Desk(self.file)
        d.show()
        self.app.processEvents()
        for i,expected in [(1,0.98689),(2,0.12812),(3,0.91837)]:
            d.example(i)
            self.assertFalse(d.download.isEnabled())
            d.evaluate()
            self.assertAlmostEqual(d.entry["score"],expected,places=4)
            self.assertAlmostEqual(d.entry["score"],compare(d.net,*reversed(d.images)),places=5)
            self.assertTrue(d.download.isEnabled())
        pdf(Path(self.temp.name)/"demo.pdf",d.entry)
        self.assertTrue((Path(self.temp.name)/"demo.pdf").read_bytes().startswith(b"%PDF"))
        self.assertEqual(len(Desk(self.file).rows),3)
        d.toggle()
        self.assertFalse(d.dark)
        d.close()

    def test_damaged_history(self):
        file=Path(self.temp.name)/"damaged.json"
        good=dict(time="2026-01-01T10:00:00",source="CEDAR example",score=.5,decision="Below threshold")
        for body,count in [("",0),("{bad",0),("{}",0),(json.dumps([{"a":1},good]),1)]:
            file.write_text(body)
            self.assertEqual(len(Desk(file).rows),count)

    def test_scan_background(self):
        def scan(mode,paper,ink):
            image=Image.new(mode,(600,300),paper)
            ImageDraw.Draw(image).line([(60,200),(200,60),(300,240),(540,90)],fill=ink,width=8)
            raw=BytesIO()
            image.save(raw,"PNG")
            return raw.getvalue()
        normal=preprocess(scan("RGB","white","black"))
        transparent=preprocess(scan("RGBA",(0,0,0,0),(0,0,0,255)))
        self.assertTrue((normal==transparent).all())
        for paper,ink in [("black","white"),((150,150,150),"black")]:
            with self.assertRaisesRegex(ValueError,"light paper"):
                preprocess(scan("RGB",paper,ink))

    def test_local_comparison_without_dataset(self):
        folder=Path(self.temp.name)
        with patch("app.CACHE",folder/"absent.npz"):
            d=Desk(folder/"local.json")
        self.assertFalse(d.demo.isEnabled())
        for index in (0,1):
            image=Image.new("L",(220,100),255)
            ImageDraw.Draw(image).line([(15,60),(90,10+index*8),(200,75)],fill=0,width=4)
            path=folder/f"private-{index}.png"
            image.save(path)
            with patch("app.QFileDialog.getOpenFileName",return_value=(str(path),"")):
                d.pick(index)
            self.assertEqual(d.go.isEnabled(),bool(index))
        d.evaluate()
        self.assertNotIn("private-",d.file.read_text())
        self.assertAlmostEqual(d.entry["score"],compare(d.net,*reversed(d.images)),places=5)
        report=folder/"local.pdf"
        with patch("app.QFileDialog.getSaveFileName",return_value=(str(report),"")):
            d.export()
        self.assertTrue(report.read_bytes().startswith(b"%PDF"))
        d.set_image(0,d.images[1],"Replacement")
        self.assertIsNone(d.entry)
        self.assertFalse(d.download.isEnabled())
        d.close()

    def test_unavailable_history(self):
        d=Desk(Path(self.temp.name))
        d.images=[torch.zeros(48,96,dtype=torch.uint8).numpy()]*2
        with patch("app.QMessageBox.warning") as warning:
            d.evaluate()
            warning.assert_called_once()
        self.assertTrue(d.download.isEnabled())
        self.assertEqual(d.log.count(),1)
        d.close()

    def test_broken_example(self):
        d=Desk(self.file)
        with patch("app.load",side_effect=ValueError("Unexpected dataset cache")), \
             patch("app.QMessageBox.warning") as warning:
            d.example(1)
            warning.assert_called_once()
        self.assertFalse(d.go.isEnabled())
        d.close()

    @unittest.skipUnless(CACHE.is_file(),"Prepare CEDAR to reproduce test scores")
    def test_metrics(self):
        images,y,w,_,parts=load()
        p=pairs(parts["test"],w,y)
        self.assertEqual(len(p),4416)
        self.assertTrue((w[p[:,0]]==w[p[:,1]]).all())
        pred=scores(Desk(self.file).net,torch.from_numpy(images).float()[:,None]/255,p)
        self.assertEqual(metrics(p,pred,THRESHOLD),REPORT["test"])
