import os,unittest,tempfile
from pathlib import Path
os.environ['QT_QPA_PLATFORM']='offscreen'
from app import QApplication,Desk,pdf,compare,CACHE,ROOT
from src.train import pairs,metrics,scores
from src.data import load
from app import REPORT,THRESHOLD
import torch


@unittest.skipUnless(CACHE.is_file(),"Download CEDAR to test the complete app")
class TestDesk(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([])
        cls.temp=tempfile.TemporaryDirectory()
        cls.file=Path(cls.temp.name)/"log.json"

    def test_sample(self):
        d=Desk(self.file)
        d.show()
        self.app.processEvents()
        for i in [1,2]:
            d.example(i)
            self.assertFalse(d.download.isEnabled())
            d.evaluate()
            self.assertAlmostEqual(d.entry["score"],compare(d.net,*reversed(d.images)),places=5)
            self.assertTrue(d.download.isEnabled())
        pdf(Path(self.temp.name)/"demo.pdf",d.entry)
        self.assertTrue((Path(self.temp.name)/"demo.pdf").read_bytes().startswith(b"%PDF"))
        self.assertEqual(len(Desk(self.file).rows),2)
        d.toggle()
        self.assertFalse(d.dark)
        d.close()

    def test_metrics(self):
        images,y,w,_,parts=load()
        p=pairs(parts["test"],w,y)
        self.assertEqual(len(p),4416)
        self.assertTrue((w[p[:,0]]==w[p[:,1]]).all())
        pred=scores(Desk(self.file).net,torch.from_numpy(images).float()[:,None]/255,p)
        self.assertEqual(metrics(p,pred,THRESHOLD),REPORT["test"])
