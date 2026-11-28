import unittest
import numpy as np
import pandas as pd
import torch
from data import features
from model import AuthModel, ContinuousPolicy
from train import metrics

class Checks(unittest.TestCase):
    def test_rollover(self):
        frame=pd.DataFrame([
            [0.,'keydown',1,0,0],[.05,'keydown',2,0,0],
            [.1,'keyup',1,0,0],[.15,'keyup',2,0,0]],columns=['time','event','key','xpos','ypos'])
        k,m,km,mm=features(frame)
        self.assertAlmostEqual(float(k[1,2]),-.05,places=5)
        self.assertEqual(int(km.sum()),2)
        self.assertFalse(mm.any())
    def test_padding_and_missing(self):
        torch.manual_seed(4);torch.set_num_threads(2)
        model=AuthModel(4,8).eval()
        k=torch.randn(2,12,4);m=torch.randn(2,12,8)
        km=torch.zeros(2,12,dtype=torch.bool);km[:,:4]=True
        mm=km.clone();mm[0]=False
        with torch.no_grad():
            before=model(k,m,km,mm)
            k[:,4:]=999;m[~mm]=999
            after=model(k,m,km,mm)
        self.assertTrue(torch.isfinite(before).all())
        self.assertTrue(torch.allclose(before,after,atol=1e-5))
        with self.assertRaises(ValueError):model(k,m,km&False,mm&False)
    def test_metrics_and_policy(self):
        r=metrics(np.array([0,0,1,1]),np.array([.1,.2,.8,.9]),.5)
        self.assertEqual(r['accuracy'],1);self.assertEqual(r['FAR'],0)
        p=ContinuousPolicy(.5)
        self.assertEqual(p.update(None),'insufficient_evidence')
        p.update(.1);p.update(.1)
        self.assertEqual(p.update(.1),'step_up_authentication')

if __name__=='__main__':unittest.main()
