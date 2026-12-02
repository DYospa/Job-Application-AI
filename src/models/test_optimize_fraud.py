import numpy as np
from optimize_fraud import threshold_for_recall

def test_recall_policy():
    y=np.array([1,0,1,0,1]); p=np.array([.9,.8,.7,.6,.5]); t=threshold_for_recall(y,p,.85)
    assert t==.5

def test_precision_preference():
    y=np.array([1,1,0,0]); p=np.array([.9,.8,.7,.6]); assert threshold_for_recall(y,p)==.8
