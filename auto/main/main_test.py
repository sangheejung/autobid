import numpy as np
import torch
import os
import sys
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from run.run_evaluate import run_test

torch.manual_seed(1)
np.random.seed(1)

if __name__ == "__main__":
    start=round(time.time(),3)
    budgets=[4000,3000,6000,1500,4000]
    cpas=[4,6,3,9,12]
    cats=[0,2,5,0,4]
    # budgets=[4000]
    # cpas=[5]
    # cats=[0]
    # budgets=[500,3000,2000,6000,1500,800,4000,5000,2500,3000]
    # cpas=[7,8,10,5,9,7,13,5,6,8]
    # cats=[3,2,5,1,4,2,0,0,5,1]
    for i in range(len(budgets)):
        sc=0
        for p in range(7,11):
            b,cpa,cat=budgets[i],cpas[i],cats[i]
            s=run_test(b,cpa,cat,p)
            sc+=s
            print("TEST",i, (b,cpa,cat,p),":",s)
        print( "\nAVG SCORE:",(b,cpa,cat),sc/4)
    end=round(time.time(),3)
    # print( "\nAVG SCORE:",sc/len(budgets), end-start)