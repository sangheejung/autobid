import numpy as np
import torch
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bidding_train_env.baseline.iql.train_iql import run_iql

torch.manual_seed(1)
np.random.seed(1)

if __name__ == "__main__":
    path=input("Data path:")
    run_iql(path)
