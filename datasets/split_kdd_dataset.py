import os
import numpy as np
import argparse
from scipy.signal import savgol_filter

parser = argparse.ArgumentParser(description="Split the time series to batches")
parser.add_argument("-l", "--length", default=6, type=int)
parser.add_argument("-d", "--dataset", default="LEMMA", type=str)
parser.add_argument("-s", "--system", default="Product_Review", type=str)
parser.add_argument("-n", "--datanum", type=str)

args = parser.parse_args()

# Define the paths
data_dir = os.path.join(f"/workspace/LPAD/datasets/KDD_data/{args.dataset}/{args.system}/{args.datanum}")
output_dir = data_dir
length = args.length

# Load data.npz
for data_type in ['train', 'val', 'test']:
    data = np.load(os.path.join(data_dir, f'{data_type}_data.npy'))
    xt = data
    new_shape = (xt.shape[0] - length + 1, length, xt.shape[1])
    xt_reshaped = np.lib.stride_tricks.sliding_window_view(xt, length, 0).transpose(0, 2, 1)
    np.save(os.path.join(output_dir, f"{data_type}_data_bs{length}"), xt_reshaped)
