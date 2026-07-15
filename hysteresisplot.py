from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from cycler import cycler
from scipy.ndimage import convolve

def moving_average(x: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return x
    
    kernel = np.ones(window) / window
    
    return convolve(x, kernel, mode='wrap')

def plot_curve(file_path):
    title = str(file_path)[4:10]
    print(f"=== Reading: {title} ===")
    df = pd.read_csv(file_path, skiprows=18, skipinitialspace=True)

    h = df[df.columns[1]]
    b = df[df.columns[3]]

    hs = np.array_split(h, 7)
    bs = np.array_split(b, 7)

    avg_h = np.mean(hs, axis=0)
    avg_b = np.mean(bs, axis=0)

    smoothed_avg_h = moving_average(avg_h, 500);
    smoothed_avg_b = moving_average(avg_b, 500);

    plt.plot(smoothed_avg_h, smoothed_avg_b, label=title)

cmap = plt.get_cmap('rainbow')
colors = [cmap(i / (7 - 1)) for i in range(7)]
plt.rcParams['axes.prop_cycle'] = cycler(color=colors)

dir = Path("csv")
csv_files = [file for file in dir.iterdir() if file.suffix == ".csv"]
for file in sorted(csv_files):
    if file.suffix == ".csv":
        plot_curve(file)

plt.legend()

# plt.title("Hysteresis Loops for Varying Currents")
plt.xlabel("H max (V)")
plt.ylabel("B (100mV)")
plt.show()