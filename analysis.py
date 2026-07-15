import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter, find_peaks
from scipy.optimize import curve_fit

def shoelace_area(x, y):
    return 0.5 * np.abs(
        np.sum(x * np.roll(y, -1) - y * np.roll(x, -1))
    )


def loop_areas_from_x_extrema(A, P, phi, C, x, y):

    indices = np.arange(len(x))
    x = np.asarray(x)
    y = np.asarray(y)

    def extrema_indices(N, P, phi):
        k = np.arange(-1000, 1000)
        x = (P / (2*np.pi)) * (np.pi/2 - phi + k*np.pi)
        x = x[(x >= 0) & (x < N)]
        return np.unique(np.round(x).astype(int))

    extrema = extrema_indices(len(y), P, phi)
    areas = []
    # need max -> min -> max
    print("extrema are", extrema, "count", len(extrema))
    for i in range(0, len(extrema) - 2, 2):
    
        i0 = extrema[i]
        i1 = extrema[i + 1]
        i2 = extrema[i + 2]

        xs = x[i0:i2 + 1]
        ys = y[i0:i2 + 1]

        area = shoelace_area(xs, ys)
        print(area)
        areas.append(area)

    return np.array(areas), extrema

data = np.loadtxt(
    "csv/1.100A data.csv",
    delimiter=",",
    skiprows=20
)

H = data[:, 1]
B = data[:, 3]

eps = 0.01
mask = np.where(np.abs(H) < eps)[0]

gaps = np.diff(mask)
n = len(np.where(gaps > 50)[0])
Hmax = (max(H) - min(H))/2

print("H max =", Hmax)

print("N intercepts =", n)
print("Mean B =", np.mean(np.abs(B[mask])))
print("Std B =", np.std(np.abs(B[mask]), ddof=1))

htemp=B
B=H
H=htemp

print("Deviation in Hmax", (max(H) + min(H))/2)
Habs = np.abs(H)
mask = (Habs[1:-1] < Habs[:-2]) & (Habs[1:-1] < Habs[2:])
mask = np.r_[False, mask, False]

indices = np.where(mask)[0] + 1

x = np.arange(len(H))

y = np.array(H)
y = y - np.mean(y)

fft = np.fft.rfft(y)
freqs = np.fft.rfftfreq(len(y), d=1)

peak = freqs[np.argmax(np.abs(fft[1:])) + 1]
P= 1 / peak
print(P)

# design matrix: sin, cos, constant
X = np.column_stack([
    np.sin(2*np.pi*x / P),
    np.cos(2*np.pi*x / P),
    np.ones_like(x)
])

# least squares solve
a, b, C = np.linalg.lstsq(X, H, rcond=None)[0]

# derived amplitude and phase
A = np.sqrt(a**2 + b**2)
phi = np.arctan2(b, a)

print("Amplitude:", A)
print("Phase:", phi)
print("Offset:", C)

# reconstructed fit
H_fit = a*np.sin(2*np.pi*x / P) + b*np.cos(2*np.pi*x / P) + C
plt.plot(x, H, '.', label='data')
plt.plot(x, H_fit, '-', label='fit')
plt.legend()
plt.show()

def sine_zero_indices(P, phi, N):
    ks = np.arange(
        np.ceil(phi / np.pi),
        np.floor(2*N / P + phi / np.pi) + 1
    ).astype(int)

    x = (P / 2) * (ks - phi / np.pi)

    # round to nearest integer index
    x_int = np.rint(x).astype(int)

    # keep valid range
    x_int = x_int[(x_int >= 0) & (x_int <= N)]

    return np.unique(x_int)

#mask = sine_zero_indices(P, phi, len(H))
eps = 0.01
mask = np.where(np.abs(H) < eps)[0]
print(len(mask), mask, H[mask], B[mask])

areas, extrema = loop_areas_from_x_extrema(A, P, phi, C, H, B)

print("N loops =", len(areas))
print("Mean area =", np.mean(areas))
print("Std area =", np.std(areas, ddof=1))
print("Max B =", np.max(B))

plt.figure()
plt.plot(np.arange(len(areas)), areas, "o")
plt.xlabel("Loop number")
plt.ylabel("Area")
plt.show()

