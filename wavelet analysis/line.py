import numpy as np
import scipy.integrate as integrate

# Parametreler
tlife = 0.8
tr = 1.3
w = 2050.0
nw = 600
cmtops = 0.188365156731

with open("freq.99.dat", "r") as file:
    numbers = list(map(float, file.read().split()))
average = sum(numbers) / len(numbers)


w0 = average
# Veri dosyasını oku
data = np.loadtxt("u4ffcf_fit.99.dat")  # (nn, 2) boyutlu: [zaman, ffcf değeri]
time = data[:, 0]
ffcf_values = data[:, 1]

dt = time[1] - time[0]  # Zaman adımı
nn = len(time)

# g1t ve g2t hesaplama
g2t = 0.0
g1t_values = np.zeros(nn)
g2t_values = np.zeros(nn)

for ii in range(nn):
    g1t = np.sum(ffcf_values[:ii+1]) * dt
    g1t_values[ii] = g1t
    g2t += g1t * dt
    g2t_values[ii] = g2t * (cmtops**2)

# Fint fonksiyonunu hesapla
fint = np.exp(-g2t_values) * np.exp(-time / (2.0 * tlife) - time /( tr* 3.0))

# Fourier Transformu için fonksiyon
def spectraf(w, w0, lags, dt):
    t_vals = np.arange(lags) * dt
    return np.exp(-1j * (w - w0) * cmtops * t_vals)

# Spektrum hesaplama
frequencies = np.arange(w, w + nw, 1.0)
intensities = np.zeros(nw)

for ii, freq in enumerate(frequencies):
    fcom = spectraf(freq, w0, nn, dt)
    intensity = 2.0 * np.real(np.dot(fint, fcom)) * dt
    if np.isnan(intensity):  # NaN kontrolü
        print(f"NaN found at index {ii}, frequency {freq}")
        break
    intensities[ii] = intensity

# Spektrum dosyaya kaydet
np.savetxt("u4spec99.dat", np.column_stack((frequencies, intensities)))

