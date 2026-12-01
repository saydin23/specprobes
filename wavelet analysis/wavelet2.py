#!/usr/bin/env python3

"""
Wavelet (CWT) estimate of the instantaneous stretching frequency and the
frequency-frequency correlation function (FFCF) from a dipole trajectory.

Same wavelet analysis as wavelet.py. The FFCF part follows un4.py:
  - biased autocovariance (same as statsmodels acovf), not normalized (cm^-2)
        a0*cos(g0*t)*exp(-t/t0) + a1*exp(-t/t1) + a2*exp(-t/t2) + c
    with the same initial guess and bounds
  - fit from 0.005 to 8 ps, log-scale plot up to 5 ps
Note: the wavelet averages over ~0.27 ps (sigma_t), so features of the
FFCF faster than that (e.g. the cosine term) are not resolved.

The CWT does not give a frequency directly. The instantaneous frequency is
taken as the position of the power maximum (the "ridge") inside the band,
refined between grid points by Gaussian (log-parabola) interpolation.

Edge frames: by default all frames are used for the FFCF (--edge-factor 0).
Frames within 3 wavelet widths of the trajectory ends are distorted by edge
effects; they are marked in the CSV (edge_affected) and can be removed with
--edge-factor 3.

Input:
    dipo1.dat ... dipo5.dat (three columns: mu_x, mu_y, mu_z)
    Joined in numerical order into one continuous trajectory.

Outputs (prefix "wavelet_" so INM results such as ffcf.129.dat are kept):
    wavelet_spectrum.npz / .png
    wavelet_frequency_trajectory.csv / .png
    wavelet_ffcf.dat        time_ps, FFCF (cm^-2)
    wavelet_ffcf_fit.dat    time_ps, fitted FFCF
    wavelet_param.dat       fit parameters
    wavelet_ffcf_log.png

Units:
    Time: ps
    Frequency: cm^-1
"""

import argparse
import os
import glob
import re

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy import fft as sfft
from scipy.optimize import curve_fit
from scipy.signal import correlate

# Speed of light: 1 cm^-1 = 0.0299792458 THz (ps^-1)
THZ_PER_CM = 0.0299792458


# ------------------------------------------------------------
# 1. Read and join the dipole files in order
# ------------------------------------------------------------

def file_number(name):
    """Number in the file name, used for ordering (dipo10 after dipo9)."""
    numbers = re.findall(r"\d+", name)
    return int(numbers[-1]) if numbers else -1


def read_dipoles(filenames):

    filenames = sorted(filenames, key=file_number)

    if not filenames:
        raise ValueError("No input files found.")

    segments = []

    for name in filenames:

        data = np.loadtxt(name, comments="#")

        if data.ndim != 2 or data.shape[1] != 3:
            raise ValueError(
                f"{name}: must contain exactly three columns "
                "(mu_x, mu_y, mu_z)."
            )

        if not np.all(np.isfinite(data)):
            raise ValueError(f"{name}: contains NaN or infinite values.")

        segments.append(data)
        print(f"  {name}: {len(data)} frames")

    # Check that the joins look like ordinary frame-to-frame steps.
    steps = np.concatenate([
        np.linalg.norm(np.diff(seg, axis=0), axis=1) for seg in segments
    ])
    limit = np.percentile(steps, 99.9)

    for i in range(len(segments) - 1):
        jump = np.linalg.norm(segments[i + 1][0] - segments[i][-1])
        if jump > limit:
            print(
                f"  Warning: jump of {jump:.4f} between {filenames[i]} and "
                f"{filenames[i + 1]} is larger than 99.9% of normal steps. "
                "Check that the segments are consecutive."
            )

    return np.concatenate(segments, axis=0), filenames


# ------------------------------------------------------------
# 2. Continuous wavelet transform (analytic Morlet, FFT based)
# ------------------------------------------------------------

def morlet_omega0(fmin_cm, fmax_cm, freq_res_cm):
    """
    Morlet parameter omega0 (= 2*pi * number of cycles per time-width).

    For a Morlet wavelet at frequency f, the spectral width is
    sigma_f = f / omega0 and the time width is sigma_t = 1 / (2*pi*sigma_f).
    omega0 is chosen so that sigma_f = freq_res_cm at the band centre.
    """
    f_center = 0.5 * (fmin_cm + fmax_cm)
    return f_center / freq_res_cm


def calculate_wavelet(
    dipole,
    dt_ps,
    fmin_cm,
    fmax_cm,
    nfreq,
    omega0,
    chunk=32,
):

    nframes = len(dipole)

    if dt_ps <= 0:
        raise ValueError("The time step must be positive.")

    if not 0 < fmin_cm < fmax_cm:
        raise ValueError("Require 0 < fmin < fmax.")

    nyquist_cm = 0.5 / dt_ps / THZ_PER_CM
    if fmax_cm >= nyquist_cm:
        raise ValueError(
            f"fmax ({fmax_cm} cm^-1) must be below the Nyquist frequency "
            f"({nyquist_cm:.1f} cm^-1) for dt = {dt_ps} ps."
        )

    # Remove the mean dipole so the static dipole does not dominate.
    dipole = dipole - np.mean(dipole, axis=0)

    time_ps = np.arange(nframes) * dt_ps
    freq_cm = np.linspace(fmin_cm, fmax_cm, nfreq)
    freq_thz = freq_cm * THZ_PER_CM

    # Scale (time width, ps) of the wavelet at each frequency.
    scales = omega0 / (2.0 * np.pi * freq_thz)

    # Zero-pad so the circular FFT does not wrap the two ends together.
    pad = int(np.ceil(6.0 * scales.max() / dt_ps))
    nfft = sfft.next_fast_len(nframes + pad)

    omega = 2.0 * np.pi * sfft.fftfreq(nfft, d=dt_ps)  # rad/ps
    signal_hat = sfft.fft(dipole, n=nfft, axis=0).T     # (3, nfft)

    # Power summed over x, y, z. float32 keeps memory moderate.
    power = np.zeros((nfreq, nframes), dtype=np.float32)

    positive = omega > 0

    for start in range(0, nfreq, chunk):

        s = scales[start:start + chunk, None]

        # Analytic Morlet in frequency space, peak height 2, so a sinusoid
        # of amplitude A gives |W| = A at every frequency.
        psi_hat = np.where(
            positive[None, :],
            2.0 * np.exp(-0.5 * (s * omega[None, :] - omega0) ** 2),
            0.0,
        )

        for component in range(3):
            coeff = sfft.ifft(
                signal_hat[component][None, :] * psi_hat,
                axis=1,
                workers=-1,
            )[:, :nframes]
            power[start:start + chunk] += (np.abs(coeff) ** 2).astype(
                np.float32
            )

    return time_ps, freq_cm, power, scales


# ------------------------------------------------------------
# 3. Save and plot time-dependent wavelet spectrum
# ------------------------------------------------------------

def save_wavelet_spectrum(time_ps, freq_cm, power, stride, valid):

    # Full matrix is large; keep every `stride`-th frame.
    np.savez_compressed(
        "wavelet_spectrum.npz",
        time_ps=time_ps[::stride],
        freq_cm=freq_cm,
        power=power[:, ::stride],
        valid=valid[::stride],
    )

    p = power[:, ::stride].astype(np.float64)
    power_db = 10.0 * np.log10(p / (p.max() + 1e-300) + 1e-12)

    t = time_ps[::stride]

    plt.figure(figsize=(10, 6))

    plt.imshow(
        power_db,
        aspect="auto",
        origin="lower",
        extent=[t[0], t[-1], freq_cm[0], freq_cm[-1]],
        cmap="viridis",
        vmin=-30,
        vmax=0,
        interpolation="nearest",
    )

    # Shade the edge regions that are discarded.
    t_valid = time_ps[valid]
    for x0, x1 in [(time_ps[0], t_valid[0]), (t_valid[-1], time_ps[-1])]:
        plt.axvspan(x0, x1, color="white", alpha=0.35, lw=0)
    plt.xlim(time_ps[0], time_ps[-1])

    plt.xlabel("Time (ps)")
    plt.ylabel(r"Frequency (cm$^{-1}$)")
    plt.title("Wavelet time-frequency spectrum")

    cbar = plt.colorbar()
    cbar.set_label("Relative wavelet power (dB)")

    plt.tight_layout()
    plt.savefig("wavelet_spectrum.png", dpi=300)
    plt.close()


# ------------------------------------------------------------
# 4. Extract instantaneous frequency (ridge) with sub-grid precision
# ------------------------------------------------------------

def extract_frequency_trajectory(time_ps, freq_cm, power, valid, affected):

    nfreq = len(freq_cm)
    if nfreq < 5:
        raise ValueError("Use at least 5 frequency grid points.")

    df = freq_cm[1] - freq_cm[0]

    peak = np.argmax(power, axis=0)
    at_edge = (peak == 0) | (peak == nfreq - 1)

    # Gaussian interpolation: fit a parabola to log(power) at the maximum
    # and its two neighbours, and take the vertex.
    i = np.clip(peak, 1, nfreq - 2)
    cols = np.arange(power.shape[1])

    y0 = np.log(power[i - 1, cols].astype(np.float64) + 1e-300)
    y1 = np.log(power[i, cols].astype(np.float64) + 1e-300)
    y2 = np.log(power[i + 1, cols].astype(np.float64) + 1e-300)

    denom = y0 - 2.0 * y1 + y2
    with np.errstate(divide="ignore", invalid="ignore"):
        shift = np.where(denom < 0, 0.5 * (y0 - y2) / denom, 0.0)
    shift = np.clip(shift, -0.5, 0.5)

    peak_frequency = freq_cm[i] + shift * df
    peak_frequency[at_edge] = freq_cm[peak[at_edge]]

    n_edge = np.count_nonzero(at_edge & valid)
    if n_edge:
        print(
            f"Warning: in {n_edge} of {np.count_nonzero(valid)} frames "
            f"({100.0 * n_edge / np.count_nonzero(valid):.2f}%) the maximum "
            "sits on the band edge. Consider widening --fmin/--fmax."
        )

    np.savetxt(
        "wavelet_frequency_trajectory.csv",
        np.column_stack([
            time_ps, peak_frequency, valid.astype(int),
            affected.astype(int), at_edge.astype(int),
        ]),
        delimiter=",",
        header="time_ps,frequency_cm-1,used_in_ffcf,edge_affected,at_band_edge",
        comments="",
        fmt=["%.4f", "%.4f", "%d", "%d", "%d"],
    )

    plt.figure(figsize=(10, 4))

    plt.plot(time_ps[valid], peak_frequency[valid], linewidth=0.3)
    plt.axhline(np.mean(peak_frequency[valid]), color="k", lw=0.8, ls="--")

    plt.xlabel("Time (ps)")
    plt.ylabel(r"Peak frequency (cm$^{-1}$)")
    plt.title("Instantaneous frequency (wavelet ridge)")

    plt.tight_layout()
    plt.savefig("wavelet_frequency_trajectory.png", dpi=300)
    plt.close()

    return peak_frequency


# ------------------------------------------------------------
# 5. Frequency-frequency correlation function (as Script_ffcf.py)
# ------------------------------------------------------------

def calculate_ffcf(frequency, dt_ps, max_lag_ps):
    """
    Unnormalized FFCF, C(t) = <dw(0) dw(t)> in cm^-2.

    Biased estimator (divide by N for every lag), identical to
    statsmodels acovf(freqs, fft=True, demean=True).
    """

    delta = frequency - np.mean(frequency)
    n = len(delta)

    variance = np.mean(delta ** 2)
    if variance <= 0:
        raise ValueError("Frequency fluctuations have zero variance.")

    acov = correlate(delta, delta, mode="full", method="fft")[n - 1:] / n

    nkeep = min(n, int(round(max_lag_ps / dt_ps)) + 1)
    time_lag_ps = np.arange(nkeep) * dt_ps

    return time_lag_ps, acov[:nkeep], variance


# ------------------------------------------------------------
# 6. FFCF fit with the same model
# ------------------------------------------------------------

def ffcf_model(t, a0, g0, t0, a1, t1, a2, t2, c):
    """Damped cosine + two exponentials + offset."""
    return (
        a0 * np.cos(g0 * t) * np.exp(-t / t0)
        + a1 * np.exp(-t / t1)
        + a2 * np.exp(-t / t2)
        + c
    )


PARAM_NAMES = ["a0", "g0", "t0", "a1", "t1", "a2", "t2", "c"]

# Initial guess and bounds as in ffcf model.
P0 = [7.0, 10.0, 0.5, 7.0, 0.01, 0.3, 8.0, 0.0]
BOUNDS = (
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0],
    [np.inf, 200.0, 10.0, np.inf, 0.2, np.inf, 100.0, np.inf],
)


def fit_ffcf(time_lag_ps, ffcf, fit_min_ps, fit_max_ps):

    mask = (time_lag_ps >= fit_min_ps) & (time_lag_ps <= fit_max_ps)

    if np.count_nonzero(mask) < 10:
        raise ValueError("Not enough FFCF points in the fitting interval.")

    try:
        parameters, covariance = curve_fit(
            ffcf_model,
            time_lag_ps[mask],
            ffcf[mask],
            p0=P0,
            bounds=BOUNDS,
        )
    except (RuntimeError, ValueError) as error:
        print(f"Fit failed: {error}")
        return None, None, None, np.nan

    fitted = ffcf_model(time_lag_ps, *parameters)

    residuals = ffcf[mask] - fitted[mask]
    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((ffcf[mask] - np.mean(ffcf[mask])) ** 2)
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

    # Warn when a parameter ends up on its bound (not well determined).
    for name, value, low, high in zip(PARAM_NAMES, parameters, *BOUNDS):
        if np.isclose(value, low, atol=1e-6) or np.isclose(value, high):
            print(f"Warning: fit parameter {name} = {value:.4g} is on its "
                  "bound and is not well determined.")

    return parameters, covariance, fitted, r_squared


# ------------------------------------------------------------
# 7. Save results and plot FFCF (log scale, as Script_ffcf.py)
# ------------------------------------------------------------

def save_ffcf(
    time_lag_ps, ffcf, fitted, parameters, covariance, r_squared,
    std_cm, fit_min_ps, fit_max_ps, sigma_t_ps, plot_max_ps, reference,
    reference_fit,
):

    np.savetxt("wavelet_ffcf.dat", np.column_stack([time_lag_ps, ffcf]))

    # Delta: rms frequency fluctuation, in cm^-1 and in rad/ps.
    delta_radps = 2.0 * np.pi * THZ_PER_CM * std_cm

    lines = [
        f"Delta = {std_cm:.4f} cm^-1 = {delta_radps:.4f} rad/ps "
        "(std of frequency)",
        f"fit range = [{fit_min_ps:.3f}, {fit_max_ps:.3f}] ps",
        f"wavelet time width sigma_t = {sigma_t_ps:.3f} ps",
    ]

    if parameters is not None:

        np.savetxt(
            "wavelet_ffcf_fit.dat", np.column_stack([time_lag_ps, fitted])
        )

        a0, g0, t0, a1, t1, a2, t2, c = parameters
        e = np.sqrt(np.diag(covariance))

        lines += [
            "model ( unnormalized FFCF in cm^-2):",
            "  a0*cos(g0*t)*exp(-t/t0) + a1*exp(-t/t1) "
            "+ a2*exp(-t/t2) + c",
            f"a0 = {a0:.6f}",
            f"gamma = {g0:.4f}",
            f"tau0 = {t0:.4f} ps",
            f"a1 = {a1:.6f}",
            f"tau1 = {t1:.4f} ps",
            f"a2 = {a2:.6f}",
            f"tau2 = {t2:.4f} ps",
            f"Offset (c) = {c:.6f}",
            "all parameters (value +/- std error):",
        ]
        lines += [
            f"  {name:3s} = {value:.5g} +/- {err:.3g}"
            for name, value, err in zip(PARAM_NAMES, parameters, e)
        ]
        lines += [
            f"C_fit(0) = {ffcf_model(0.0, *parameters):.4f}",
            f"R-squared = {r_squared:.5f}",
        ]
    else:
        lines.append("fit failed")

    with open("wavelet_param.dat", "w") as f:
        f.write("\n".join(lines) + "\n")

    print("\nFFCF results:")
    for line in lines:
        print("  " + line)

    # Plot.
    show = time_lag_ps <= plot_max_ps

    fig, ax = plt.subplots(figsize=(8, 4.5))

    # Each curve (and its fit) is normalized by its own C(0), so C(0) = 1.
    norm = ffcf[0]

    ax.plot(time_lag_ps[show], ffcf[show] / norm, "-", color="b",
            label="Wavelet")

    if parameters is not None:
        ax.plot(
            time_lag_ps[show], fitted[show] / norm, "--", color="r",
            label=rf"Wavelet fit: $\tau$ = ({parameters[4]:.2f}, "
                  rf"{parameters[6]:.2f}) ps",
        )

    # INM FFCF (e.g. u4ffcf.99.dat) and its fit, if present.
    if reference and os.path.exists(reference):
        ref = np.loadtxt(reference)
        ref_norm = ref[0, 1]
        keep = ref[:, 0] <= plot_max_ps
        ax.plot(ref[keep, 0], ref[keep, 1] / ref_norm, "-", color="g", lw=1,
                label="INM")

        if reference_fit and not os.path.exists(reference_fit):
            print(f"Warning: INM fit file {reference_fit} not found.")
        if reference_fit and os.path.exists(reference_fit):
            rf_ = np.loadtxt(reference_fit)
            keep = rf_[:, 0] <= plot_max_ps
            ax.plot(rf_[keep, 0], rf_[keep, 1] / ref_norm, "--",
                    color="darkgreen", lw=1, label="INM fit")

    ax.axvspan(0, sigma_t_ps, color="grey", alpha=0.2, lw=0,
               label="Wavelet time width")

    ax.set_xlim(0.0, plot_max_ps)
    ax.set_ylim(1e-2, 1.5)
    ax.set_yscale("log")
    ax.set_xlabel("Time (ps)")
    ax.set_ylabel("Normalized FFCF")
    ax.legend(loc="lower left", fontsize=9)

    fig.tight_layout()
    fig.savefig("wavelet_ffcf_log.png", dpi=200)
    plt.close(fig)


# ------------------------------------------------------------
# 8. Main program
# ------------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Wavelet ridge frequency and FFCF"
            "from consecutive dipole trajectory files."
        )
    )

    parser.add_argument(
        "--inputs", nargs="+", default=None,
        help="Dipole files (default: dipo*.dat). Joined in numerical order.",
    )
    parser.add_argument(
        "--dt", type=float, default=0.005,
        help="Time between frames in ps (default 0.005 = 1 fs x nsavc 5).",
    )
    parser.add_argument(
        "--fmin", type=float, default=2150.0,
        help="Lower edge of the stretching band, cm^-1 (default 2150).",
    )
    parser.add_argument(
        "--fmax", type=float, default=2300.0,
        help="Upper edge of the stretching band, cm^-1 (default 2300).",
    )
    parser.add_argument(
        "--df", type=float, default=0.5,
        help="Frequency grid spacing, cm^-1 (default 0.5).",
    )
    parser.add_argument(
        "--freq-res", type=float, default=20.0,
        help=(
            "Wavelet spectral width sigma_f at the band centre, cm^-1 "
            "(default 20). Smaller = sharper in frequency but blurrier "
            "in time."
        ),
    )
    parser.add_argument(
        "--fit-min", type=float, default=0.005,
        help="Start of the FFCF fit, ps (default 0.005, as Script_ffcf.py).",
    )
    parser.add_argument(
        "--fit-max", type=float, default=8.0,
        help="End of the FFCF fit, ps (default 8, as Script_ffcf.py).",
    )
    parser.add_argument(
        "--plot-max", type=float, default=5.0,
        help="Maximum FFCF lag shown in the plot, ps (default 5).",
    )
    parser.add_argument(
        "--reference", default="u4ffcf.99.dat",
        help="INM FFCF file to overlay (default u4ffcf.99.dat). "
             "Use '' for none.",
    )
    parser.add_argument(
        "--reference-fit", default="u4ffcf_fit.99.dat",
        help="INM fit file to overlay (default u4ffcf_fit.99.dat). "
             "Use '' for none.",
    )
    parser.add_argument(
        "--edge-factor", type=float, default=0.0,
        help=(
            "Frames within edge_factor * (largest wavelet width) of the "
            "trajectory ends are left out of the FFCF. Default 0 keeps all "
            "frames; 3 removes the frames distorted by edge effects."
        ),
    )
    parser.add_argument(
        "--save-stride", type=int, default=10,
        help="Keep every N-th frame in wavelet_spectrum.npz/png (default 10).",
    )

    args = parser.parse_args()

    files = args.inputs or glob.glob("dipo*.dat")

    print("Reading dipole files in this order:")
    dipole, files = read_dipoles(files)

    nframes = len(dipole)
    total_time_ps = (nframes - 1) * args.dt

    print(f"Number of frames: {nframes}")
    print(f"Time step: {args.dt:.6f} ps")
    print(f"Trajectory duration: {total_time_ps:.3f} ps")

    omega0 = morlet_omega0(args.fmin, args.fmax, args.freq_res)
    nfreq = int(round((args.fmax - args.fmin) / args.df)) + 1

    f_center = 0.5 * (args.fmin + args.fmax)
    sigma_t_ps = 1.0 / (2.0 * np.pi * args.freq_res * THZ_PER_CM)

    print(f"\nBand: {args.fmin:g}-{args.fmax:g} cm^-1, "
          f"{nfreq} points, spacing {args.df:g} cm^-1")
    print(f"Morlet omega0 = {omega0:.1f}")
    print(f"At {f_center:g} cm^-1: sigma_f = {args.freq_res:g} cm^-1, "
          f"sigma_t = {sigma_t_ps:.3f} ps")

    time_ps, freq_cm, power, scales = calculate_wavelet(
        dipole, args.dt, args.fmin, args.fmax, nfreq, omega0,
    )

    # Frames near the trajectory ends are distorted because the wavelet
    # runs off the data (cone of influence, 3 widths at the lowest freq).
    coi_ps = 3.0 * scales.max()
    affected = (time_ps < coi_ps) | (time_ps > time_ps[-1] - coi_ps)

    # Frames used for the FFCF: all of them unless --edge-factor > 0.
    edge_ps = args.edge_factor * scales.max()
    valid = (time_ps >= edge_ps) & (time_ps <= time_ps[-1] - edge_ps)

    print(f"Edge-affected region: {coi_ps:.3f} ps at each end "
          f"({np.count_nonzero(affected)} frames, marked in the CSV).")
    if args.edge_factor > 0:
        print(f"Removing {edge_ps:.3f} ps at each end "
              f"(--edge-factor {args.edge_factor:g}); "
              f"{np.count_nonzero(valid)} frames used.")
    else:
        print(f"Keeping all frames for the FFCF; "
              f"{np.count_nonzero(valid)} frames used.")

    save_wavelet_spectrum(
        time_ps, freq_cm, power, args.save_stride, ~affected,
    )

    peak_frequency = extract_frequency_trajectory(
        time_ps, freq_cm, power, valid, affected,
    )

    freq_valid = peak_frequency[valid]
    std_cm = np.std(freq_valid)
    print(f"\nMean frequency: {np.mean(freq_valid):.2f} cm^-1")
    print(f"Std deviation:  {std_cm:.2f} cm^-1")

    max_lag_ps = max(args.fit_max, args.plot_max)
    time_lag_ps, ffcf, variance = calculate_ffcf(
        freq_valid, args.dt, max_lag_ps,
    )

    fit_min = args.fit_min
    fit_max = min(args.fit_max, time_lag_ps[-1])

    parameters, covariance, fitted, r_squared = fit_ffcf(
        time_lag_ps, ffcf, fit_min, fit_max,
    )

    save_ffcf(
        time_lag_ps, ffcf, fitted, parameters, covariance, r_squared,
        std_cm, fit_min, fit_max, sigma_t_ps, args.plot_max, args.reference,
        args.reference_fit,
    )

    print("\nAnalysis completed.")
    print("Generated files:")
    for name in [
        "wavelet_spectrum.npz", "wavelet_spectrum.png",
        "wavelet_frequency_trajectory.csv", "wavelet_frequency_trajectory.png",
        "wavelet_ffcf.dat", "wavelet_ffcf_fit.dat", "wavelet_param.dat",
        "wavelet_ffcf_log.png",
    ]:
        if os.path.exists(name):
            print(f"  {name}")


if __name__ == "__main__":
    main()
