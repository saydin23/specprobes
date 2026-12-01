#!/usr/bin/env python3

"""
Frequency distributions of the azide stretch from the wavelet analysis,
P(nu_wavelet), and from instantaneous normal modes (INM), P(omega_INM),
plotted together with the INM line shape I(omega).

    nu_wavelet(t) : anharmonic, from the wavelet ridge (wavelet2.py)
    omega_INM(t)  : harmonic, from the Hessian at each frame

Input:
    wavelet_frequency_trajectory.csv   (from wavelet2.py)
        only frames with used_in_ffcf = 1 are taken
    freq.XX.dat (optional)             omega_INM per frame, one column
        default: the single freq.*.dat in the folder
    u4specXX.dat (optional)            I(omega) from line.py, used as it is
        default: the single u4spec*.dat in the folder

P is a Gaussian kernel density estimate (width --smooth, cm^-1),
normalized to unit area (units: cm). The same kernel is used for both
frequencies, so the two curves are directly comparable.

Outputs:
    wavelet_pw.dat    nu (cm^-1), P(nu_wavelet)
    inm_pw.dat        omega (cm^-1), P(omega_INM)      (if freq.XX.dat exists)
    wavelet_pw.png

Usage:
    python3 wavelet_pw.py [--smooth 3] [--inm-freq freq.99.dat]
                          [--inm-spec u4spec99.dat]
"""

import argparse
import glob
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ------------------------------------------------------------
# 1. Input files
# ------------------------------------------------------------

def find_file(name, pattern, option):
    """
    File given on the command line, or the single file matching pattern.
    An empty name ('') means "do not use this file".
    """

    if name is not None:
        return name or None

    candidates = sorted(glob.glob(pattern))

    if len(candidates) == 1:
        return candidates[0]

    if len(candidates) > 1:
        print(f"Several files found ({', '.join(candidates)}); "
              f"choose one with {option}.")

    return None


def read_wavelet_frequency(name):
    """nu_wavelet of the frames used for the FFCF."""

    # Columns: time_ps, frequency_cm-1, used_in_ffcf, edge_affected, ...
    data = np.loadtxt(name, delimiter=",", skiprows=1)
    used = data[:, 2] == 1

    return data[used, 1]


def read_inm_frequency(name):
    """omega_INM, one value per line."""

    return np.loadtxt(name, comments="#", ndmin=2)[:, 0]


def read_line_shape(name):
    """I(omega) from line.py: columns omega (cm^-1), intensity."""

    return np.loadtxt(name, comments="#")


def load_optional(name, pattern, option, reader, what):
    """Find and read an optional file; None if it is not there."""

    path = find_file(name, pattern, option)

    if path is None:
        return None, None

    if not os.path.exists(path):
        print(f"Warning: {what} file {path} not found.")
        return None, None

    return path, reader(path)


# ------------------------------------------------------------
# 2. Frequency distribution P
# ------------------------------------------------------------

def kernel_density(frequency, sigma, step=0.1):
    """
    Gaussian kernel density estimate of the frequencies.

    The frequencies are first put on a fine grid (step << sigma) and the
    histogram is convolved with a normalized Gaussian of width sigma.
    This equals the usual KDE up to the grid step and is much faster
    than summing one Gaussian per frame.

    Returns the grid (cm^-1) and P, normalized to unit area (cm).
    """

    pad = 5.0 * sigma
    low = np.floor((frequency.min() - pad) / step) * step
    high = np.ceil((frequency.max() + pad) / step) * step

    edges = np.arange(low, high + 0.5 * step, step)
    omega = 0.5 * (edges[:-1] + edges[1:])

    counts, _ = np.histogram(frequency, bins=edges)

    x = np.arange(-pad, pad + 0.5 * step, step)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()

    density = np.convolve(counts, kernel, mode="same")
    density /= density.sum() * step

    return omega, density


def distribution(frequency, sigma, name, out_file, symbol, column):
    """P of one frequency set: print statistics and save it."""

    omega, density = kernel_density(frequency, sigma)

    print(f"{name}: {len(frequency)} frames, "
          f"mean {np.mean(frequency):.2f} cm^-1, "
          f"std {np.std(frequency):.2f} cm^-1")

    np.savetxt(out_file, np.column_stack([omega, density]),
               header=f"{symbol}_cm-1  {column}")

    return omega, density


# ------------------------------------------------------------
# 3. Plot
# ------------------------------------------------------------

def plot(p_wavelet, p_inm, line_shape, out_file):
    """
    P(nu_wavelet) and P(omega_INM) on the left axis, I(omega) on the right.
    p_wavelet, p_inm: (omega, density) or None; line_shape: array or None.
    """

    fig, ax = plt.subplots(figsize=(8, 4.5))

    curves = [
        (p_wavelet, "b", r"$P(\nu_{\mathrm{wavelet}})$"),
        (p_inm, "r", r"$P(\omega_{\mathrm{INM}})$"),
    ]

    lines = []
    x_low, x_high = np.inf, -np.inf

    for curve, color, label in curves:
        if curve is None:
            continue
        omega, density = curve
        lines += ax.plot(omega, density, "-", color=color, label=label)
        x_low = min(x_low, omega[0])
        x_high = max(x_high, omega[-1])

    ax.set_xlabel(r"Frequency (cm$^{-1}$)")
    ax.set_ylabel(r"$P(\nu)$, $P(\omega)$")
    ax.set_xlim(x_low, x_high)
    ax.set_ylim(bottom=0.0)

    if line_shape is not None:
        ax2 = ax.twinx()
        lines += ax2.plot(line_shape[:, 0], line_shape[:, 1], "--",
                          color="g", label=r"$I(\omega)$, INM line shape")
        ax2.set_ylabel(r"$I(\omega)$ (arb. units)")
        ax2.set_ylim(bottom=0.0)

    ax.legend(lines, [line.get_label() for line in lines],
              loc="upper right", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_file, dpi=200)
    plt.close(fig)


# ------------------------------------------------------------
# 4. Command line
# ------------------------------------------------------------

def parse_args():

    parser = argparse.ArgumentParser(
        description="P(nu_wavelet) and P(omega_INM), "
                    "with the INM line shape."
    )

    parser.add_argument(
        "--input", default="wavelet_frequency_trajectory.csv",
        help="Ridge frequencies from wavelet2.py "
             "(default wavelet_frequency_trajectory.csv).",
    )
    parser.add_argument(
        "--inm-freq", default=None,
        help="INM frequency per frame (default: the single freq.*.dat "
             "in the folder). Use '' for none.",
    )
    parser.add_argument(
        "--inm-spec", default=None,
        help="INM line shape from line.py (default: the single "
             "u4spec*.dat in the folder). Use '' for none.",
    )
    parser.add_argument(
        "--smooth", type=float, default=3.0,
        help="Width (sigma) of the Gaussian kernel, cm^-1 (default 3).",
    )

    args = parser.parse_args()

    if args.smooth <= 0:
        parser.error("--smooth must be positive.")

    return args


# ------------------------------------------------------------
# 5. Main program
# ------------------------------------------------------------

def main():

    args = parse_args()
    print(f"Kernel width: {args.smooth:g} cm^-1")

    outputs = []

    # P(nu_wavelet)
    freq_wavelet = read_wavelet_frequency(args.input)
    p_wavelet = distribution(freq_wavelet, args.smooth, "Wavelet",
                             "wavelet_pw.dat", "nu", "P_wavelet")
    outputs.append("wavelet_pw.dat")

    # P(omega_INM), same kernel
    freq_file, freq_inm = load_optional(
        args.inm_freq, "freq.*.dat", "--inm-freq",
        read_inm_frequency, "INM frequency")

    p_inm = None
    if freq_inm is not None:
        p_inm = distribution(freq_inm, args.smooth, f"INM ({freq_file})",
                             "inm_pw.dat", "omega", "P_INM")
        outputs.append("inm_pw.dat")

    # I(omega), used as it is
    _, line_shape = load_optional(
        args.inm_spec, "u4spec*.dat", "--inm-spec",
        read_line_shape, "INM line shape")

    if line_shape is not None:
        peak = line_shape[np.argmax(line_shape[:, 1]), 0]
        print(f"INM line shape: peak {peak:.1f} cm^-1")

    plot(p_wavelet, p_inm, line_shape, "wavelet_pw.png")
    outputs.append("wavelet_pw.png")

    print("Generated files:")
    for name in outputs:
        print(f"  {name}")


if __name__ == "__main__":
    main()
