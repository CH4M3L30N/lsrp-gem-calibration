import numpy as np
import random
import argparse
import os
import datetime


def create_2d_gaussian(size_x, size_y, sigma=1.0):
    x, y = np.meshgrid(np.linspace(-1, 1, size_x), np.linspace(-1, 1, size_y))
    d_sq = x**2 + y**2
    gauss = np.exp(-(d_sq / (2.0 * sigma**2)))
    return gauss.tolist()


def gaussian(x, y, mean_x, mean_y, sigma_x, sigma_y, size_x, size_y, count_num):
    d_sqx = (x - mean_x)**2
    d_sqy = (y - mean_y)**2
    gauss = count_num * np.exp(
        -(d_sqx / (2.0 * sigma_x**2) + d_sqy / (2.0 * sigma_y**2))
    ) / ((2 * np.pi) ** 0.5 * sigma_x * sigma_y)
    return gauss


def fmt_ts(t):
    """YYYY-MM-DDTHH:MM:SS.mmm — как в scan_app.py"""
    return datetime.datetime.fromtimestamp(t).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]


def build_path(scan_w, scan_h, xs, ys, n_cycles=1, both_sides=False):
    """Exactly the same path builder as in scan_app.py (without MP scaling)."""
    xs = max(xs, 1)
    ys = max(ys, 1)
    nx = int(scan_w // xs) + 1
    ny = int(scan_h // ys) + 1

    path = []
    for _ in range(n_cycles):
        for j in range(ny):
            cols = range(nx) if j % 2 == 0 else range(nx - 1, -1, -1)
            for i in cols:
                path.append((i * xs, j * ys))
        if both_sides:
            for j in range(ny - 1, -1, -1):
                if (ny - 1) % 2 == 0:
                    cols = range(nx - 1, -1, -1) if j % 2 != 0 else range(nx)
                else:
                    cols = range(nx) if j % 2 != 0 else range(nx - 1, -1, -1)
                for i in cols:
                    path.append((i * xs, j * ys))
    return path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate Gaussian source data in scan_app.py output format."
    )
    parser.add_argument("--jitter", action="store_true",
                        help="Enable uniform center jitter (±jitter-range steps along both axes).")
    parser.add_argument("--sigma-fluct", action="store_true",
                        help="Enable small sigma fluctuations with preserved mean at true value.")
    parser.add_argument("--events", type=int, default=1000000,
                        help="Number of events (count_num) per source. Default: 1000000.")
    parser.add_argument("--sigma-x", type=float, default=5.0, help="True sigma_x. Default: 5.0.")
    parser.add_argument("--sigma-y", type=float, default=1.0, help="True sigma_y. Default: 1.0.")
    parser.add_argument("--sigma-fluct-ampl", type=float, default=0.05,
                        help="Relative amplitude of sigma fluctuations. Default: 0.05.")
    parser.add_argument("--jitter-range", type=int, default=4,
                        help="Max absolute jitter in steps along each axis. Default: 4.")
    parser.add_argument("--epsilon-mode", choices=["uniform", "sine", "const"], default="uniform",
                        help="Epsilon map mode. Default: uniform.")
    parser.add_argument("--epsilon-seed", type=int, default=None,
                        help="Separate seed for epsilon map (uniform mode). Default: use --seed.")
    parser.add_argument("--scan-x", type=int, default=32, help="Scan size along x in pads. Default: 32.")
    parser.add_argument("--scan-y", type=int, default=20, help="Scan size along y in pads. Default: 20.")
    parser.add_argument("--step-x", type=int, default=1, help="Step along x in pads. Default: 1.")
    parser.add_argument("--step-y", type=int, default=1, help="Step along y in pads. Default: 1.")
    parser.add_argument("--cycles", type=int, default=1, help="Number of scan cycles. Default: 1.")
    parser.add_argument("--both-sides", action="store_true",
                        help="Scan both sides (like 'both sides' mode in scan_app.py). Default: one side.")
    parser.add_argument("--output-dir", type=str, default="data",
                        help="Output directory for data files. Default: data.")
    parser.add_argument("--ts-base", type=float, default=None,
                        help="Base Unix timestamp for synthetic timestamps. Default: now.")
    parser.add_argument("--ts-step", type=float, default=0.01,
                        help="Time step between events in seconds. Default: 0.01.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for reproducibility. Default: None.")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.seed is not None:
        np.random.seed(args.seed)
        random.seed(args.seed)

    place_x = 32
    place_y = 20

    sigma_x_true = args.sigma_x
    sigma_y_true = args.sigma_y

    epsilon = []
    epsilon_mean = 0

    os.makedirs(args.output_dir, exist_ok=True)

    # --- Build epsilon map ---
    if args.epsilon_seed is not None:
        eps_rng = random.Random(args.epsilon_seed)
    elif args.seed is not None:
        eps_rng = random.Random(args.seed)
    else:
        eps_rng = random.Random()

    for i in range(place_y):
        epsilon.append([])
        for j in range(place_x):
            if args.epsilon_mode == "uniform":
                random_eps = eps_rng.uniform(0.5, 1.0)
            elif args.epsilon_mode == "sine":
                random_eps = 1 - np.sin(np.pi / place_x * j) * 0.1
            else:  # const
                random_eps = 1.0
            epsilon[i].append(random_eps)
            epsilon_mean += random_eps

    epsilon_mean /= len(epsilon) * len(epsilon[0])

    for i in range(place_y):
        for j in range(place_x):
            epsilon[i][j] /= epsilon_mean

    # --- Write epsilon_real.txt to the SAME path as before (working dir root) ---
    with open("epsilon_real.txt", "w+") as f:
        for i in range(len(epsilon)):
            for j in range(len(epsilon[0])):
                f.write(str(j) + " " + str(i) + " " + str(epsilon[i][j]) + "\n")

    # --- Build the SAME scan path as scan_app.py ---
    path = build_path(
        scan_w=args.scan_x,
        scan_h=args.scan_y,
        xs=args.step_x,
        ys=args.step_y,
        n_cycles=args.cycles,
        both_sides=args.both_sides,
    )
    n_events = len(path)

    # --- Prepare sigma fluctuation arrays ---
    if args.sigma_fluct:
        amp = args.sigma_fluct_ampl
        fluct_x = np.random.uniform(1.0 - amp, 1.0 + amp, size=n_events)
        fluct_y = np.random.uniform(1.0 - amp, 1.0 + amp, size=n_events)
        fluct_x /= fluct_x.mean()
        fluct_y /= fluct_y.mean()
    else:
        fluct_x = np.ones(n_events)
        fluct_y = np.ones(n_events)

    if args.ts_base is None:
        ts_base = datetime.datetime.now().timestamp()
    else:
        ts_base = args.ts_base

    # --- ONE output file, like scan_app.py ---
    ts_name = datetime.datetime.fromtimestamp(ts_base).strftime("%Y%m%d_%H%M%S")
    filepath = f"{args.output_dir}/data{ts_name}.txt"
    suffix = 0
    base_path = filepath
    while os.path.exists(filepath):
        suffix += 1
        filepath = base_path.replace(".txt", f"_{suffix}.txt")

    print(f"Writing to {filepath}  ({n_events} events)")
    data_file = open(filepath, "w")

    try:
        for n, (nom_x, nom_y) in enumerate(path):
            data = [[0] * place_x for _ in range(place_y)]

            # Effective center for data generation
            if args.jitter:
                jr = args.jitter_range
                jitter_x = np.random.randint(-jr, jr + 1)
                jitter_y = np.random.randint(-jr, jr + 1)
                eff_cx = float(np.clip(nom_x + jitter_x, 0, place_x - 1))
                eff_cy = float(np.clip(nom_y + jitter_y, 0, place_y - 1))
            else:
                eff_cx = float(nom_x)
                eff_cy = float(nom_y)

            sx = sigma_x_true * fluct_x[n]
            sy = sigma_y_true * fluct_y[n]

            for i in range(place_y):
                for j in range(place_x):
                    mu = gaussian(j, i, eff_cx, eff_cy, sx, sy,
                                  place_x, place_y, args.events)
                    # truncate to int, like astype(int) in scan_app.py
                    data[i][j] = int(np.random.poisson(mu) * epsilon[i][j])

            t0 = ts_base + n * args.ts_step
            t1 = t0 + args.ts_step
            ts_start_step = fmt_ts(t0)
            ts_end_step   = fmt_ts(t1)
            ts_start_data = fmt_ts(t0)
            ts_end_data   = fmt_ts(t1)

            # Nominal (un-jittered) center
            c_x = int(round(nom_x))
            c_y = int(round(nom_y))

            I = 1.0

            data_flat = []
            for i in range(place_y):
                for j in range(place_x):
                    data_flat.append(data[i][j])

            data_str = " ".join(str(v) for v in data_flat)

            line = (f"{ts_start_step} {ts_end_step} "
                    f"{ts_start_data} {ts_end_data} "
                    f"{I:.6f} {c_x} {c_y} {data_str}\n")
            data_file.write(line)
            data_file.flush()
    finally:
        data_file.close()
        print(f"Closed {filepath}")


if __name__ == "__main__":
    main()
