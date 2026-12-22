from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


@dataclass
class KuramotoConfig:
    n_nodes: int = 200
    dt: float = 0.01
    total_time: float = 100.0
    transient_fraction: float = 0.50

    # Intrinsic frequencies: set `frequencies_are_hz=True` for Hz (e.g., 10.0 +/- 1.5 Hz)
    # or `frequencies_are_hz=False` to specify angular frequencies (rad/s) directly.
    mean_frequency: float = 10.0
    frequency_sd: float = 1.5
    frequencies_are_hz: bool = True

    # Coupling sweep configuration
    k_min: float = 0.0
    k_max: float = 5.0
    n_k: int = 101
    n_repetitions: int = 20

    # Network & stochasticity options
    network_density: float = 0.15
    lognormal_sigma: float = 1.0
    normalization: str = "max_degree"  # "max_degree", "mean_degree", or "none"
    phase_noise_sd: float = 0.0        # > 0 adds Euler-Maruyama/RK4-compatible noise if desired
    seed: int = 42
    output_dir: str = "kuramoto_outputs"


def build_connectivity_matrix(config: KuramotoConfig) -> np.ndarray:
    """Generate a symmetric, zero-diagonal, sparse weighted connectivity matrix."""
    rng = np.random.default_rng(config.seed)
    n = config.n_nodes

    raw_weights = rng.lognormal(mean=0.0, sigma=config.lognormal_sigma, size=(n, n))
    upper_mask = np.triu(rng.random((n, n)) < config.network_density, k=1)

    adj = np.zeros((n, n), dtype=np.float64)
    adj[upper_mask] = raw_weights[upper_mask]
    adj = adj + adj.T
    np.fill_diagonal(adj, 0.0)

    if config.normalization == "max_degree":
        scale = float(np.max(adj.sum(axis=1)))
        if scale > 0.0:
            adj /= scale
    elif config.normalization == "mean_degree":
        scale = float(np.mean(adj.sum(axis=1)))
        if scale > 0.0:
            adj /= scale
    elif config.normalization != "none":
        raise ValueError(f"Unsupported normalization mode: {config.normalization}")

    return adj


def phase_velocity(theta: np.ndarray, omega: np.ndarray, k_val: float, adj: np.ndarray) -> np.ndarray:
    """
    Compute d(theta)/dt using trig identities:
    sum_j A_ij sin(theta_j - theta_i) = cos(theta_i)*(A @ sin(theta))_i - sin(theta_i)*(A @ cos(theta))_i
    """
    sin_t = np.sin(theta)
    cos_t = np.cos(theta)
    coupling_term = cos_t * (adj @ sin_t) - sin_t * (adj @ cos_t)
    return omega + k_val * coupling_term


def kuramoto_order_parameter(theta: np.ndarray) -> float:
    """Compute magnitude of complex order parameter R(t) in [0, 1]."""
    return float(np.abs(np.mean(np.exp(1j * theta))))


def simulate_single_run(
    omega: np.ndarray,
    adj: np.ndarray,
    k_val: float,
    initial_phases: np.ndarray,
    config: KuramotoConfig,
    rng: np.random.Generator,
) -> float:
    """Integrate one trajectory with RK4 and average R(t) after transient burn-in."""
    theta = initial_phases.copy()
    n_steps = int(round(config.total_time / config.dt))
    transient_idx = int(n_steps * config.transient_fraction)
    dt = config.dt
    two_pi = 2.0 * np.pi
    noise_scale = config.phase_noise_sd * np.sqrt(dt)

    r_sum = 0.0
    r_count = 0

    for step in range(n_steps):
        k1 = phase_velocity(theta, omega, k_val, adj)
        k2 = phase_velocity(theta + 0.5 * dt * k1, omega, k_val, adj)
        k3 = phase_velocity(theta + 0.5 * dt * k2, omega, k_val, adj)
        k4 = phase_velocity(theta + dt * k3, omega, k_val, adj)

        theta = theta + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if noise_scale > 0.0:
            theta = theta + noise_scale * rng.standard_normal(size=theta.shape)
        theta = np.mod(theta, two_pi)

        if step >= transient_idx:
            r_sum += kuramoto_order_parameter(theta)
            r_count += 1

    return r_sum / max(r_count, 1)


def run_parameter_sweep(config: KuramotoConfig, adj: np.ndarray) -> pd.DataFrame:
    """Run independent repetitions across K values, keeping frequencies & initial phases fixed per rep."""
    rng = np.random.default_rng(config.seed + 1)
    k_grid = np.linspace(config.k_min, config.k_max, config.n_k)
    records = []

    for rep in range(config.n_repetitions):
        freqs = rng.normal(loc=config.mean_frequency, scale=config.frequency_sd, size=config.n_nodes)
        freqs = np.clip(freqs, 0.01, None)
        omega = 2.0 * np.pi * freqs if config.frequencies_are_hz else freqs

        init_phases = rng.uniform(0.0, 2.0 * np.pi, size=config.n_nodes)

        for k_val in k_grid:
            mean_r = simulate_single_run(
                omega=omega,
                adj=adj,
                k_val=float(k_val),
                initial_phases=init_phases,
                config=config,
                rng=rng,
            )
            records.append({
                "repetition": rep + 1,
                "K": float(k_val),
                "R_mean": mean_r,
            })

    return pd.DataFrame(records)


def summarize_sweep(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Compute mean R, SD, SEM, and numerical sensitivity dR/dK directly from sweep results."""
    summary = (
        raw_df.groupby("K", as_index=False)["R_mean"]
        .agg(mean_R="mean", SD="std", repetitions="count")
        .sort_values("K")
        .reset_index(drop=True)
    )
    summary["SEM"] = summary["SD"] / np.sqrt(summary["repetitions"])
    summary["dR_dK"] = np.gradient(summary["mean_R"].to_numpy(), summary["K"].to_numpy())

    peak_idx = int(np.argmax(summary["dR_dK"].to_numpy()))
    peak_row = summary.iloc[peak_idx]
    metrics = {
        "peak_sensitivity_K": float(peak_row["K"]),
        "R_at_peak_sensitivity": float(peak_row["mean_R"]),
        "max_dR_dK": float(peak_row["dR_dK"]),
    }
    return summary, metrics


def save_outputs_and_plots(
    raw_df: pd.DataFrame,
    summary: pd.DataFrame,
    metrics: dict,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(out_dir / "kuramoto_raw_results.csv", index=False)
    summary.to_csv(out_dir / "kuramoto_summary.csv", index=False)

    peak_k = metrics["peak_sensitivity_K"]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.errorbar(
        summary["K"],
        summary["mean_R"],
        yerr=summary["SEM"],
        fmt="o-",
        markersize=3,
        capsize=2,
        linewidth=1.5,
        label="Mean R ± SEM",
    )
    ax.axvline(peak_k, linestyle="--", linewidth=1.3, label=f"Peak dR/dK at K = {peak_k:.2f}")
    ax.set_xlabel("Global coupling strength (K)")
    ax.set_ylabel("Kuramoto order parameter (R)")
    ax.set_title("Emergent Synchronization Curve")
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "synchronization_curve.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(summary["K"], summary["dR_dK"], "o-", markersize=3, linewidth=1.5, label="dR/dK")
    ax.axvline(peak_k, linestyle="--", linewidth=1.3, label=f"Max sensitivity at K = {peak_k:.2f}")
    ax.set_xlabel("Global coupling strength (K)")
    ax.set_ylabel("Sensitivity (dR/dK)")
    ax.set_title("Synchronization Sensitivity Across Coupling Strengths")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "synchronization_sensitivity.png", dpi=300)
    plt.close(fig)


def main() -> None:
    cfg = KuramotoConfig()
    adj = build_connectivity_matrix(cfg)
    raw_df = run_parameter_sweep(cfg, adj)
    summary, metrics = summarize_sweep(raw_df)
    save_outputs_and_plots(raw_df, summary, metrics, Path(cfg.output_dir))

    print("Emergent peak sensitivity summary:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")


if __name__ == "__main__":
    main()