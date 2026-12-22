"""
Computational Kuramoto Network Model
Scholar: Umarkhon Uzakov
Simulates synchronization across a weighted sparse network of 200 coupled
oscillators using 4th-order Runge-Kutta (RK4) integration across coupling
strength K. All reported metrics (mean R, SD, SEM, dR/dK, and peak sensitivity K)
are computed directly from the simulated trajectories.

Note: This is a theoretical model; it does not by itself establish a
physiological effect of butyrate in animals.
"""

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. CONFIGURATION
# ============================================================

@dataclass
class KuramotoConfig:
    n_nodes: int = 200
    dt: float = 0.01
    total_time: float = 100.0
    transient_fraction: float = 0.50

    # Intrinsic frequencies
    # Set frequencies_are_hz=True for Hz (e.g., 10.0 +/- 1.5 Hz),
    # or False to specify angular frequencies (rad/s) directly.
    mean_frequency: float = 10.0
    frequency_sd: float = 1.5
    frequencies_are_hz: bool = True

    # Coupling sweep
    k_min: float = 0.0
    k_max: float = 5.0
    n_k: int = 101
    n_repetitions: int = 20

    # Network structure & reproducibility
    network_density: float = 0.15
    lognormal_sigma: float = 1.0
    normalization: str = "max_degree"  # "max_degree", "mean_degree", or "none"
    seed: int = 42
    output_dir: str = "."


# ============================================================
# 2. CONNECTIVITY MATRIX
# ============================================================

def build_connectivity_matrix(config: KuramotoConfig) -> np.ndarray:
    """Build a symmetric, zero-diagonal, sparse weighted adjacency matrix."""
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


# ============================================================
# 3. KURAMOTO DYNAMICS & RK4 INTEGRATION
# ============================================================

def phase_velocity(
    theta: np.ndarray,
    omega: np.ndarray,
    k_val: float,
    adj: np.ndarray,
) -> np.ndarray:
    """
    Evaluate d(theta)/dt using the exact trigonometric identity:
    sum_j A_ij sin(theta_j - theta_i) = cos(theta_i)*(A @ sin(theta))_i - sin(theta_i)*(A @ cos(theta))_i
    """
    sin_t = np.sin(theta)
    cos_t = np.cos(theta)
    interaction = cos_t * (adj @ sin_t) - sin_t * (adj @ cos_t)
    return omega + k_val * interaction


def kuramoto_order_parameter(theta: np.ndarray) -> float:
    """Return instantaneous Kuramoto order parameter R(t) in [0, 1]."""
    return float(np.abs(np.mean(np.exp(1j * theta))))


def simulate_single_run(
    omega: np.ndarray,
    adj: np.ndarray,
    k_val: float,
    initial_phases: np.ndarray,
    config: KuramotoConfig,
) -> float:
    """Integrate one trajectory with RK4 and average R(t) after the transient period."""
    theta = initial_phases.copy()
    n_steps = int(round(config.total_time / config.dt))
    transient_idx = int(n_steps * config.transient_fraction)
    dt = config.dt
    two_pi = 2.0 * np.pi

    r_sum = 0.0
    r_count = 0

    for step in range(n_steps):
        k1 = phase_velocity(theta, omega, k_val, adj)
        k2 = phase_velocity(theta + 0.5 * dt * k1, omega, k_val, adj)
        k3 = phase_velocity(theta + 0.5 * dt * k2, omega, k_val, adj)
        k4 = phase_velocity(theta + dt * k3, omega, k_val, adj)

        theta = np.mod(theta + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), two_pi)

        if step >= transient_idx:
            r_sum += kuramoto_order_parameter(theta)
            r_count += 1

    return r_sum / max(r_count, 1)


# ============================================================
# 4. COUPLING SWEEP
# ============================================================

def run_parameter_sweep(config: KuramotoConfig, adj: np.ndarray) -> pd.DataFrame:
    """Sweep coupling strength K across independent repetitions."""
    rng = np.random.default_rng(config.seed + 1)
    k_grid = np.linspace(config.k_min, config.k_max, config.n_k)
    records = []

    print(
        f"Starting Kuramoto simulation: N={config.n_nodes}, "
        f"n_K={config.n_k}, repetitions={config.n_repetitions}"
    )

    for rep in range(config.n_repetitions):
        freqs = rng.normal(
            loc=config.mean_frequency,
            scale=config.frequency_sd,
            size=config.n_nodes,
        )
        freqs = np.clip(freqs, 0.01, None)
        omega = 2.0 * np.pi * freqs if config.frequencies_are_hz else freqs
        initial_phases = rng.uniform(0.0, 2.0 * np.pi, size=config.n_nodes)

        for k_val in k_grid:
            r_mean = simulate_single_run(
                omega=omega,
                adj=adj,
                k_val=float(k_val),
                initial_phases=initial_phases,
                config=config,
            )
            records.append({
                "repetition": rep + 1,
                "K": float(k_val),
                "R_mean": r_mean,
            })

    return pd.DataFrame(records)


# ============================================================
# 5. SUMMARY, SENSITIVITY & EXPORTS
# ============================================================

def summarize_sweep(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Compute mean_R, SD, SEM, and numerical derivative dR/dK directly from data."""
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
        "critical_K": float(peak_row["K"]),
        "R_at_critical_K": float(peak_row["mean_R"]),
        "max_dR_dK": float(peak_row["dR_dK"]),
    }
    return summary, metrics


def extract_selected_conditions(summary: pd.DataFrame, critical_k: float) -> pd.DataFrame:
    """Extract K = 0.0, 0.5, 2.5, 5.0 with dynamic labeling of the critical region."""
    selected_k = [0.0, 0.5, 2.5, 5.0]
    selected = summary[summary["K"].isin(selected_k)].copy()

    def label_condition(k_val: float) -> str:
        if np.isclose(k_val, 0.0):
            return "Uncoupled"
        if np.isclose(k_val, critical_k):
            return "Estimated critical region"
        if np.isclose(k_val, 0.5):
            return "Weak coupling"
        if np.isclose(k_val, 2.5):
            return "Intermediate-to-strong coupling"
        if np.isclose(k_val, 5.0):
            return "Strongest tested coupling"
        return "Tested coupling"

    selected["Condition"] = selected["K"].apply(label_condition)
    return selected[["K", "Condition", "mean_R", "SD", "SEM"]]


def save_outputs_and_plots(
    raw_df: pd.DataFrame,
    summary: pd.DataFrame,
    selected: pd.DataFrame,
    metrics: dict,
    out_dir: Path,
) -> None:
    """Save CSV tables and high-resolution synchronization/sensitivity plots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(out_dir / "kuramoto_raw_results.csv", index=False)
    summary.to_csv(out_dir / "kuramoto_summary.csv", index=False)
    selected.to_csv(out_dir / "selected_coupling_results.csv", index=False)

    critical_k = metrics["critical_K"]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.errorbar(
        summary["K"],
        summary["mean_R"],
        yerr=summary["SEM"],
        fmt="o-",
        markersize=3,
        capsize=2,
        linewidth=1.5,
        label="Mean synchronization ± SEM",
    )
    ax.axvline(
        critical_k,
        linestyle="--",
        linewidth=1.5,
        label=f"Estimated critical K = {critical_k:.2f}",
    )
    ax.set_xlabel("Global coupling strength (K)", fontsize=12)
    ax.set_ylabel("Kuramoto order parameter (R)", fontsize=12)
    ax.set_title("Synchronization as a Function of Coupling Strength", fontsize=14)
    ax.set_xlim(summary["K"].min(), summary["K"].max())
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "synchronization_curve.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(
        summary["K"],
        summary["dR_dK"],
        marker="o",
        markersize=3,
        linewidth=1.5,
        label="dR/dK",
    )
    ax.axvline(
        critical_k,
        linestyle="--",
        linewidth=1.5,
        label=f"Maximum sensitivity at K = {critical_k:.2f}",
    )
    ax.set_xlabel("Global coupling strength (K)", fontsize=12)
    ax.set_ylabel("Synchronization sensitivity (dR/dK)", fontsize=12)
    ax.set_title("Synchronization Sensitivity Across Coupling Strengths", fontsize=14)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "synchronization_sensitivity.png", dpi=300)
    plt.close(fig)


# ============================================================
# 6. MAIN
# ============================================================

def main() -> None:
    config = KuramotoConfig()
    adj = build_connectivity_matrix(config)
    raw_df = run_parameter_sweep(config, adj)
    summary, metrics = summarize_sweep(raw_df)
    selected = extract_selected_conditions(summary, metrics["critical_K"])
    save_outputs_and_plots(raw_df, summary, selected, metrics, Path(config.output_dir))

    print("\n========== CRITICAL COUPLING RESULTS ==========")
    print(f"Estimated critical K: {metrics['critical_K']:.4f}")
    print(f"Synchronization at critical K: {metrics['R_at_critical_K']:.4f}")
    print(f"Maximum synchronization sensitivity (dR/dK): {metrics['max_dR_dK']:.4f}")
    print("\n========== SELECTED COUPLING RESULTS ==========")
    print(selected.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()