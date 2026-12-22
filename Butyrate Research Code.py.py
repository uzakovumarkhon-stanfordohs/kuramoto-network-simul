"""
Computational Kuramoto network model
Scholar: Umarkhon Uzakov
Simulates synchronization across a weighted network of coupled oscillators
while varying coupling strength. This is a theoretical model; it does not
by itself establish a physiological effect of butyrate in animals.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from dataclasses import dataclass


# ============================================================
# 1. SIMULATION CONFIGURATION
# ============================================================

@dataclass
class SimulationConfig:

    n_nodes: int = 200

    dt: float = 0.01
    total_time: float = 100.0
    transient_fraction: float = 0.50

    mean_frequency: float = 10.0  # Hz
    frequency_sd: float = 1.5     # Hz

    K_min: float = 0.0
    K_max: float = 5.0
    n_K: int = 101

    n_repetitions: int = 20

    network_density: float = 0.15
    seed: int = 42


# ============================================================
# 2. GENERATE CONNECTIVITY NETWORK
# ============================================================

def generate_network(config):

    rng = np.random.default_rng(config.seed)

    n = config.n_nodes

    # Generate random lognormal connection weights
    weights = rng.lognormal(
        mean=0.0,
        sigma=1.0,
        size=(n, n)
    )

    # Keep only the upper triangular entries
    upper = np.triu(
        rng.random((n, n)) < config.network_density,
        k=1
    )

    # Make the network symmetric
    adjacency = np.zeros((n, n))

    adjacency[upper] = weights[upper]
    adjacency = adjacency + adjacency.T

    # Normalize by the maximum weighted degree
    row_sums = adjacency.sum(axis=1)
    max_degree = np.max(row_sums)

    if max_degree > 0:
        adjacency = adjacency / max_degree

    return adjacency


# ============================================================
# 3. NETWORK COUPLING FUNCTION
# ============================================================

def coupling_derivative(theta, omega, K, adjacency):

    phase_difference = (
        theta[np.newaxis, :] -
        theta[:, np.newaxis]
    )

    interaction = np.sum(
        adjacency * np.sin(phase_difference),
        axis=1
    )

    return omega + K * interaction


# ============================================================
# 4. RUNGE-KUTTA 4 INTEGRATION
# ============================================================

def simulate_network(
    omega,
    adjacency,
    K,
    initial_phases,
    config
):

    theta = initial_phases.copy()

    n_steps = int(config.total_time / config.dt)

    transient_index = int(
        n_steps * config.transient_fraction
    )

    dt = config.dt

    synchronization_sum = 0.0
    recorded_steps = 0

    for step in range(n_steps):

        # RK4 integration
        k1 = coupling_derivative(
            theta, omega, K, adjacency
        )

        k2 = coupling_derivative(
            theta + 0.5 * dt * k1,
            omega, K, adjacency
        )

        k3 = coupling_derivative(
            theta + 0.5 * dt * k2,
            omega, K, adjacency
        )

        k4 = coupling_derivative(
            theta + dt * k3,
            omega, K, adjacency
        )

        theta += (
            dt / 6.0
        ) * (
            k1 + 2 * k2 + 2 * k3 + k4
        )

        # Keep phases within [0, 2π)
        theta = np.mod(theta, 2 * np.pi)

        # Calculate synchronization after transient period
        if step >= transient_index:

            order_parameter = np.abs(
                np.mean(np.exp(1j * theta))
            )

            synchronization_sum += order_parameter
            recorded_steps += 1

    return synchronization_sum / recorded_steps


# ============================================================
# 5. COUPLING STRENGTH SWEEP
# ============================================================

def run_coupling_sweep(config, adjacency):

    rng = np.random.default_rng(config.seed + 1)

    K_values = np.linspace(
        config.K_min,
        config.K_max,
        config.n_K
    )

    results = []

    print("\nStarting Kuramoto simulation...")
    print(f"Number of oscillators: {config.n_nodes}")
    print(f"Number of coupling values: {config.n_K}")
    print(f"Repetitions: {config.n_repetitions}")

    for rep in range(config.n_repetitions):

        print(
            f"\nRepetition {rep + 1}/"
            f"{config.n_repetitions}"
        )

        # Generate intrinsic frequencies ONCE per repetition
        # These remain identical across all K values.

        frequencies_hz = rng.normal(
            loc=config.mean_frequency,
            scale=config.frequency_sd,
            size=config.n_nodes
        )

        frequencies_hz = np.clip(
            frequencies_hz,
            0.01,
            None
        )

        # Convert Hz to angular frequency (rad/s)
        omega = 2 * np.pi * frequencies_hz

        # Generate initial phases ONCE per repetition
        # These also remain identical across all K values.

        initial_phases = rng.uniform(
            0,
            2 * np.pi,
            config.n_nodes
        )

        for index, K in enumerate(K_values):

            R_mean = simulate_network(
                omega=omega,
                adjacency=adjacency,
                K=K,
                initial_phases=initial_phases,
                config=config
            )

            results.append({
                "repetition": rep + 1,
                "K": K,
                "R_mean": R_mean
            })

            if rep == 0 and (
                index % 20 == 0
            ):
                print(
                    f"K = {K:.2f} | "
                    f"R = {R_mean:.4f}"
                )

    return pd.DataFrame(results)


# ============================================================
# 6. SUMMARIZE RESULTS
# ============================================================

def summarize_results(results):

    summary = (
        results
        .groupby("K")["R_mean"]
        .agg(
            mean_R="mean",
            SD="std",
            repetitions="count"
        )
        .reset_index()
    )

    summary["SEM"] = (
        summary["SD"] /
        np.sqrt(summary["repetitions"])
    )

    return summary


# ============================================================
# 7. ESTIMATE CRITICAL COUPLING
# ============================================================

def calculate_critical_coupling(summary):

    K_values = summary["K"].to_numpy()
    R_values = summary["mean_R"].to_numpy()

    # Numerical derivative dR/dK
    sensitivity = np.gradient(
        R_values,
        K_values
    )

    critical_index = np.argmax(sensitivity)

    critical_K = K_values[critical_index]
    critical_R = R_values[critical_index]

    maximum_sensitivity = sensitivity[critical_index]

    summary["dR_dK"] = sensitivity

    print("\n========== CRITICAL COUPLING RESULTS ==========")

    print(
        f"Estimated critical K: "
        f"{critical_K:.4f}"
    )

    print(
        f"Synchronization at critical K: "
        f"{critical_R:.4f}"
    )

    print(
        f"Maximum synchronization sensitivity: "
        f"{maximum_sensitivity:.4f}"
    )

    return summary, critical_K


# ============================================================
# 8. EXTRACT SELECTED COUPLING CONDITIONS
# ============================================================

def extract_selected_results(summary):

    selected_K = [0.0, 0.5, 2.5, 5.0]

    selected = summary[
        summary["K"].isin(selected_K)
    ].copy()

    selected["Condition"] = selected["K"].map({
        0.0: "Uncoupled",
        0.5: "Estimated critical region",
        2.5: "Intermediate-to-strong coupling",
        5.0: "Strongest tested coupling"
    })

    selected = selected[
        [
            "K",
            "Condition",
            "mean_R",
            "SD",
            "SEM"
        ]
    ]

    print("\n========== SELECTED COUPLING RESULTS ==========")

    print(
        selected.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    return selected


# ============================================================
# 9. PLOT SYNCHRONIZATION CURVE
# ============================================================

def plot_synchronization(summary, critical_K):

    plt.figure(figsize=(10, 6))

    plt.errorbar(
        summary["K"],
        summary["mean_R"],
        yerr=summary["SEM"],
        fmt="o-",
        markersize=3,
        capsize=2,
        linewidth=1.5,
        label="Mean synchronization ± SEM"
    )

    plt.axvline(
        critical_K,
        linestyle="--",
        linewidth=1.5,
        label=f"Estimated critical K = {critical_K:.2f}"
    )

    plt.xlabel(
        "Global coupling strength (K)",
        fontsize=12
    )

    plt.ylabel(
        "Kuramoto order parameter (R)",
        fontsize=12
    )

    plt.title(
        "Synchronization as a Function of Coupling Strength",
        fontsize=14
    )

    plt.xlim(0, 5)
    plt.ylim(0, 1)

    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        "synchronization_curve.png",
        dpi=300
    )

    plt.show()


# ============================================================
# 10. PLOT SYNCHRONIZATION SENSITIVITY
# ============================================================

def plot_sensitivity(summary, critical_K):

    plt.figure(figsize=(10, 6))

    plt.plot(
        summary["K"],
        summary["dR_dK"],
        marker="o",
        markersize=3,
        linewidth=1.5,
        label="dR/dK"
    )

    plt.axvline(
        critical_K,
        linestyle="--",
        linewidth=1.5,
        label=f"Maximum sensitivity at K = {critical_K:.2f}"
    )

    plt.xlabel(
        "Global coupling strength (K)",
        fontsize=12
    )

    plt.ylabel(
        "Synchronization sensitivity (dR/dK)",
        fontsize=12
    )

    plt.title(
        "Synchronization Sensitivity Across Coupling Strengths",
        fontsize=14
    )

    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        "synchronization_sensitivity.png",
        dpi=300
    )

    plt.show()


# ============================================================
# 11. MAIN EXECUTION
# ============================================================

def main():

    config = SimulationConfig()

    # Generate one fixed connectivity network
    adjacency = generate_network(config)

    # Run the complete coupling sweep
    results = run_coupling_sweep(
        config,
        adjacency
    )

    # Save repetition-level data
    results.to_csv(
        "kuramoto_raw_results.csv",
        index=False
    )

    # Calculate mean, SD, and SEM
    summary = summarize_results(results)

    # Calculate estimated critical coupling
    summary, critical_K = calculate_critical_coupling(
        summary
    )

    # Save complete summary
    summary.to_csv(
        "kuramoto_summary.csv",
        index=False
    )

    # Extract selected coupling conditions
    selected = extract_selected_results(summary)

    selected.to_csv(
        "selected_coupling_results.csv",
        index=False
    )

    # Generate plots
    plot_synchronization(
        summary,
        critical_K
    )

    plot_sensitivity(
        summary,
        critical_K
    )

    print("\n========== SIMULATION COMPLETED ==========")

    print("Files generated:")
    print("1. kuramoto_raw_results.csv")
    print("2. kuramoto_summary.csv")
    print("3. selected_coupling_results.csv")
    print("4. synchronization_curve.png")
    print("5. synchronization_sensitivity.png")


if __name__ == "__main__":
    main()
