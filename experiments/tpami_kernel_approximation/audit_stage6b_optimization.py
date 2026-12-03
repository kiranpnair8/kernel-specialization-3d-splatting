"""Audit saved corrected pilot results and signed independent-solver gaps."""

from collections import Counter

from .learned import OUTER_TOL
from .run_stage6b import MARGIN, STABILITY_MARGIN


def reliability(row, gains):
    """Empirical assessment conditional on the diagnostics actually available."""
    if (row["grid_sensitive"] or row["invalid_inner_evaluations"] or
            not row.get("feasible", row.get("inner_valid", True))):
        return "numerically_unresolved"
    observed = [abs(g) for g in gains if g is not None]
    if max(observed, default=0) >= MARGIN:
        return "practical_optimization_uncertainty"
    if max(observed, default=0) >= STABILITY_MARGIN:
        return "empirical_optimization_uncertainty"
    if row["projected_gradient"] > OUTER_TOL:
        return "stationarity_unresolved"
    if not observed:
        return "diagnostics_unavailable"
    if row["termination"] == "budget":
        return "budget_exhausted_negligible_observed_change"
    if row["termination"] != "converged":
        return "solver_stop_negligible_observed_change"
    return "empirically_stable_on_checked_diagnostics"


def audit(pilot, verification):
    rows = verification["n2_joint_checks"]
    signed = []
    grouped = {}
    for row in rows:
        gap = row["joint_minus_reduced"]
        signed.append(dict(**row, better_feasible_solver=(
            "grid_sensitive" if row["grid_sensitive"] else "joint" if gap < -1e-7 else
            "variable_projection" if gap > 1e-7 else "within_grid_tolerance")))
        grouped.setdefault((row["target"], row["beta"]), []).append(row)
    independent = {
        key: min(r["joint_polished_mse"] for r in group)-min(r["reduced_mse"] for r in group)
        for key, group in grouped.items() if not any(r["grid_sensitive"] for r in group)
    }
    restarts = []
    for row in pilot["restarts"]:
        pg = row.get("projected_gradient")
        restarts.append(dict(
            target=row["target"], n_primitives=row["n_primitives"], beta=row["beta"],
            protocol=row["protocol"], start=row["start"], termination=row["termination"],
            solver_message=row["message"], evaluations=row["evaluations"],
            evaluation_budget=row["evaluation_budget"], projected_gradient=pg,
            large_projected_gradient=pg is not None and pg > OUTER_TOL,
            solver_success_without_stationarity=row["termination"] == "converged" and
            pg is not None and pg > OUTER_TOL,
            invalid_inner_evaluations=row["invalid_inner_evaluations"],
            grid_sensitive=row.get("grid_sensitive"), n_width_bounds=row.get("n_width_bounds"),
            n_center_bounds=row.get("n_center_bounds"),
            n_active_coeff_bounds=row.get("n_active_coeff_bounds"), n_inactive=row.get("n_inactive"),
        ))
    fits = []
    for row in pilot["best_fits"]:
        gain = row.get("increased_budget_improvement")
        gap = independent.get((row["target"], row["beta"])) if (
            row["n_primitives"] == 2 and row["protocol"] == "primary") else None
        curve = [v for v in row["restart_best_curve"] if v is not None]
        fits.append(dict(
            target=row["target"], n_primitives=row["n_primitives"], beta=row["beta"],
            protocol=row["protocol"], original_optimization_limited=row["optimization_limited"],
            termination=row["termination"], projected_gradient=row["projected_gradient"],
            first_to_best_restart_gain=curve[0]-curve[-1] if curve else None,
            increased_budget_gain=gain, best_joint_minus_best_reduced=gap,
            n_width_bounds=row["n_width_bounds"], n_center_bounds=row["n_center_bounds"],
            n_active_coeff_bounds=row["n_active_coeff_bounds"], n_inactive=row["n_inactive"],
            grid_sensitive=row["grid_sensitive"], invalid_inner_evaluations=row["invalid_inner_evaluations"],
            empirical_classification=reliability(
                row | {"invalid_inner_evaluations": sum(r["invalid_inner_evaluations"] for r in restarts
                         if all(r[k] == row[k] for k in ("target", "n_primitives", "beta", "protocol")))},
                (gain, gap)),
        ))
    by_protocol = []
    for protocol in dict.fromkeys(r["protocol"] for r in restarts):
        tries = [r for r in restarts if r["protocol"] == protocol]
        best = [r for r in fits if r["protocol"] == protocol]
        by_protocol.append(dict(
            protocol=protocol, restarts=len(tries), fits=len(best),
            restart_termination=dict(Counter(r["termination"] for r in tries)),
            restart_large_gradient=sum(r["large_projected_gradient"] for r in tries),
            restart_success_without_stationarity=sum(r["solver_success_without_stationarity"] for r in tries),
            invalid_inner_evaluations=sum(r["invalid_inner_evaluations"] for r in tries),
            grid_sensitive_restarts=sum(bool(r["grid_sensitive"]) for r in tries),
            historically_limited=sum(r["original_optimization_limited"] for r in best),
            best_with_active_width_bounds=sum(bool(r["n_width_bounds"]) for r in best),
            best_with_active_center_bounds=sum(bool(r["n_center_bounds"]) for r in best),
            best_with_active_coeff_bounds=sum(bool(r["n_active_coeff_bounds"]) for r in best),
            reliability_counts=dict(Counter(r["empirical_classification"] for r in best)),
        ))
    return dict(historical_restart_audit=restarts, historical_fit_audit=fits,
                historical_protocol_audit=by_protocol, historical_signed_joint_gaps=signed,
                historical_best_joint_gaps=[
                    dict(target=key[0], beta=key[1], joint_minus_reduced=gap)
                    for key, gap in independent.items()])
