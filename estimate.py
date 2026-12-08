"""Round-trip estimator for the BLP synthetic data.

Loads CSVs written by simulate.py, builds a pyblp.Problem with matching
formulations and demographics, and calls problem.solve() from one or more
starting points. A clean round-trip (estimates near truth, GMM objective
near zero) is the sanity check that the synthetic data is BLP-shaped.

Example:
  python estimate.py                         # default output/seed_0
  python estimate.py --output-dir output/seed_1
  python estimate.py --method 2s --n-starts 10
"""
from __future__ import annotations

import argparse
import os
import pickle
import time

import numpy as np
import pandas as pd
import pyblp

from solve_diagnostics import GRADIENT_TOL, extract_solve_diagnostics, second_order_ok

# Loosen pyblp's inversion thresholds so the 2SLS weighting matrix falls
# back to a pseudo-inverse rather than aborting when MD+MS is large.
pyblp.options.collinear_atol = pyblp.options.collinear_rtol = 0.0
pyblp.options.singular_tol = 1e-14
pyblp.options.pseudo_inverses = True


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--output-dir", type=str, default=None,
                   help="default: output/seed_0/")
    p.add_argument("--method", type=str, default="2s", choices=["1s", "2s"],
                   help="GMM method (1-step or 2-step)")
    p.add_argument("--n-starts", type=int, default=5,
                   help="number of optimizer starts (start 0 = truth)")
    p.add_argument("--start-seed", type=int, default=12345,
                   help="seed for sampling perturbations of the starts")
    p.add_argument("--gtol", type=float, default=1e-5)
    p.add_argument("--iv-mode", choices=["local_quadratic", "both", "diff_only"],
                   default="local_quadratic",
                   help="which demand/supply instrument blocks to include in GMM. "
                        "'local_quadratic' (default, Conlon-Gortmaker best practice) = "
                        "Gandhi-Houde local + quadratic differentiation IVs rebuilt from the "
                        "characteristics, no BLP rival sums; 'both' = BLP rivals-sum + GH local "
                        "(as stored by simulate.py); 'diff_only' = GH local only.")
    p.add_argument("--iteration-atol", type=float, default=1e-12,
                   help="SQUAREM contraction tolerance for the share inversion (default 1e-12).")
    p.add_argument("--no-optimal-iv", action="store_true",
                   help="skip the approximate-optimal-instruments re-solve (stage 2).")
    p.add_argument("--x2-vars", type=str, default=None,
                   help="comma-separated subset of {x1..x5} for X2 random-coef chars. "
                        "Enables dense-pi spec mode when set (alongside --demos-vars).")
    p.add_argument("--demos-vars", type=str, default=None,
                   help="comma-separated subset of {income, age, hh_size, education} "
                        "for the agent formulation. Enables spec mode when set.")
    p.add_argument("--cost-vars", type=str, default=None,
                   help="comma-separated subset of {w1, w2} for the supply (marginal-"
                        "cost) formulation, which is always '1 + x1 + x2 + <cost-vars>'. "
                        "Unset => both (truth). Enables spec mode when set.")
    p.add_argument("--spec-label", type=str, default=None,
                   help="when in spec mode, output goes to "
                        "<output-dir>/iv_<mode>/specs/spec_<label>/ instead of "
                        "<output-dir>/iv_<mode>/.")
    return p.parse_args()


# Variable catalogues — must match what simulate.py wrote into product_data /
# agent_data. The order matters because it determines K2 (sigma length) and D
# (pi columns), which in turn must match what beta_init / truth-projection
# assume.
_ALL_X2_VARS = ["x1", "x2", "x3", "x4", "x5"]
_ALL_DEMOS = ["income", "age", "hh_size", "education"]
_ALL_COST_VARS = ["w1", "w2"]


def parse_var_list(spec: str | None, allowed: list[str], label: str) -> list[str] | None:
    if spec is None:
        return None
    items = [v.strip() for v in spec.split(",") if v.strip()]
    bad = [v for v in items if v not in allowed]
    if bad:
        raise ValueError(f"{label}: unknown vars {bad}; allowed = {allowed}")
    if not items:
        raise ValueError(f"{label}: empty list not allowed")
    # Preserve user order; downstream pyblp formulations are order-sensitive.
    return items


def project_truth_for_spec(truth: dict, x2_vars: list[str], demo_vars: list[str]
                           ) -> tuple[np.ndarray, np.ndarray]:
    """Return (sigma_init_truth, pi_init_truth) shaped for this spec.

    sigma is diag(K2,K2) where K2 = 2 + len(x2_vars), filled from truth's
    diagonal at the corresponding indices (const, prices, then each chosen x).
    pi is (K2, D=len(demo_vars)), filled from truth.pi at the corresponding
    (k, d) indices; cells with no truth analogue stay at 0.
    """
    # Truth's X2 column order (must match simulate.py): const, prices, x1, x2, x3.
    truth_x2_order = ["const", "prices", "x1", "x2", "x3"]
    spec_x2_order = ["const", "prices"] + x2_vars  # what THIS spec estimates

    K2 = len(spec_x2_order)
    D = len(demo_vars)

    sigma_init = np.zeros((K2, K2))
    for k, name in enumerate(spec_x2_order):
        if name in truth_x2_order:
            t_idx = truth_x2_order.index(name)
            sigma_init[k, k] = float(truth["sigma"][t_idx, t_idx])
        # else 0 — truth has no random coef on this dim (e.g. x4, x5)

    truth_demo_order = ["income", "age", "hh_size", "education"]
    pi_init = np.zeros((K2, D))
    for k, x2_name in enumerate(spec_x2_order):
        if x2_name not in truth_x2_order:
            continue
        t_k = truth_x2_order.index(x2_name)
        for d, demo_name in enumerate(demo_vars):
            t_d = truth_demo_order.index(demo_name)
            pi_init[k, d] = float(truth["pi"][t_k, t_d])
    return sigma_init, pi_init


def project_truth_gamma_for_spec(truth: dict, cost_vars: list[str]) -> np.ndarray:
    """Return truth's gamma reshaped to this spec's supply (X3) columns.

    The supply formula keeps 'const, x1, x2' fixed and uses the chosen subset of
    {w1, w2}, so the spec's gamma is shorter than truth's when a cost shifter is
    dropped. gamma is concentrated out in solve(), so this is only used to align
    truth with estimates for abs_error reporting (it is *not* a starting value).
    When cost_vars == ['w1', 'w2'] this returns the full truth gamma unchanged.
    """
    # Truth's X3 column order (must match simulate.py): const, x1, x2, w1, w2.
    truth_x3_order = ["const", "x1", "x2", "w1", "w2"]
    spec_x3_order = ["const", "x1", "x2"] + cost_vars
    gamma = np.asarray(truth["gamma"]).flatten()
    return np.array([gamma[truth_x3_order.index(name)] for name in spec_x3_order])


def dense_perturb(rng: np.random.Generator, x: np.ndarray, scale: float = 0.5,
                  floor: float = 0.1) -> np.ndarray:
    """Like perturb(), but adds noise to *every* cell so structural zeros
    (e.g. pi cells the spec adds that truth never used) get nonzero starting
    values. pyblp interprets a starting zero as 'fix this element at 0', which
    we don't want in dense-pi spec mode."""
    out = x.copy()
    std = np.maximum(scale * np.abs(x), floor)
    out = out + rng.normal(0.0, std, size=x.shape)
    return out


def apply_iv_mode(product_data: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Filter and renumber instrument columns in product_data per `mode`.

    simulate.py writes BLP rivals-sum instruments first (demand 0..9, supply 0..7)
    followed by Gandhi-Houde differentiation instruments (demand 10..19, supply
    8..15). pyblp requires demand_instruments / supply_instruments to be
    contiguously numbered from 0 (utilities/basics.py: extract_matrix), so when
    we drop the BLP block we must also renumber the surviving diff block.
    """
    if mode == "both":
        return product_data

    if mode == "local_quadratic":
        # Rebuild from the exogenous characteristics (instruments do not enter the DGP, so the
        # simulated data are unchanged). Demand: the five X1/X2 characteristics; supply: the X3
        # cost shifters -- the same formulas simulate.py uses for its stored blocks.
        out = product_data.drop(columns=[c for c in product_data.columns
                                         if c.startswith("demand_instruments")
                                         or c.startswith("supply_instruments")])
        def _diff(formula: str) -> np.ndarray:
            f = pyblp.Formulation(formula)
            return np.column_stack([
                pyblp.build_differentiation_instruments(f, out, version="local"),
                pyblp.build_differentiation_instruments(f, out, version="quadratic"),
            ])
        demand_iv = _diff("0 + x1 + x2 + x3 + x4 + x5")
        supply_iv = _diff("0 + x1 + x2 + w1 + w2")
        out = out.copy()
        for k in range(demand_iv.shape[1]):
            out[f"demand_instruments{k}"] = demand_iv[:, k]
        for k in range(supply_iv.shape[1]):
            out[f"supply_instruments{k}"] = supply_iv[:, k]
        return out

    if mode == "diff_only":
        out = product_data.copy()
        out = out.drop(columns=[f"demand_instruments{k}" for k in range(10)])
        out = out.drop(columns=[f"supply_instruments{k}" for k in range(8)])
        out = out.rename(columns={f"demand_instruments{10 + k}": f"demand_instruments{k}"
                                  for k in range(10)})
        out = out.rename(columns={f"supply_instruments{8 + k}": f"supply_instruments{k}"
                                  for k in range(8)})
        return out

    raise ValueError(f"unknown iv-mode {mode!r}")


def perturb(rng: np.random.Generator, x: np.ndarray, scale: float = 0.5) -> np.ndarray:
    """Multiplicative-magnitude perturbation, leaving zeros zero."""
    mask = x != 0
    out = x.copy()
    out[mask] = x[mask] + rng.normal(0.0, scale * np.abs(x[mask]))
    return out


def flatten_params(sigma: np.ndarray, pi: np.ndarray,
                   beta: np.ndarray, gamma: np.ndarray) -> dict[str, float]:
    """Map every scalar parameter to a stable label, used for both truth and estimates."""
    out: dict[str, float] = {}
    for k in range(sigma.shape[0]):
        out[f"sigma_{k}_{k}"] = float(sigma[k, k])
    for k in range(pi.shape[0]):
        for d in range(pi.shape[1]):
            out[f"pi_{k}_{d}"] = float(pi[k, d])
    for k, v in enumerate(np.asarray(beta).flatten()):
        out[f"beta_{k}"] = float(v)
    for k, v in enumerate(np.asarray(gamma).flatten()):
        out[f"gamma_{k}"] = float(v)
    return out


def main() -> None:
    args = parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    output_dir = args.output_dir or os.path.join(here, "output", "seed_0")

    product_data = pd.read_csv(os.path.join(output_dir, "product_data.csv"))
    agent_data = pd.read_csv(os.path.join(output_dir, "agent_data.csv"))
    with open(os.path.join(output_dir, "truth.pkl"), "rb") as fh:
        truth = pickle.load(fh)

    product_data = apply_iv_mode(product_data, args.iv_mode)
    n_demand_iv = sum(c.startswith("demand_instruments") for c in product_data.columns)
    n_supply_iv = sum(c.startswith("supply_instruments") for c in product_data.columns)
    print(f"loaded {len(product_data)} product-market rows, "
          f"{len(agent_data)} agent rows from {output_dir}")
    print(f"iv-mode={args.iv_mode}: {n_demand_iv} demand IVs, {n_supply_iv} supply IVs")

    # Spec mode: --x2-vars / --demos-vars override the formulations; output
    # goes under a per-spec subdir so the canonical iv_<mode>/ run is preserved.
    x2_vars = parse_var_list(args.x2_vars, _ALL_X2_VARS, "--x2-vars")
    demo_vars = parse_var_list(args.demos_vars, _ALL_DEMOS, "--demos-vars")
    cost_vars = parse_var_list(args.cost_vars, _ALL_COST_VARS, "--cost-vars")
    spec_mode = (x2_vars is not None) or (demo_vars is not None) or (cost_vars is not None)
    if spec_mode:
        # Defaults if only some are supplied: fall back to truth's full set.
        x2_vars = x2_vars if x2_vars is not None else ["x1", "x2", "x3"]
        demo_vars = demo_vars if demo_vars is not None else list(_ALL_DEMOS)
        cost_vars = cost_vars if cost_vars is not None else list(_ALL_COST_VARS)
        if args.spec_label is None:
            label = f"x2-{'_'.join(x2_vars)}__demos-{'_'.join(demo_vars)}"
            # Only tag the cost axis when it deviates from truth, so demand-only
            # specs keep their historical labels byte-identical.
            if cost_vars != list(_ALL_COST_VARS):
                label += f"__cost-{'_'.join(cost_vars)}"
            args.spec_label = label
        print(f"spec-mode: x2_vars={x2_vars}  demos={demo_vars}  cost={cost_vars}  "
              f"label={args.spec_label}")

    variant_dir = os.path.join(output_dir, f"iv_{args.iv_mode}")
    if spec_mode:
        variant_dir = os.path.join(variant_dir, "specs", f"spec_{args.spec_label}")
    os.makedirs(variant_dir, exist_ok=True)

    if spec_mode:
        x2_formula = "1 + prices + " + " + ".join(x2_vars)
        agent_formula_str = "0 + " + " + ".join(demo_vars)
        x3_formula = "1 + x1 + x2 + " + " + ".join(cost_vars)
        # Persist the spec definition next to the outputs.
        import json
        with open(os.path.join(variant_dir, "spec.json"), "w") as fh:
            json.dump({"x2_vars": x2_vars, "demo_vars": demo_vars,
                       "cost_vars": cost_vars,
                       "iv_mode": args.iv_mode, "n_starts": args.n_starts,
                       "iteration_atol": args.iteration_atol,
                       "x2_formula": x2_formula,
                       "agent_formula": agent_formula_str,
                       "x3_formula": x3_formula}, fh, indent=2)
    else:
        x2_formula = "1 + prices + x1 + x2 + x3"
        agent_formula_str = "0 + income + age + hh_size + education"
        x3_formula = "1 + x1 + x2 + w1 + w2"

    product_formulations = (
        pyblp.Formulation("1 + prices + x1 + x2 + x3 + x4 + x5"),
        pyblp.Formulation(x2_formula),
        pyblp.Formulation(x3_formula),
    )
    agent_formulation = pyblp.Formulation(agent_formula_str)

    problem = pyblp.Problem(
        product_formulations=product_formulations,
        product_data=product_data,
        agent_formulation=agent_formulation,
        agent_data=agent_data,
        costs_type="linear",
    )
    print(problem)

    # Build initial beta vector: NaN entries get concentrated out, alpha
    # (price coefficient) must be optimized explicitly when supply is present.
    def beta_init(beta_truth: np.ndarray, alpha_start: float) -> np.ndarray:
        b = np.full(beta_truth.shape, np.nan)
        b[1] = alpha_start
        return b

    optimization = pyblp.Optimization("bfgs", {"gtol": args.gtol})
    iteration = pyblp.Iteration("squarem", {"atol": args.iteration_atol})
    rng = np.random.default_rng(args.start_seed)

    estimates_dir = os.path.join(variant_dir, "estimates")
    os.makedirs(estimates_dir, exist_ok=True)

    # Drop any existing summary up front: the per-start pickles are the durable
    # resume source, and we rewrite the summary from all of them at the end. If
    # this run is killed mid-way, leaving no summary is the safe state — the
    # next run sees it absent and rebuilds, rather than trusting a stale one
    # that predates the pickles just added (run_specs.py's resume gate).
    stale_summary = os.path.join(variant_dir, "estimates_summary.csv")
    if os.path.exists(stale_summary):
        os.remove(stale_summary)

    if spec_mode:
        # Build the truth-projected (sigma, pi) init for this spec's shape.
        # Truth-params dictionary is keyed by the spec's own parameter indices
        # so flatten_params() output matches.
        sigma_truth_proj, pi_truth_proj = project_truth_for_spec(
            truth, x2_vars, demo_vars,
        )
        gamma_truth_proj = project_truth_gamma_for_spec(truth, cost_vars)
        truth_params = flatten_params(sigma_truth_proj, pi_truth_proj,
                                      truth["beta"], gamma_truth_proj)
    else:
        truth_params = flatten_params(truth["sigma"], truth["pi"],
                                      truth["beta"], truth["gamma"])

    records: list[dict] = []
    results_by_start: dict[int, object] = {}
    for i in range(args.n_starts):
        if spec_mode:
            if i == 0:
                sigma0, pi0 = sigma_truth_proj, pi_truth_proj
                alpha0 = truth["beta"][1]
                tag = "truth"
            else:
                # Dense perturb so structural-zero cells in pi (the ones truth
                # didn't have) get nonzero starts and aren't pinned by pyblp.
                sigma0 = dense_perturb(rng, sigma_truth_proj)
                # Force sigma to remain diagonal.
                sigma0 = np.diag(np.diag(sigma0))
                pi0 = dense_perturb(rng, pi_truth_proj)
                alpha0 = float(perturb(rng, np.array([truth["beta"][1]]))[0])
                tag = f"perturbed#{i}"
        else:
            if i == 0:
                sigma0, pi0, alpha0 = truth["sigma"], truth["pi"], truth["beta"][1]
                tag = "truth"
            else:
                sigma0 = perturb(rng, truth["sigma"])
                pi0 = perturb(rng, truth["pi"])
                alpha0 = float(perturb(rng, np.array([truth["beta"][1]]))[0])
                tag = f"perturbed#{i}"

        pkl_path = os.path.join(estimates_dir, f"start_{i:02d}.pkl")
        if os.path.exists(pkl_path):
            with open(pkl_path, "rb") as fh:
                res = pickle.load(fh)
            obj = float(res.objective)
            converged = bool(getattr(res, "converged", True))
            records.append({
                "start_id": i, "tag": tag, "objective": obj,
                "converged": converged, "elapsed_sec": float("nan"),
                "error_class": "",
                "estimates": flatten_params(res.sigma, res.pi, res.beta, res.gamma),
                "diagnostics": extract_solve_diagnostics(res, stage="solve", seed=i),
            })
            results_by_start[i] = res
            print(f"  start {i:>2} ({tag:>13s}): resumed from disk  "
                  f"objective = {obj:.6e}  converged={converged}")
            continue

        t0 = time.perf_counter()
        try:
            res = problem.solve(
                sigma=sigma0, pi=pi0,
                beta=beta_init(truth["beta"], alpha0),
                optimization=optimization,
                iteration=iteration,
                method=args.method,
            )
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            print(f"  start {i} ({tag}): solve failed — {exc.__class__.__name__}: {exc}")
            records.append({
                "start_id": i, "tag": tag, "objective": np.nan,
                "converged": False, "elapsed_sec": elapsed,
                "error_class": exc.__class__.__name__, "estimates": None,
                "diagnostics": extract_solve_diagnostics(
                    exc, stage="solve", seed=i, elapsed_sec=elapsed),
            })
            continue
        elapsed = time.perf_counter() - t0

        with open(pkl_path, "wb") as fh:
            pickle.dump(res, fh)

        obj = float(res.objective)
        # pyblp ProblemResults exposes optimizer success differently across
        # versions; fall back to "solve returned" = converged for older builds.
        converged = bool(getattr(res, "converged", True))
        print(f"  start {i:>2} ({tag:>13s}): objective = {obj:.6e}  "
              f"converged={converged}  ({elapsed:.1f}s)")
        records.append({
            "start_id": i, "tag": tag, "objective": obj,
            "converged": converged, "elapsed_sec": elapsed,
            "error_class": "",
            "estimates": flatten_params(res.sigma, res.pi, res.beta, res.gamma),
            "diagnostics": extract_solve_diagnostics(
                res, stage="solve", seed=i, elapsed_sec=elapsed),
        })
        results_by_start[i] = res

    def _rows(recs: list[dict]) -> list[dict]:
        rows: list[dict] = []
        for rec in recs:
            est = rec["estimates"]
            diag = rec.get("diagnostics", {})
            for pname, tval in truth_params.items():
                evalue = est[pname] if est is not None else np.nan
                row = {
                    "start_id": rec["start_id"],
                    "tag": rec["tag"],
                    "param_name": pname,
                    "truth": tval,
                    "estimate": evalue,
                    "abs_error": abs(evalue - tval) if est is not None else np.nan,
                    "objective": rec["objective"],
                    "converged": rec["converged"],
                    "elapsed_sec": rec["elapsed_sec"],
                    "error_class": rec["error_class"],
                    "iteration_atol": args.iteration_atol,
                }
                # Add the richer solve diagnostics, but never clobber the columns
                # above — downstream (run_specs.aggregate) relies on their dtypes.
                row.update({k: v for k, v in diag.items() if k not in row})
                rows.append(row)
        return rows

    def _verified(rec: dict) -> bool:
        d = rec.get("diagnostics", {}) or {}
        return second_order_ok(rec["converged"], d.get("projected_gradient_norm"),
                               d.get("hessian_min_eig"), d.get("hessian_max_eig"))

    rows = _rows(records)
    summary_path = os.path.join(variant_dir, "estimates_summary.csv")
    pd.DataFrame(rows).to_csv(summary_path, index=False)
    n_pkl = sum(1 for r in records if r["estimates"] is not None)
    print(f"\nwrote {summary_path} ({len(rows)} rows)")
    print(f"wrote {n_pkl} pickle(s) to {estimates_dir}/")

    # ---------------- Stage 2: approximate optimal instruments ----------------
    # Conlon-Gortmaker: re-solve with (approximate) optimal instruments, but ONLY from verified
    # local minima -- optimal instruments evaluated at a saddle point or a non-converged stop
    # are built at the wrong theta. Exactly identified => 1-step GMM.
    opt_records: list[dict] = []
    if not args.no_optimal_iv:
        print("\n=== Stage 2: approximate optimal instruments (verified minima only) ===")
        for rec in records:
            i, tag = rec["start_id"], rec["tag"]
            base = {"start_id": i, "tag": tag, "objective": np.nan, "converged": np.nan,
                    "elapsed_sec": float("nan"), "estimates": None}
            if rec["estimates"] is None:
                opt_records.append({**base, "error_class": "Stage1Failed",
                                    "diagnostics": {"note": "stage-1 solve raised"}})
                continue
            if not _verified(rec):
                d = rec.get("diagnostics", {}) or {}
                reason = (f"not a verified minimum (converged={rec['converged']}, "
                          f"grad={d.get('projected_gradient_norm')}, "
                          f"min_eig={d.get('hessian_min_eig')})")
                print(f"  start {i:>2}: skipped -- {reason}")
                opt_records.append({**base, "error_class": "OptimalIVSkipped",
                                    "diagnostics": {"note": reason}})
                continue
            res = results_by_start[i]
            opt_pkl = os.path.join(estimates_dir, f"start_{i:02d}_optiv.pkl")
            t0 = time.perf_counter()
            try:
                if os.path.exists(opt_pkl):
                    with open(opt_pkl, "rb") as fh:
                        opt_res = pickle.load(fh)
                else:
                    opt_problem = res.compute_optimal_instruments(method="approximate").to_problem()
                    opt_res = opt_problem.solve(
                        sigma=res.sigma, pi=res.pi,
                        beta=beta_init(truth["beta"], float(np.asarray(res.beta).flatten()[1])),
                        optimization=optimization, iteration=iteration, method="1s",
                    )
                    with open(opt_pkl, "wb") as fh:
                        pickle.dump(opt_res, fh)
            except Exception as exc:  # noqa: BLE001 -- one bad re-solve must not kill the run
                elapsed = time.perf_counter() - t0
                print(f"  start {i:>2}: optimal-IV re-solve failed — {exc.__class__.__name__}: {exc}")
                opt_records.append({**base, "converged": False, "elapsed_sec": elapsed,
                                    "error_class": exc.__class__.__name__,
                                    "diagnostics": extract_solve_diagnostics(
                                        exc, stage="stage2_opt_iv", seed=i, elapsed_sec=elapsed)})
                continue
            elapsed = time.perf_counter() - t0
            conv = bool(getattr(opt_res, "converged", True))
            print(f"  start {i:>2}: optimal-IV objective = {float(opt_res.objective):.6e}  "
                  f"converged={conv}  ({elapsed:.1f}s)")
            opt_records.append({
                "start_id": i, "tag": tag, "objective": float(opt_res.objective),
                "converged": conv, "elapsed_sec": elapsed, "error_class": "",
                "estimates": flatten_params(opt_res.sigma, opt_res.pi, opt_res.beta, opt_res.gamma),
                "diagnostics": extract_solve_diagnostics(
                    opt_res, stage="stage2_opt_iv", seed=i, elapsed_sec=elapsed),
            })
        opt_path = os.path.join(variant_dir, "estimates_summary_optimal_iv.csv")
        pd.DataFrame(_rows(opt_records)).to_csv(opt_path, index=False)
        print(f"wrote {opt_path}")

    # ---------------- Convergence counts ----------------
    def _counts(stage: str, recs: list[dict]) -> dict:
        # A solve that raised is an error, not a "did not converge" (its converged flag is False).
        conv = sum(1 for r in recs if r["converged"] is True and not r["error_class"])
        notc = sum(1 for r in recs if r["converged"] is False and not r["error_class"])
        return {"stage": stage, "n_runs": len(recs), "n_converged": conv,
                "n_not_converged": notc, "n_error_or_skipped": len(recs) - conv - notc,
                "n_valid": sum(1 for r in recs if r["estimates"] is not None and _verified(r)),
                "iteration_atol": args.iteration_atol}
    counts = [_counts("stage1", records)]
    if not args.no_optimal_iv:
        counts.append(_counts("optimal_iv", opt_records))
    counts_df = pd.DataFrame(counts)
    counts_df.to_csv(os.path.join(variant_dir, "convergence_counts.csv"), index=False)
    print("\n=== Convergence counts (valid = converged + gradient <= "
          f"{GRADIENT_TOL:g} + PD Hessian) ===")
    print(counts_df.to_string(index=False))

    # Best = lowest-objective VERIFIED minimum; fall back (with a warning) only for the printout.
    usable = [r for r in records if r["estimates"] is not None]
    if not usable:
        raise RuntimeError("every optimizer start failed")
    verified = [r for r in usable if _verified(r)]
    if not verified:
        print("\nWARNING: no start is a verified minimum; showing the lowest-objective start "
              "for reference only (it is NOT a valid estimate).")
    best_rec = min(verified or usable, key=lambda r: r["objective"])
    best_results = results_by_start[best_rec["start_id"]]
    best_obj = best_rec["objective"]

    print(f"\nbest {'valid ' if verified else ''}start of {args.n_starts}: "
          f"#{best_rec['start_id']} objective = {best_obj:.6e}")
    print(best_results)

    print("\n=== Truth vs estimate ===")
    print("\nSigma (diagonal):")
    print("  truth    :", np.diag(truth["sigma"]))
    print("  estimate :", np.diag(best_results.sigma))

    print("\nPi:")
    print("  truth    :\n", truth["pi"])
    print("  estimate :\n", best_results.pi)

    print("\nBeta:")
    print("  truth    :", truth["beta"])
    print("  estimate :", best_results.beta.flatten())

    print("\nGamma:")
    print("  truth    :", truth["gamma"])
    print("  estimate :", best_results.gamma.flatten())


if __name__ == "__main__":
    main()
