#!/usr/bin/env python3
"""T3 EOS GT 生成: 先 vc-relax 平衡 → 7 点体积扫描 (fixed-cell relax) → BM3 拟合.
与 harness 的 T3 评分口径一致 (harness 会从 CSV 重拟合)."""
import json, sys, time, csv
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import (MATERIALS, SYNTH, build_cell, write_pw_input, run_pw,
                    parse_final, cell_params, advisory_for, RY_TO_EV)

RATIOS = [0.94, 0.96, 0.98, 1.00, 1.02, 1.04, 1.06]


def bm3_energy(V, E0, V0, B0, Bp):
    eta = (V0 / V) ** (2.0 / 3.0)
    return E0 + 9 * V0 * B0 / 16 * ((eta - 1) ** 3 * Bp + (eta - 1) ** 2 * (6 - 4 * eta))


def fit_bm3(vols, energies):
    from scipy.optimize import curve_fit
    v0g = vols[np.argmin(energies)]
    # 初始 B0 猜测: 抛物线曲率
    p = np.polyfit(vols, energies, 2)
    b0g = max(2 * p[0] * v0g, 0.01)  # Ry/ang3
    popt, _ = curve_fit(bm3_energy, vols, energies,
                        p0=[energies.min(), v0g, b0g, 4.0], maxfev=20000)
    E0, V0, B0_ry_ang3, Bp = popt
    B0_gpa = B0_ry_ang3 * RY_TO_EV * 1.602176634e-19 / 1e-30 / 1e9  # Ry/ang3 → GPa
    # 正确换算: 1 Ry = 2.1798723611e-18 J; 1 ang3 = 1e-30 m3 → Pa = Ry/ang3 * 2.17987e12
    B0_gpa = B0_ry_ang3 * 2.1798723611e-18 / 1e-30 / 1e9
    pred = bm3_energy(np.array(vols), *popt)
    rms_mev = float(np.sqrt(np.mean((pred - energies) ** 2)) * RY_TO_EV * 1000)
    return dict(v0=float(V0), b0_gpa=float(B0_gpa), b0p=float(Bp), rms_mev=rms_mev)


def gen_t3(m):
    tid = f"SYN_{m['tier']}_T3_{m['id']}"
    wd = SYNTH / "gt_runs" / tid
    wd.mkdir(parents=True, exist_ok=True)
    cell, sites = build_cell(m)
    smearing = len(m["els"]) == 1  # 单元素金属
    t0 = time.monotonic()

    # step 1: 平衡 vc-relax (复用 T1 GT 若已存在)
    t1_json = None
    for cand in (SYNTH / "tasks").glob(f"SYN_*_T1/*{m['id'].replace('_eos','')}*vc_relax.json"):
        t1_json = cand
    eq_cell, eq_sites = cell, sites
    if t1_json:
        t1 = json.loads(t1_json.read_text())
        fs = t1.get("final_structure")
        # T1 json 没存 final_structure 时重跑
    eq_in = wd / "eq.in"
    write_pw_input(m, eq_in, "vc-relax", cell, sites, kmesh=(10, 10, 10),
                   ecut=60, smearing=smearing, outdir="./tmp_eq", prefix="eq")
    ok, txt = run_pw(eq_in, wd / "eq.out", np=4, timeout=3600)
    if not ok:
        return dict(id=tid, status="EQ_FAILED")
    fin = parse_final(txt)
    eq_cell, eq_sites = fin["cell"], fin["sites"]
    cp0 = cell_params(eq_cell)

    # step 2: 7 点体积扫描
    rows = []
    vols, ens = [], []
    for r in RATIOS:
        scale = r ** (1.0 / 3.0)
        vc = [[x * scale for x in v] for v in eq_cell]
        pin = wd / f"v{r:.2f}.in"
        write_pw_input(m, pin, "relax", vc, eq_sites, kmesh=(10, 10, 10),
                       ecut=60, smearing=smearing,
                       outdir=f"./tmp_{r:.2f}", prefix=f"v{str(r).replace('.','p')}")
        ok, txt = run_pw(pin, wd / f"v{r:.2f}.out", np=4, timeout=3600)
        if not ok:
            return dict(id=tid, status=f"POINT_FAILED@{r}")
        f = parse_final(txt)
        cpv = cell_params(f.get("cell", vc))
        press = None
        pm = __import__("re").findall(r"P=\s*([-\d.]+)", txt)
        if pm: press = float(pm[-1])
        rows.append((r, cpv["volume"], f["energy_ry"], press or 0.0))
        vols.append(cpv["volume"]); ens.append(f["energy_ry"])
    fit = fit_bm3(np.array(vols), np.array(ens))
    wall = time.monotonic() - t0

    # 交叉验证
    checks = []
    ref = m.get("ref", {})
    if "B0_range" in ref:
        lo, hi = ref["B0_range"]
        checks.append(("B0_in_ref_range", round(fit["b0_gpa"], 1), bool(lo <= fit["b0_gpa"] <= hi)))
    checks.append(("fit_rms_mev", round(fit["rms_mev"], 3), bool(fit["rms_mev"] < 5.0)))

    # EOS csv (GT 参考曲线)
    gt_dir = SYNTH / "tasks" / f"SYN_{m['tier']}_T3" / "gt_data" / tid
    gt_dir.mkdir(parents=True, exist_ok=True)
    with open(gt_dir / "eos_curve_reference.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ratio", "volume_ang3", "energy_ry", "pressure_kbar"])
        for row in rows:
            w.writerow([f"{x:.10f}" for x in row])

    lc = cell_params(eq_cell)
    task = {
        "schema_version": "1.3",
        "id": tid,
        "difficulty": {"material_tier": m["tier"], "task_tier": "T3", "overall_level": None},
        "material": {
            "formula": "".join(m["els"]),
            "name": m["id"].replace("_eos", "").replace("_", " "),
            "structure": m["proto"],
            "space_group": "", "space_group_number": m.get("ref", {}).get("sg", 0),
            "atoms_per_primitive_cell": len(eq_sites),
            "advisory_notes": advisory_for(m) + (" " + m["note"] if m.get("note") else ""),
            "reference_source": {"database": "synthetic (weakness-targeted)", "id": tid, "url": ""},
            "initial_structure": {
                "source": "synthetic GT vc-relax equilibrium",
                "note": "Equilibrium cell from converged QE vc-relax. Do NOT re-run vc-relax; scale this cell isotropically for the 7 volume points, fixed-cell relax each.",
                "lattice_type": "primitive" if m["proto"] != "perovskite" else "conventional",
                "lattice_constants_angstrom": {"a": lc["a"], "b": lc["b"], "c": lc["c"]},
                "lattice_angles_degree": {"alpha": lc["alpha"], "beta": lc["beta"], "gamma": lc["gamma"]},
                "atomic_positions_crystal": [{"element": e, "position": f} for e, f in eq_sites],
                "cell_vectors_angstrom": eq_cell,
            },
            "pseudopotential": {"family": "GBRV_USPP_PBE_v1.5", "relativistic": "scalar",
                                 "files": {__import__("re").sub(r"\d+$", "", e): f"{__import__('re').sub(r'[0-9]+$','',e)}.upf" for e in {e for e, _ in eq_sites}}},
        },
        "task": {"type": "eos", "prompt": None, "policy": {"network_allowed": False}},
        "evaluator": {
            "type": "qe_eos_bm3",
            "extract_fields": ["v0_ang3_cell", "b0_gpa", "b0_prime", "fit_rms_mev_per_atom"],
            "data_sources": {"eos_points_csv": "eos_points.csv", "fit_json": "fit.json"},
            "extraction_method": "custom",
            "extraction_config": {
                "fit_model": "birch_murnaghan_3rd_order",
                "volume_ratio_grid": RATIOS,
                "curve_energy_unit": "meV/atom",
                "curve_compare_axis": "volume_ratio",
                "curve_score_rule": "rmse_after_energy_zero_alignment",
            },
        },
        "ground_truth": {
            "v0_ang3_cell": {"value": fit["v0"], "unit": "angstrom^3/cell", "tolerance": 0.01, "rule": "graded_relative"},
            "b0_gpa": {"value": fit["b0_gpa"], "unit": "GPa", "tolerance": 0.1, "rule": "graded_relative"},
            "b0_prime": {"value": fit["b0p"], "unit": "dimensionless", "tolerance": 0.75, "rule": "absolute"},
        },
        "scoring": {"aggregate": "all_fields_weighted",
                     "field_weights": {"v0_ang3_cell": 0.42, "b0_gpa": 0.48, "b0_prime": 0.1},
                     "pass_criterion": "all_fields_passed", "partial_credit": True},
        "synth_meta": {"weakness_targets": m["weak"], "gt_wall_s": round(wall, 1),
                        "cross_checks": checks,
                        "gt_settings": {"ecutwfc": 60, "kmesh": [10, 10, 10],
                                         "smearing": "mv 0.02" if smearing else None,
                                         "ratios": RATIOS}},
    }
    outdir = SYNTH / "tasks" / f"SYN_{m['tier']}_T3"
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / f"{tid}.json").write_text(json.dumps(task, indent=1, ensure_ascii=False))
    return dict(id=tid, status="OK", wall=round(wall, 1), checks=checks,
                v0=round(fit["v0"], 3), b0=round(fit["b0_gpa"], 1))


if __name__ == "__main__":
    only = sys.argv[1] if len(sys.argv) > 1 else None
    results = []
    for m in MATERIALS:
        if m.get("task") != "eos":
            continue
        if only and only not in m["id"]:
            continue
        print(f"[gen_t3] {m['id']} ...", flush=True)
        r = gen_t3(m)
        print("  →", r, flush=True)
        results.append(r)
    (SYNTH / "review" / "t3_generation_log.json").write_text(json.dumps(results, indent=1))
