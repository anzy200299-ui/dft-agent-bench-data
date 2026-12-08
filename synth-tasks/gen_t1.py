#!/usr/bin/env python3
"""T1 vc_relax GT 生成: 实算 QE 弛豫 → 提取最终结构 → 交叉验证 → 写任务 JSON."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import (MATERIALS, SYNTH, build_cell, write_pw_input, run_pw,
                    parse_final, cell_params, symmetry, advisory_for)


def gen_t1(m):
    tid = f"SYN_{m['tier']}_T1_{m['id']}_vc_relax"
    wd = SYNTH / "gt_runs" / tid
    wd.mkdir(parents=True, exist_ok=True)
    cell, sites = build_cell(m)
    nspin = 2 if m.get("magnetic") else 1
    smearing = m["tier"] == "M3" or m["proto"] in ("fcc", "bcc") and len(m["els"]) == 1
    inp = wd / "relax.in"
    write_pw_input(m, inp, "vc-relax", cell, sites,
                   kmesh=(10, 10, 10), ecut=60, nspin=nspin,
                   seeds=m.get("seed"), smearing=smearing)
    t0 = time.monotonic()
    ok, txt = run_pw(inp, wd / "relax.out", np=4, timeout=3600)
    wall = time.monotonic() - t0
    if not ok:
        return dict(id=tid, status="QE_FAILED", wall=wall)
    fin = parse_final(txt)
    if "cell" not in fin or "sites" not in fin:
        return dict(id=tid, status="NO_FINAL_CELL", wall=wall)
    cp = cell_params(fin["cell"])
    sym = symmetry(fin["cell"], fin["sites"])
    # 交叉验证
    checks = []
    ref = m.get("ref", {})
    if "a_prim" in ref:
        rel = abs(cp["a"] - ref["a_prim"]) / ref["a_prim"]
        checks.append(("a_vs_ref", round(float(rel), 4), bool(rel < 0.03)))
    if "a_conv" in ref:
        rel = abs(cp["a"] - ref["a_conv"]) / ref["a_conv"]
        checks.append(("a_vs_ref", round(float(rel), 4), bool(rel < 0.03)))
    if "sg" in ref:
        checks.append(("sg_vs_ref", int(sym["space_group_number"]), bool(int(sym["space_group_number"]) == ref["sg"])))
    gt = {
        "a": {"value": cp["a"], "unit": "angstrom", "tolerance": 0.01, "rule": "relative"},
        "b": {"value": cp["b"], "unit": "angstrom", "tolerance": 0.01, "rule": "relative"},
        "c": {"value": cp["c"], "unit": "angstrom", "tolerance": 0.01, "rule": "relative"},
        "alpha": {"value": cp["alpha"], "unit": "degree", "tolerance": 1.0, "rule": "absolute"},
        "beta": {"value": cp["beta"], "unit": "degree", "tolerance": 1.0, "rule": "absolute"},
        "gamma": {"value": cp["gamma"], "unit": "degree", "tolerance": 1.0, "rule": "absolute"},
        "space_group_number": {"value": int(sym["space_group_number"]), "rule": "exact"},
        "point_group": {"value": sym["point_group"], "rule": "exact"},
        "crystal_system": {"value": sym["crystal_system"], "rule": "exact"},
    }
    weights = {"a": .2, "b": .2, "c": .2, "alpha": .05, "beta": .05, "gamma": .05, "space_group_number": .25}
    extract = list(gt.keys())
    if nspin == 2 and "tot_mag" in fin:
        gt["total_magnetization_per_cell"] = {"value": fin["tot_mag"], "unit": "bohr_mag/cell", "tolerance": 0.5, "rule": "absolute"}
        gt["absolute_magnetization_per_cell"] = {"value": fin.get("abs_mag", fin["tot_mag"]), "unit": "bohr_mag/cell", "tolerance": 0.5, "rule": "absolute"}
        weights = {"a": .1, "b": .1, "c": .1, "alpha": .05, "beta": .05, "gamma": .05,
                   "space_group_number": .1, "point_group": .05, "crystal_system": .05,
                   "total_magnetization_per_cell": .2, "absolute_magnetization_per_cell": .15}
        extract = list(gt.keys())
    lc = {"a": cp["a"], "b": cp["b"], "c": cp["c"]}
    la = {"alpha": cp["alpha"], "beta": cp["beta"], "gamma": cp["gamma"]}
    task = {
        "schema_version": "1.3",
        "id": tid,
        "difficulty": {"material_tier": m["tier"], "task_tier": "T1", "overall_level": None},
        "material": {
            "formula": "".join(m["els"]),
            "name": m["id"].replace("_", " "),
            "structure": m["proto"],
            "space_group": "", "space_group_number": ref.get("sg", sym["space_group_number"]),
            "atoms_per_primitive_cell": len(sites),
            "advisory_notes": advisory_for(m) + (" " + m["note"] if m.get("note") else ""),
            "reference_source": {"database": "synthetic (weakness-targeted)", "id": tid, "url": ""},
            "initial_structure": {
                "source": "experimental/MP initial guess",
                "note": "Initial cell in angstrom (explicit vectors). Run QE vc-relax.",
                "lattice_type": "primitive" if m["proto"] != "perovskite" else "conventional",
                "lattice_constants_angstrom": {"a": m["a0"], "b": m["a0"], "c": m["a0"]} if m["proto"] == "perovskite" else lc,
                "lattice_angles_degree": {"alpha": 90, "beta": 90, "gamma": 90} if m["proto"] == "perovskite" else la,
                "atomic_positions_crystal": [
                    {"element": e, "position": f} for e, f in build_cell(m)[1]],
                "cell_vectors_angstrom": build_cell(m)[0],
            },
            "pseudopotential": {"family": "GBRV_USPP_PBE_v1.5", "relativistic": "scalar",
                                 "files": {__import__("re").sub(r"\d+$", "", e): f"{__import__('re').sub(r'[0-9]+$','',e)}.upf" for e in {e for e, _ in sites}}},
        },
        "task": {"type": "vc_relax", "prompt": None, "policy": {"network_allowed": False}},
        "evaluator": {"type": "qe_vc_relax_output", "extract_fields": extract,
                       "data_sources": {"primary": "relax.out"},
                       "extraction_method": "pymatgen_spacegroup_analyzer" if nspin == 1 else "custom",
                       "extraction_config": {"symprec": 0.001, "angle_tolerance": 5}},
        "ground_truth": gt,
        "scoring": {"aggregate": "all_fields_weighted", "field_weights": weights,
                     "pass_criterion": "all_fields_passed", "partial_credit": True},
        "synth_meta": {"weakness_targets": m["weak"], "gt_wall_s": round(wall, 1),
                        "cross_checks": checks,
                        "gt_settings": {"ecutwfc": 60, "kmesh": [10, 10, 10], "nspin": nspin,
                                         "smearing": "mv 0.02" if smearing else None}},
    }
    # 注意: 初始结构给的是猜测值(实验), 不是 GT — 修正 initial_structure 用 build_cell 的原始
    task["material"]["initial_structure"]["lattice_constants_angstrom"] = (
        {"a": m["a0"], "b": m["a0"], "c": m["a0"]} if m["proto"] == "perovskite"
        else _params_of(build_cell(m)[0]))
    task["material"]["initial_structure"]["lattice_angles_degree"] = (
        {"alpha": 90, "beta": 90, "gamma": 90} if m["proto"] == "perovskite"
        else _angles_of(build_cell(m)[0]))
    outdir = SYNTH / "tasks" / f"SYN_{m['tier']}_T1"
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / f"{tid}.json").write_text(json.dumps(task, indent=1, ensure_ascii=False))
    return dict(id=tid, status="OK", wall=round(wall, 1), checks=checks,
                a=round(cp["a"], 4), sg=sym["space_group_number"])


def _params_of(cell):
    cp = cell_params(cell)
    return {"a": cp["a"], "b": cp["b"], "c": cp["c"]}


def _angles_of(cell):
    cp = cell_params(cell)
    return {"alpha": cp["alpha"], "beta": cp["beta"], "gamma": cp["gamma"]}


if __name__ == "__main__":
    only = sys.argv[1] if len(sys.argv) > 1 else None
    results = []
    for m in MATERIALS:
        if m.get("task"):
            continue
        if only and only not in m["id"]:
            continue
        print(f"[gen_t1] {m['id']} ...", flush=True)
        r = gen_t1(m)
        print("  →", r, flush=True)
        results.append(r)
    (SYNTH / "review" / "t1_generation_log.json").write_text(json.dumps(results, indent=1))
