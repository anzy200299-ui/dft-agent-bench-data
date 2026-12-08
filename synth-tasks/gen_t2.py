#!/usr/bin/env python3
"""T2 bands_dos GT 生成: SCF → NSCF(bands, seekpath kpath) → bands.x →
NSCF(dos, 密网格) → dos.x. 输出 GT: gap/gap_type/VBM/CBM k标签/E_F/DOS 曲线."""
import json, sys, time, re
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import (MATERIALS, SYNTH, build_cell, write_pw_input, run_pw,
                    parse_final, cell_params, advisory_for, RY_TO_EV, PSEUDO, QE_BIN)
import subprocess


def seekpath_kpoints(cell, sites):
    from pymatgen.core import Structure, Lattice
    from pymatgen.symmetry.bandstructure import HighSymmKpath
    els = [re.sub(r"\d+$", "", e) for e, _ in sites]
    st = Structure(Lattice(cell), els, [f for _, f in sites])
    kp = HighSymmKpath(st, path_type="hinuma")
    kpts = kp.kpath
    path = kpts["path"]
    pts = kpts["kpoints"]
    # 展开成显式 crystal 列表, 每段 20 点
    lines = []
    labels = []
    for seg in path:
        for i in range(len(seg) - 1):
            k1, k2 = np.array(pts[seg[i]]), np.array(pts[seg[i+1]])
            for j in range(20):
                k = k1 + (k2 - k1) * j / 19 if i == len(seg) - 2 else k1 + (k2 - k1) * j / 20
                lines.append(k)
            labels.append((len(lines) - (20 if i == len(seg)-2 else 20), seg[i]))
    lines = np.array(lines)
    card = "K_POINTS crystal\n" + str(len(lines)) + "\n"
    for k in lines:
        card += f"  {k[0]:.8f} {k[1]:.8f} {k[2]:.8f} 1.0\n"
    return card, lines, pts, path


def gen_t2(m):
    tid = f"SYN_{m['tier']}_T2_{m['id']}"
    wd = SYNTH / "gt_runs" / tid
    wd.mkdir(parents=True, exist_ok=True)
    cell, sites = build_cell(m)
    is_metal = m.get("ref", {}).get("gap_type") == "metal"
    t0 = time.monotonic()

    # step 0: 平衡结构 (vc-relax)
    eq_in = wd / "eq.in"
    write_pw_input(m, eq_in, "vc-relax", cell, sites, kmesh=(10, 10, 10),
                   ecut=60, smearing=is_metal, outdir="./tmp", prefix=m["id"])
    ok, txt = run_pw(eq_in, wd / "eq.out", np=4, timeout=3600)
    if not ok:
        return dict(id=tid, status="EQ_FAILED")
    fin = parse_final(txt)
    eq_cell, eq_sites = fin["cell"], fin["sites"]

    # step 1: SCF (共享 tmp/prefix 供 NSCF)
    scf_in = wd / "scf.in"
    write_pw_input(m, scf_in, "scf", eq_cell, eq_sites, kmesh=(12, 12, 12),
                   ecut=60, smearing=is_metal, outdir="./tmp", prefix=m["id"])
    ok, txt = run_pw(scf_in, wd / "scf.out", np=4)
    if not ok:
        return dict(id=tid, status="SCF_FAILED")

    # step 2: NSCF bands along seekpath
    card, klines, kpts_labels, path = seekpath_kpoints(eq_cell, eq_sites)
    bands_in = wd / "bands.in"
    write_pw_input(m, bands_in, "bands", eq_cell, eq_sites,
                   ecut=60, smearing=is_metal, outdir="./tmp", prefix=m["id"],
                   extra_system=f"nbnd = {max(16, len(eq_sites)*8)}",
                   kpoints_card=card)
    ok, txt = run_pw(bands_in, wd / "bands.out", np=4, timeout=3600)
    if not ok:
        return dict(id=tid, status="BANDS_NSCF_FAILED")

    # step 3: bands.x → bands.dat
    bx_in = wd / "bandsx.in"
    bx_in.write_text(f"&BANDS\n  prefix = '{m['id']}'\n  outdir = './tmp'\n  filband = 'bands.dat'\n/\n")
    with open(wd / "bandsx.out", "w") as f:
        r = subprocess.run([str(QE_BIN/"mpirun"), "-np", "4", str(QE_BIN/"bands.x"),
                            "-in", "bandsx.in"], stdout=f, stderr=subprocess.STDOUT,
                           cwd=str(wd), timeout=1200)
    if not (wd / "bands.dat").exists():
        return dict(id=tid, status="BANDS_X_FAILED")

    # step 4: NSCF dos (密网格)
    dos_nscf_in = wd / "dos_nscf.in"
    write_pw_input(m, dos_nscf_in, "nscf", eq_cell, eq_sites, kmesh=(16, 16, 16),
                   ecut=60, smearing=True,  # dos 一律 tetrahedra 不行就 smearing; 用 occupations='tetrahedra' 更准
                   extra_system=f"nbnd = {max(16, len(eq_sites)*8)}",
                   outdir="./tmp", prefix=m["id"])
    # 改用 tetrahedra (QE dos 标准)
    s = dos_nscf_in.read_text().replace("occupations = 'smearing'", "occupations = 'tetrahedra_lin'")
    s = re.sub(r"\n\s*smearing = 'mv', degauss = 0.02", "", s)
    dos_nscf_in.write_text(s)
    ok, txt = run_pw(dos_nscf_in, wd / "dos_nscf.out", np=4, timeout=3600)
    if not ok:
        return dict(id=tid, status="DOS_NSCF_FAILED")
    fin_dos = parse_final(txt)
    e_fermi = fin_dos.get("e_fermi")

    # step 5: dos.x
    dx_in = wd / "dosx.in"
    dx_in.write_text(f"&DOS\n  prefix = '{m['id']}'\n  outdir = './tmp'\n  fildos = 'dos.dat'\n  Emin = {e_fermi-15:.3f}\n  Emax = {e_fermi+15:.3f}\n  DeltaE = 0.05\n/\n")
    with open(wd / "dosx.out", "w") as f:
        r = subprocess.run([str(QE_BIN/"mpirun"), "-np", "4", str(QE_BIN/"dos.x"),
                            "-in", "dosx.in"], stdout=f, stderr=subprocess.STDOUT,
                            cwd=str(wd), timeout=1200)
    if not (wd / "dos.dat").exists():
        return dict(id=tid, status="DOS_X_FAILED")

    # ── 提取 gap / VBM / CBM ──
    # bands.dat 头: &plot nbnd= N, nks= M /
    dat = (wd / "bands.dat").read_text()
    hdr = re.search(r"nbnd=\s*(\d+),\s*nks=\s*(\d+)", dat)
    nbnd, nks = int(hdr.group(1)), int(hdr.group(2))
    body = dat[hdr.end():]
    # 去掉 fortran namelist 结束的 '/' 与可能的 &plot 头
    toks = [t for t in body.replace("/", " ").split() if t not in ("&plot",)]
    vals = [float(x) for x in toks]
    per = 3 + nbnd
    eig = np.array(vals).reshape(nks, per)
    kvecs = eig[:, :3]
    bands_ev = eig[:, 3:]  # bands.x 输出 eV
    # 占据数: 从 scf 输出 number of electrons
    nelec = float(re.search(r"number of electrons\s+=\s+([\d.]+)", (wd/"scf.out").read_text()).group(1))
    nocc = int(round(nelec / 2))
    vbm = bands_ev[:, nocc-1].max()
    cbm = bands_ev[:, nocc].min()
    gap = float(cbm - vbm)
    iv = np.unravel_index(np.argmax(bands_ev[:, nocc-1]), bands_ev[:, nocc-1].shape)[0]
    ic = np.unravel_index(np.argmin(bands_ev[:, nocc]), bands_ev[:, nocc].shape)[0]
    kv, kc = kvecs[iv], kvecs[ic]
    if is_metal or gap < 0.05:
        gap_type = "metal"; gap = 0.0
        vbm_label = cbm_label = "N/A"
    else:
        same = np.linalg.norm(kv - kc) < 1e-3
        gap_type = "direct" if same else "indirect"
        def label_of(k):
            for name, kk in kpts_labels.items():
                if np.linalg.norm(np.array(kk) - k) < 1e-3:
                    return "GAMMA" if name in ("\\Gamma", "GAMMA", "Γ") else name
            return f"({k[0]:.3f}, {k[1]:.3f}, {k[2]:.3f})"
        vbm_label, cbm_label = label_of(kv), label_of(kc)

    # 交叉验证
    checks = []
    ref = m.get("ref", {})
    if "gap_type" in ref:
        checks.append(("gap_type_vs_ref", gap_type, bool(gap_type == ref["gap_type"])))
    if "gap_range" in ref:
        lo, hi = ref["gap_range"]
        checks.append(("gap_in_range", round(gap, 3), bool(lo <= gap <= hi)))

    # DOS 参考曲线 (E-Ef, states/eV/cell) — 与原题 dos_reference.dat 同格式
    gt_dir = SYNTH / "tasks" / f"SYN_{m['tier']}_T2" / "gt_data" / tid
    gt_dir.mkdir(parents=True, exist_ok=True)
    dos_arr = np.loadtxt(wd / "dos.dat", comments="#")
    with open(gt_dir / "dos_reference.dat", "w") as f:
        f.write(f"# E-Ef(eV)  DOS(states/eV/cell)  IntDOS   Ef={e_fermi:.6f} eV\n")
        for row in dos_arr:
            f.write(f"{row[0]-e_fermi:.6f} {row[1]:.8f} {row[2]:.8f}\n")

    lc = cell_params(eq_cell)
    task = {
        "schema_version": "1.3",
        "id": tid,
        "difficulty": {"material_tier": m["tier"], "task_tier": "T2", "overall_level": None},
        "material": {
            "formula": "".join(m["els"]),
            "name": m["id"].replace("_bd", "").replace("_", " "),
            "structure": m["proto"],
            "space_group": "", "space_group_number": m.get("ref", {}).get("sg", 0),
            "atoms_per_primitive_cell": len(eq_sites),
            "advisory_notes": advisory_for(m),
            "reference_source": {"database": "synthetic (weakness-targeted)", "id": tid, "url": ""},
            "initial_structure": {
                "source": "synthetic GT vc-relax equilibrium",
                "note": "Equilibrium cell from converged QE vc-relax.",
                "lattice_type": "primitive",
                "lattice_constants_angstrom": {"a": lc["a"], "b": lc["b"], "c": lc["c"]},
                "lattice_angles_degree": {"alpha": lc["alpha"], "beta": lc["beta"], "gamma": lc["gamma"]},
                "atomic_positions_crystal": [{"element": e, "position": f} for e, f in eq_sites],
                "cell_vectors_angstrom": eq_cell,
            },
            "pseudopotential": {"family": "GBRV_USPP_PBE_v1.5", "relativistic": "scalar",
                                 "files": {re.sub(r"\d+$", "", e): f"{re.sub(r'[0-9]+$','',e)}.upf" for e in {e for e, _ in eq_sites}}},
        },
        "task": {"type": "bands_dos", "prompt": None, "policy": {"network_allowed": False}},
        "evaluator": {
            "type": "qe_bands_dos_combined",
            "extract_fields": ["band_gap_ev", "gap_type", "vbm_k_label", "cbm_k_label", "dos_e_fermi", "dos_curve"],
            "data_sources": {"bands_out": "bands.out", "bands_data": "bands.dat", "dos_data": "dos.dat"},
            "extraction_method": "custom",
            "extraction_config": {"dos_energy_window_ev": [-5, 5], "k_label_source": "seekpath"},
        },
        "ground_truth": {
            "band_gap_ev": {"value": gap, "unit": "eV", "tolerance": 0.1, "rule": "graded_absolute"},
            "gap_type": {"value": gap_type, "rule": "exact"},
            "vbm_k_label": {"value": vbm_label, "rule": "k_label_match", "tolerance": 0.05},
            "cbm_k_label": {"value": cbm_label, "rule": "k_label_match", "tolerance": 0.05},
            "dos_e_fermi": {"value": e_fermi, "unit": "eV", "tolerance": 0.1, "rule": "absolute"},
            "dos_curve": {"value": {"ref_file": f"bench/questions/SYN_{m['tier']}_T2/gt_data/{tid}/dos_reference.dat"},
                           "unit": "states/eV/fu", "tolerance": 0.1, "rule": "curve_f1"},
        },
        "scoring": {"aggregate": "all_fields_weighted",
                     "field_weights": {"band_gap_ev": 0.4, "gap_type": 0.15, "vbm_k_label": 0.1,
                                        "cbm_k_label": 0.1, "dos_e_fermi": 0.05, "dos_curve": 0.2},
                     "pass_criterion": "all_fields_passed", "partial_credit": True},
        "synth_meta": {"weakness_targets": m["weak"], "gt_wall_s": round(time.monotonic()-t0, 1),
                        "cross_checks": checks,
                        "gt_settings": {"ecutwfc": 60, "scf_kmesh": [12]*3, "dos_kmesh": [16]*3,
                                         "kpath": "hinuma/seekpath", "smearing_scf": is_metal}},
    }
    outdir = SYNTH / "tasks" / f"SYN_{m['tier']}_T2"
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / f"{tid}.json").write_text(json.dumps(task, indent=1, ensure_ascii=False))
    return dict(id=tid, status="OK", wall=round(time.monotonic()-t0, 1),
                gap=round(gap, 3), gap_type=gap_type, checks=checks)


if __name__ == "__main__":
    only = sys.argv[1] if len(sys.argv) > 1 else None
    results = []
    for m in MATERIALS:
        if m.get("task") != "bands_dos":
            continue
        if only and only not in m["id"]:
            continue
        print(f"[gen_t2] {m['id']} ...", flush=True)
        try:
            r = gen_t2(m)
        except Exception as e:
            r = dict(id=m["id"], status=f"CRASH: {type(e).__name__}: {e}")
        print("  →", r, flush=True)
        results.append(r)
    (SYNTH / "review" / "t2_generation_log.json").write_text(json.dumps(results, indent=1))
