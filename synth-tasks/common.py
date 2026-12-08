#!/usr/bin/env python3
"""弱点定向题目合成 — 材料注册表 + GT 计算引擎.

弱点证据 (来自 qwen3.5-9b v1 全量 100 题的失败轨迹):
  W1 QE 输入协议: read_namelists 坏行 200+ 次 (关键字放错 namelist / 自造关键字),
     ibrav/celldm 错误 55 次, K_POINTS 卡格式错误 18 次
  W2 金属电子占据: T2 失败 80/109 卡在 SCF 不收敛 (金属没上 smearing)
  W3 多步工作流: T2 SCF→NSCF→bands.x→dos.x 断链 (22 个 SCF 成功但没 bands.dat);
     T3 7 点体积网格零通过
  W4 对称性保持: Si 弛豫后空间群 227→166 (数值噪声未对称化)
  W5 磁性设置: M3 Co_hcp 磁矩字段全 0 (nspin/starting_magnetization 缺失)

合成策略: 新配比 (换元素/换结构原型, 不与原 100 题重复), 每题给 advisory_notes
聚焦对应弱点; GT 全部由本机 QE 7.5 + GBRV v1.5 实算, 并与公开参考值交叉核对。
"""
from __future__ import annotations
import json, math, re, subprocess, time
from pathlib import Path

SYNTH = Path("/root/dft-bench/synth")
PSEUDO = Path("/root/dft-bench/artifact/pseudos/GBRV_USPP_PBE_v1.5")
QE_BIN = Path("/root/dft-bench/qe-bin")
BOHR_TO_ANG = 0.529177210903
RY_TO_EV = 13.605693122994

# ── 材料注册表: (id, 元素, 原型, 初始晶格, 公开参考, 弱点标签) ──
# 初始晶格用实验/MP 值; GT 由 QE 实算。公开参考用于 GT 交叉验证 (~1-3%)。
MATERIALS = [
    # --- T1 vc_relax: 新元素/新原型, 聚焦 W1(输入协议)+W4(对称性) ---
    dict(id="Pt_fcc",      els=["Pt"], proto="fcc",       a0=3.92,  tier="M1",
         ref={"a_prim": 2.77, "sg": 225}, weak=["W1", "W4"],
         note="heavy 5d metal; scalar-relativistic GBRV Pt"),
    dict(id="Rh_fcc",      els=["Rh"], proto="fcc",       a0=3.80,  tier="M1",
         ref={"a_prim": 2.69, "sg": 225}, weak=["W1", "W4"]),
    dict(id="Ir_fcc",      els=["Ir"], proto="fcc",       a0=3.84,  tier="M1",
         ref={"a_prim": 2.72, "sg": 225}, weak=["W1", "W4"]),
    dict(id="W_bcc",       els=["W"],  proto="bcc",       a0=3.16,  tier="M1",
         ref={"a_prim": 2.74, "sg": 229}, weak=["W1", "W4"]),
    dict(id="Mo_bcc",      els=["Mo"], proto="bcc",       a0=3.15,  tier="M1",
         ref={"a_prim": 2.73, "sg": 229}, weak=["W1", "W4"]),
    dict(id="ZnS_zb",      els=["Zn", "S"], proto="zincblende", a0=5.41, tier="M1",
         ref={"a_prim": 3.83, "sg": 216}, weak=["W1", "W4"],
         note="binary zincblende; two species in ATOMIC_SPECIES"),
    dict(id="ZnO_zb",      els=["Zn", "O"], proto="zincblende", a0=4.58, tier="M1",
         ref={"a_prim": 3.24, "sg": 216}, weak=["W1", "W4"]),
    dict(id="MgS_rs",      els=["Mg", "S"], proto="rocksalt", a0=5.20, tier="M1",
         ref={"a_prim": 3.68, "sg": 225}, weak=["W1", "W4"]),
    dict(id="CaS_rs",      els=["Ca", "S"], proto="rocksalt", a0=5.69, tier="M1",
         ref={"a_prim": 4.02, "sg": 225}, weak=["W1", "W4"]),
    dict(id="KTaO3_cub",   els=["K", "Ta", "O"], proto="perovskite", a0=3.99, tier="M2",
         ref={"a_conv": 3.99, "sg": 221}, weak=["W1", "W3", "W4"],
         note="cubic perovskite ABO3, 5 atoms; O fractional positions matter"),
    # --- T1 magnetic: 聚焦 W5 ---
    dict(id="Ni_fcc_fm",   els=["Ni"], proto="fcc",       a0=3.52,  tier="M3",
         ref={"a_prim": 2.49, "sg": 225, "mag": 0.6}, weak=["W5", "W1"],
         magnetic="FM", seed={"Ni": 0.7},
         note="ferromagnetic fcc Ni; requires nspin=2 and starting_magnetization"),
    dict(id="MnO_rs_afm",  els=["Mn", "O"], proto="rocksalt_afm", a0=4.44, tier="M3",
         ref={"a_prim": 3.14, "sg": 225}, weak=["W5", "W1"],
         magnetic="AFM", seed={"Mn1": 3.0, "Mn2": -3.0},
         note="type-II AFM MnO along [111]; two Mn sublattices with opposite seeds"),
    # --- T2 bands_dos 金属: 聚焦 W2(smearing)+W3(四步链) ---
    dict(id="Rh_fcc_bd",   els=["Rh"], proto="fcc", a0=3.80, tier="M1",
         ref={"gap": 0.0, "gap_type": "metal"}, weak=["W2", "W3"], task="bands_dos"),
    dict(id="Mo_bcc_bd",   els=["Mo"], proto="bcc", a0=3.15, tier="M1",
         ref={"gap": 0.0, "gap_type": "metal"}, weak=["W2", "W3"], task="bands_dos"),
    dict(id="Pt_fcc_bd",   els=["Pt"], proto="fcc", a0=3.92, tier="M1",
         ref={"gap": 0.0, "gap_type": "metal"}, weak=["W2", "W3"], task="bands_dos"),
    # --- T2 bands_dos 半导体: 聚焦 W3(断链)+W1(kpath) ---
    dict(id="ZnS_zb_bd",   els=["Zn", "S"], proto="zincblende", a0=5.41, tier="M1",
         ref={"gap_type": "direct", "gap_range": [1.8, 2.6]}, weak=["W3", "W1"], task="bands_dos"),
    dict(id="ZnO_zb_bd",   els=["Zn", "O"], proto="zincblende", a0=4.58, tier="M1",
         ref={"gap_type": "direct", "gap_range": [0.5, 1.2]}, weak=["W3", "W1"], task="bands_dos"),
    dict(id="MgS_rs_bd",   els=["Mg", "S"], proto="rocksalt", a0=5.20, tier="M1",
         ref={"gap_type": "indirect", "gap_range": [2.0, 3.2]}, weak=["W3", "W1"], task="bands_dos"),
    # --- T3 EOS: 聚焦 W3(7点网格)+W1(参数一致性) ---
    dict(id="Pt_fcc_eos",  els=["Pt"], proto="fcc", a0=3.92, tier="M1",
         ref={"B0_range": [230, 310]}, weak=["W3", "W1"], task="eos",
         note="bulk modulus of Pt ~230-300 GPa (exp ~278)"),
    dict(id="W_bcc_eos",   els=["W"], proto="bcc", a0=3.16, tier="M1",
         ref={"B0_range": [280, 360]}, weak=["W3", "W1"], task="eos",
         note="W is very stiff, exp B0 ~310 GPa"),
    dict(id="Mo_bcc_eos",  els=["Mo"], proto="bcc", a0=3.15, tier="M1",
         ref={"B0_range": [230, 300]}, weak=["W3", "W1"], task="eos"),
    dict(id="ZnS_zb_eos",  els=["Zn", "S"], proto="zincblende", a0=5.41, tier="M1",
         ref={"B0_range": [60, 95]}, weak=["W3", "W1"], task="eos"),
    dict(id="CaS_rs_eos",  els=["Ca", "S"], proto="rocksalt", a0=5.69, tier="M1",
         ref={"B0_range": [40, 75]}, weak=["W3", "W1"], task="eos"),
    dict(id="KTaO3_cub_eos", els=["K", "Ta", "O"], proto="perovskite", a0=3.99, tier="M2",
         ref={"B0_range": [150, 260]}, weak=["W3", "W1", "W4"], task="eos"),
]

# 弱点 → advisory 文案 (注入 task.material.advisory_notes, 与原题 schema 一致)
WEAK_HINTS = {
    "W1": ("QE input protocol: every keyword must live in its correct namelist "
           "(&CONTROL/&SYSTEM/&ELECTRONS/&IONS/&CELL); do not invent keywords. "
           "K_POINTS is a CARD after ATOMIC_POSITIONS, never a namelist entry."),
    "W2": ("This material is a metal: use occupations='smearing', "
           "smearing='marzari-vanderbilt' (cold), degauss=0.02 Ry in &SYSTEM, "
           "and a denser k-mesh; SCF will not converge with fixed occupations."),
    "W3": ("Multi-step pipeline: complete EVERY stage and verify each output "
           "('JOB DONE.' + expected data lines) before moving on; keep outdir/prefix "
           "consistent between SCF and NSCF so charge density is found."),
    "W4": ("Symmetry preservation: after relaxation the space group must match the "
           "initial one; symmetrize the final cell (tiny numerical noise can break "
           "strict symmetry detection at symprec=1e-3)."),
    "W5": ("Magnetic system: set nspin=2 and starting_magnetization per species in "
           "&SYSTEM; report total and absolute magnetization from the SCF output."),
}


def advisory_for(m: dict) -> str:
    return " ".join(WEAK_HINTS[w] for w in m["weak"])


# ── 结构构建 ──
def build_cell(m: dict):
    """返回 (cell_vectors_ang 3x3, sites [(el, frac_xyz)]). 全部用常规/原胞显式矢量,
    逼模型走 ibrav=0 + CELL_PARAMETERS 路径 (W1 高频错误点)."""
    a = m["a0"]; p = m["proto"]
    if p == "fcc":
        V = [[0, a/2, a/2], [a/2, 0, a/2], [a/2, a/2, 0]]
        S = [(m["els"][0], [0, 0, 0])]
    elif p == "bcc":
        V = [[-a/2, a/2, a/2], [a/2, -a/2, a/2], [a/2, a/2, -a/2]]
        S = [(m["els"][0], [0, 0, 0])]
    elif p == "zincblende":
        V = [[0, a/2, a/2], [a/2, 0, a/2], [a/2, a/2, 0]]
        S = [(m["els"][0], [0, 0, 0]), (m["els"][1], [.25, .25, .25])]
    elif p == "rocksalt":
        V = [[0, a/2, a/2], [a/2, 0, a/2], [a/2, a/2, 0]]
        S = [(m["els"][0], [0, 0, 0]), (m["els"][1], [.5, .5, .5])]
    elif p == "rocksalt_afm":
        # type-II AFM: 立方胞沿 [111] 翻倍 (a,a,2a), Mn 两层反平行, O 八面体位
        V = [[a, 0, 0], [0, a, 0], [0, 0, 2*a]]
        S = [("Mn1", [0, 0, 0]), ("Mn1", [.5, .5, 0]),
             ("Mn2", [.5, 0, .25]), ("Mn2", [0, .5, .25]),
             ("O", [.5, 0, 0]), ("O", [0, .5, 0]),
             ("O", [0, 0, .25]), ("O", [.5, .5, .25])]
    elif p == "perovskite":
        V = [[a, 0, 0], [0, a, 0], [0, 0, a]]
        A, B, O = m["els"]
        S = [(A, [0, 0, 0]), (B, [.5, .5, .5]),
             (O, [.5, .5, 0]), (O, [.5, 0, .5]), (O, [0, .5, .5])]
    else:
        raise ValueError(p)
    return V, S


ATOMIC_MASS = {"Pt": 195.084, "Rh": 102.9055, "Ir": 192.217, "W": 183.84,
               "Mo": 95.95, "Zn": 65.38, "S": 32.06, "O": 15.999, "Mg": 24.305,
               "Ca": 40.078, "K": 39.0983, "Ta": 180.9479, "Ni": 58.6934,
               "Mn": 54.938, "Mn1": 54.938, "Mn2": 54.938}


def species_of(m):
    """ATOMIC_SPECIES 行 (AFM 拆 Mn1/Mn2 同赝势)."""
    out = []
    seen = set()
    for el, _ in build_cell(m)[1]:
        base = re.sub(r"\d+$", "", el)
        if el not in seen:
            out.append((el, ATOMIC_MASS[el], f"{base}.upf"))
            seen.add(el)
    return out


def write_pw_input(m, path, calc, cell, sites, *, kmesh=(8, 8, 8), ecut=60,
                   nspin=1, seeds=None, smearing=False, extra_system="",
                   extra_control="", ions_block=False, cell_block=False,
                   kpoints_card=None, outdir="./tmp", prefix=None):
    sp = species_of(m)
    prefix = prefix or m["id"]
    lines = [
        "&CONTROL",
        f"  calculation = '{calc}'",
        f"  prefix = '{prefix}'",
        f"  outdir = '{outdir}'",
        f"  pseudo_dir = '{PSEUDO}'",
        "  tprnfor = .true., tstress = .true.",
    ]
    if calc in ("relax", "vc-relax"):
        lines += ["  forc_conv_thr = 1.0d-4", "  etot_conv_thr = 1.0d-5"]
    if extra_control:
        lines.append("  " + extra_control)
    lines += ["/", "&SYSTEM",
              "  ibrav = 0",
              f"  nat = {len(sites)}, ntyp = {len(sp)}",
              f"  ecutwfc = {ecut}, ecutrho = {ecut*8}",]
    if nspin == 2:
        lines.append("  nspin = 2")
        for i, (el, _, _) in enumerate(sp, 1):
            s = (seeds or {}).get(el, 0.5)
            lines.append(f"  starting_magnetization({i}) = {s}")
    if smearing:
        lines += ["  occupations = 'smearing'",
                  "  smearing = 'mv', degauss = 0.02"]
    if extra_system:
        lines.append("  " + extra_system)
    lines += ["/", "&ELECTRONS", "  conv_thr = 1.0d-9",
              "  mixing_beta = 0.4", "/"]
    if ions_block or calc in ("relax", "vc-relax"):
        # forc_conv_thr/etot_conv_thr 属于 &CONTROL (W1 弱点本尊)
        lines += ["&IONS", "  ion_dynamics = 'bfgs'", "/"]
    if cell_block or calc == "vc-relax":
        lines += ["&CELL", "  cell_dynamics = 'bfgs'",
                  "  press_conv_thr = 0.5", "/"]
    lines += ["ATOMIC_SPECIES"]
    for el, mass, upf in sp:
        lines.append(f"  {el} {mass} {upf}")
    lines += ["CELL_PARAMETERS angstrom"]
    for v in cell:
        lines.append("  " + " ".join(f"{x:.10f}" for x in v))
    lines += ["ATOMIC_POSITIONS crystal"]
    for el, f in sites:
        lines.append(f"  {el} " + " ".join(f"{x:.10f}" for x in f))
    if kpoints_card:
        lines.append(kpoints_card)
    else:
        lines += ["K_POINTS automatic",
                  f"  {kmesh[0]} {kmesh[1]} {kmesh[2]} 0 0 0"]
    path.write_text("\n".join(lines) + "\n")


def run_pw(inp, out, np=4, timeout=3600):
    cmd = [str(QE_BIN / "mpirun"), "-np", str(np),
           str(QE_BIN / "pw.x"), "-in", str(inp)]
    with open(out, "w") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT,
                           cwd=str(inp.parent), timeout=timeout)
    txt = out.read_text(errors="replace")
    return r.returncode == 0 and "JOB DONE." in txt, txt


def parse_final(out_txt):
    """从 vc-relax/relax 输出取最终晶胞+坐标+能量+磁矩."""
    res = {}
    m = re.findall(r"!    total energy\s+=\s+([-\d.]+) Ry", out_txt)
    if m: res["energy_ry"] = float(m[-1])
    # 优先取 "Begin final coordinates" 块 (vc-relax 尾部才是最终结构)
    seg = out_txt
    if "Begin final coordinates" in out_txt:
        seg = out_txt.split("Begin final coordinates")[-1].split("End final coordinates")[0]
    lines = seg.splitlines()
    for i, ln in enumerate(lines):
        if ln.strip().startswith("CELL_PARAMETERS"):
            try:
                res["cell"] = [[float(x) for x in lines[i+j].split()] for j in (1, 2, 3)]
            except (ValueError, IndexError):
                pass
        if ln.strip().startswith("ATOMIC_POSITIONS"):
            sites = []
            for l2 in lines[i+1:]:
                parts = l2.split()
                if len(parts) >= 4:
                    try:
                        sites.append((parts[0], [float(x) for x in parts[1:4]]))
                    except ValueError:
                        break
                else:
                    break
            if sites:
                res["sites"] = sites
    mag = re.findall(r"total magnetization\s+=\s+([-\d.]+) Bohr mag/cell", out_txt)
    if mag: res["tot_mag"] = float(mag[-1])
    amag = re.findall(r"absolute magnetization\s+=\s+([-\d.]+) Bohr mag/cell", out_txt)
    if amag: res["abs_mag"] = float(amag[-1])
    ef = re.findall(r"the Fermi energy is\s+([-\d.]+) ev", out_txt)
    if ef: res["e_fermi"] = float(ef[-1])
    return res


def cell_params(cell):
    import numpy as np
    v = np.array(cell)
    a, b, c = (np.linalg.norm(v[i]) for i in range(3))
    ang = lambda u, w: math.degrees(math.acos(np.dot(u, w)/np.linalg.norm(u)/np.linalg.norm(w)))
    return dict(a=a, b=b, c=c,
                alpha=ang(v[1], v[2]), beta=ang(v[0], v[2]), gamma=ang(v[0], v[1]),
                volume=float(abs(np.dot(v[0], np.cross(v[1], v[2])))))


def symmetry(cell, sites, symprec=0.01):
    import numpy as np
    from pymatgen.core import Structure, Lattice
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    els = [re.sub(r"\d+$", "", e) for e, _ in sites]
    st = Structure(Lattice(cell), els, [f for _, f in sites])
    sa = SpacegroupAnalyzer(st, symprec=symprec)
    return dict(space_group_number=sa.get_space_group_number(),
                point_group=sa.get_point_group_symbol(),
                crystal_system=sa.get_crystal_system())
