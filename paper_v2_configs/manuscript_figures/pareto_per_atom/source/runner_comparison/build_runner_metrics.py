"""Regenerate SI 18 input CSVs from current or archived V2 results, locally or via SSH.

Run 'python3 build_runner_metrics.py --root /path/to/snapshot/paper_v2_configs', or add
'--ssh HOST' when the snapshot is on a remote host. Use --output-dir to stage the CSVs separately.
The SSH mode reads the files in place and writes nothing on the remote host.
"""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
import subprocess

DEST = Path(__file__).resolve().parent
TORCH = "mlip-trajs-torchsim-accelerated"
ASE = "mlip-trajs-ase-accelerated"
PT = "Pt111w24H2O_380K_Heenen_VASP"
T = "mean_time_per_step_ms"
X = "mean_time_per_step_per_atom_us"
Y = "Combined Error [%]"

# Read per-system timing and accuracy records from the original V2 snapshot.
READ = r"""
import csv
import json
import os
from pathlib import Path
import sys

def table(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))

def model_key(raw):
    return (raw.lower().replace("-force-only", "").replace("chgnet-ase","chgnet")
            .replace("nequip-oam-l","nequip"))

def load(root):
    os.chdir(root)
    ts = "mlip-trajs-torchsim-accelerated"
    ase = "mlip-trajs-ase-accelerated"
    full = table("pareto_plots/results/torchsim_vs_ase_accelerated/figure_SI_18_metrics.csv")
    r = table("e_f_rmses/results/"+ts+"/rmse_per_system.csv")
    atoms = {Path(row["trajectory"]).parent.name: int(row["natoms"]) for row in r}
    assert len(atoms)==14
    vdos = {d:table("vdos/results/"+d+"/vdos_pair_errors_ev_normalized_same_simulation_length.csv") for d in (ts,ase)}
    entries = []
    for row in full:
        d,m = row["dataset"],row["model"]
        model, = set(v["model"] for v in vdos[d] if model_key(v["model"]) == m)
        timing = model
        subdir = d
        if d==ase:
            timing = {
                "mattersim-v1-5m-compile":"mattersim-v1-5M-compile-force-only-ase",
                "nequip":"nequip-oam-l-force-only-ase",
                "orb-v2":"orb-v2-force-only-ase",
                "orb-v3-direct-omat":"orb-v3-direct-omat-force-only",
                "orb-v3-omat":"orb-v3-omat-force-only",
                "pet-oam-xl":"pet-oam-xl-ase",
                "pet-omat-xl":"pet-omat-xl-ase",
            }[m]
        elif m=="chgnet":
            subdir = "mlip-trajs-ase-eager"
        elif m in ("eq-v2-m-omat","esen-30m-oam"):
            subdir = "mlip-trajs-torchsim-eager"
        if row["timing_basis"]=="matched systems" or row.get("mean_time_per_step_per_atom_us"):
            systems = sorted(row["timing_systems"].split(";"))
            assert len(systems)==int(row["n_timing_systems"])
        else:
            assert d==ts
            systems = sorted(Path(v["trajectory"]).parent.name for v in r if model_key(v["calculator"])==m)
        timings = {}
        for s in systems:
            file = Path("data")/subdir/s/("md_timing_"+timing+".csv")
            a, = table(file)
            assert a["system"]==s and float(a["seconds_per_step"])>0
            timings[s] = [a["seconds_per_step"],str(file)]
        rdf = {a["System"]: float(a["RDF_Error"]) for a in table("rdfs/results/"+d+"/rdf_similarity_scores_same_simulation_length_"+model+".csv")}
        vd = {v["system"]:float(v["vdos_error_percent"]) for v in vdos[d] if v["model"]==model}
        entries.append((row,timings,rdf,vd))
    return atoms, entries
"""

def write_csv(filename, rows, dest):
    dest.mkdir(parents=True, exist_ok=True)
    with (dest/filename).open("w", newline="") as fh:
        writer = csv.DictWriter(fh,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def dominated(r, candidates, cost):
    return any(a[cost] <= r[cost] and a[Y] <= r[Y]
               and (a[cost] < r[cost] or a[Y] < r[Y]) for a in candidates)


def build(atoms, entries, dest=DEST):
    rows, observations = [],[]
    for row, timings, rdf, vd in entries:
        d,m = row["dataset"],row["model"]
        assert set(rdf)==set(vd)==set(atoms)
        # Older full-cell summaries include Pt/water. The current SI18
        # exporter already removes it from timing and accuracy averages.
        current = bool(row.get(X))
        assert (PT in timings) != current, (d, m)
        score_systems = set(atoms) - ({PT} if current else set())
        assert abs(mean(float(a[0])*1e3 for a in timings.values())-float(row[T]))<1e-8, (d,m)
        assert abs(round(mean(rdf[s] for s in score_systems),3)-float(row["RDF Error [%]"]))<1e-8, (d,m)
        assert abs(mean(vd[s] for s in score_systems)-float(row["VDOS Error [%]"]))<1e-8, (d,m)
        if current:
            per_atom = mean(float(pair[0])*1e6/atoms[s] for s, pair in timings.items())
            assert abs(per_atom - float(row[X])) < 1e-8, (d, m)
        timing_systems=sorted(set(timings)-{PT})
        assert 12<=len(timing_systems)<=13
        obs=[]
        for s in timing_systems:
            seconds,file = timings[s]
            obs.append(dict(dataset=d, model=m, system=s, natoms=atoms[s],
                            time_per_step_ms=float(seconds)*1e3,
                            time_per_step_per_atom_us=float(seconds)*1e6/atoms[s],
                            timing_basis=row["timing_basis"], timing_source=file))
        observations += obs
        row[T]=mean(a["time_per_step_ms"] for a in obs)
        row[X]=mean(a["time_per_step_per_atom_us"] for a in obs)
        row["n_timing_systems"]=len(obs)
        row["timing_systems"]=";".join(timing_systems)
        row["RDF Error [%]"]=round(mean(a for s,a in rdf.items() if s!=PT),3)
        row["RDF Similarity [%]"]=100-row["RDF Error [%]"]
        row["VDOS Error [%]"]=mean(a for s,a in vd.items() if s!=PT)
        # Pressure in the archived figure already excludes Pt/water and CuAu.
        row[Y]=(row["RDF Error [%]"]+row["VDOS Error [%]"]+float(row["Pressure Error [%]"]))/3
        rows.append(row)
    for source in [TORCH,ASE]:
        group=[a for a in rows if a["dataset"]==source]
        assert len(group)==(17 if source==TORCH else 7)
        for r in group:
            r["was_pareto"]=not dominated(r,group,T)
            r["is_pareto"]=not dominated(r,group,X)
        print(source)
        for a in sorted(group,key=lambda v:v[X]):
            print(f'{a["model"]:32s}',a["n_timing_systems"],round(a[T],4),round(a[X],4),round(a[Y],5),a["was_pareto"],a["is_pareto"])
    for a in rows:
        if a["dataset"]==ASE:
            b, = (b for b in rows if b["dataset"]==TORCH and b["model"].replace("-torchscript","")==a["model"])
            assert a["timing_systems"]==b["timing_systems"]
    write_csv("figure_SI_18_metrics.csv",rows,dest)
    write_csv("figure_SI_18_timings.csv",observations,dest)

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",required=True,
                    help="paper_v2_configs directory of the benchmark snapshot, on the --ssh host if given")
    ap.add_argument("--ssh",help="Optional SSH alias for a remote snapshot")
    ap.add_argument("--output-dir",type=Path,default=DEST,
                    help="Directory for the two SI18 input tables")
    args=ap.parse_args()
    script=READ+"\nprint(json.dumps(load("+repr(args.root)+")))"
    cmd=["python3","-"]
    if args.ssh:
        cmd=["ssh","-x","-o","BatchMode=yes","-o","StrictHostKeyChecking=yes","-o","ConnectTimeout=15",args.ssh]+cmd
    build(*json.loads(subprocess.run(cmd,input=script,text=True,stdout=subprocess.PIPE,check=True).stdout), dest=args.output_dir)
