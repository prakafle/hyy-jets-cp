"""SLURM job files for the job writers (HTCondor .sub files are written by the callers).

write_sbatch() writes an .sbatch running the job's .sh script. Memory per CPU, wall time and extra #SBATCH
lines come from CPHJJ_SLURM_MEM_PER_CPU (4G), CPHJJ_SLURM_TIME (24:00:00) and CPHJJ_SLURM_EXTRA (newline-separated);
CPHJJ_JOB_WRAPPER is prepended to the command (e.g. a container launcher).
"""
import os

SBATCH_TEMPLATE = """#!/bin/bash
#SBATCH --job-name={name}
#SBATCH --output={out}
#SBATCH --error={err}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem-per-cpu={mem}
#SBATCH --time={time}
{extra}
cd {workdir}
{wrapper}bash {sh}
"""


def write_sbatch(path, sh, workdir, out, err, cpus=1, name=None):
    extra = "\n".join(f"#SBATCH {line.strip()}" for line in
                      os.environ.get("CPHJJ_SLURM_EXTRA", "").replace("\\n", "\n").split("\n") if line.strip())
    with open(path, "w") as f:
        f.write(SBATCH_TEMPLATE.format(name=name or os.path.splitext(os.path.basename(path))[0], out=out, err=err,
                                       cpus=cpus, mem=os.environ.get("CPHJJ_SLURM_MEM_PER_CPU", "4G"),
                                       time=os.environ.get("CPHJJ_SLURM_TIME", "24:00:00"), extra=extra,
                                       workdir=workdir, sh=sh, wrapper=_wrapper()))


def _wrapper():
    w = os.environ.get("CPHJJ_JOB_WRAPPER", "")
    return (w + " ") if w else ""
