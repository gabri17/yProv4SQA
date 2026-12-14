python -m venv .venv
source .venv/bin/activate
pip install -e .[all]
pip install -e /path/to/yprov4agents[all]
pip install -e ../yprov4agents[all]

HPC:
module load CUDA/12.4.0
export PATH=$HOME/ollama/bin:$PATH
export OLLAMA_MODELS=$HOME/ollama/models

module load Python/3.12.3-GCCcore-13.3.0
usare sempre python3.12
qstat
ollama serve&

export TERM=xterm-256color

on g02-n01:
(.venv) [gabriele.volani@hpc3-g02-n01 yprov4agents]$ grep -H "" /sys/class/dmi/id/{sys_vendor,product_name,bios_version} 2>/dev/null
/sys/class/dmi/id/sys_vendor:Dell Inc.
/sys/class/dmi/id/product_name:PowerEdge R730
/sys/class/dmi/id/bios_version:2.7.1
(.venv) [gabriele.volani@hpc3-g02-n01 yprov4agents]$ ls -la /sys/bus/acpi/devices/ACPI000D* 2>/dev/null
lrwxrwxrwx 1 root root 0 Sep 23 08:11 /sys/bus/acpi/devices/ACPI000D:00 -> ../../../devices/LNXSYSTM:00/LNXSYBUS:00/ACPI000D:00

grep -H "" /sys/class/hwmon/hwmon*/name -> SOLO SU H100

INFO ABOUT NODES:
- architecture: pbsnodes hpc3-g05-n02 | grep -E "resources_available|properties
- STAte: pbsnodes hpc3-g05-n02 | grep -E "state|jobs|resources_assigned"

- qstat: all jobs
- qstat -q: queues status

- free -h see the ram


PASS & COMPRESSS
scp -r gabriele.volani@hpc3-login0.unitn.it:/home/gabriele.volani/yProv4SQA/USE_CASE_FULL_QWEN3_32B_SIMPLER_INTERACTION/ .
- Compress: tar cvzf USE_CASE_FULL_QWEN3_32B_SIMPLER_INTERACTION.tgz USE_CASE_FULL_QWEN3_32B_SIMPLER_INTERACTION/

scp -r gabriele.volani@hpc3-login0.unitn.it:/home/gabriele.volani/yProv4SQA/USE_CASE_FULL_QWEN3_32B/ .
