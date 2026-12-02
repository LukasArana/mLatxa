#!/bin/bash
#SBATCH --job-name=mn5_pull_ckpt
#SBATCH --partition=lrd_all_serial   # data transfer, no GPU
#SBATCH --qos=normal
#SBATCH --account=AIFAC_S07_127
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=04:00:00              # lrd_all_serial max walltime
#SBATCH --output=mn5_pull_ckpt_%j.out
#SBATCH --error=mn5_pull_ckpt_%j.err

# Pull the two unfinished MN5 9B v2 multimodal *_124 checkpoints (mcore torch_dist,
# ~120G each) into the folders where the Leonardo ports auto-resume from
# ($OUT_DIR/v*/checkpoint-*). Same transfer key/host as pull_data_from_mn5.sbatch.
#   MN5_USER=<mn5 user> sbatch pull_ckpt_from_mn5.sbatch
# rsync is resumable: if the 4h wall kills it, submit it again.

set -uo pipefail

SSH="ssh -i $HOME/.ssh/mn5_transfer -o StrictHostKeyChecking=accept-new -o BatchMode=yes"
SRC="${MN5_USER:?export MN5_USER (MN5 username) before sbatch}@transfer1.bsc.es:/home/ehu/${MN5_USER}/scratch/multimodalModels"
DST=/leonardo_work/AIFAC_S07_127/lukas/multimodalModels

# "<MN5 run dir>/<checkpoint>  <Leonardo job-name folder>"
PAIRS=(
  "v19-20261127-044509/checkpoint-3250 Qwen3.5-VL-9B-Instruct_v2_multimodal_en_124"
  "v20-20261127-054500/checkpoint-3500 Qwen3.5-VL-9B-Instruct_v2_multimodal_eu_en_124"
)

log() { echo "[$(date '+%F %T')] $*"; }
rc=0
for p in "${PAIRS[@]}"; do
  read -r ckpt job <<< "$p"
  mkdir -p "$DST/$job/v0-mn5"
  for try in 1 2 3; do
    log "rsync $ckpt -> $job/v0-mn5 (try $try)"
    rsync -a --partial --info=progress2 -e "$SSH" "$SRC/$ckpt" "$DST/$job/v0-mn5/" && break
    sleep 30
  done
  # verify: same file count and total file bytes on both sides
  remote=$($SSH "${MN5_USER}@transfer1.bsc.es" "cd ~/scratch/multimodalModels/$ckpt && find . -type f -printf '%s\\n' | awk '{n++; b+=\$1} END {print n, b}'" 2>/dev/null | tail -1)
  local_=$(cd "$DST/$job/v0-mn5/$(basename $ckpt)" && find . -type f -printf '%s\n' | awk '{n++; b+=$1} END {print n, b}')
  if [ "$remote" = "$local_" ]; then log "OK $job: files/bytes $local_"
  else log "MISMATCH $job: remote [$remote] local [$local_]"; rc=1; fi
done
exit $rc
