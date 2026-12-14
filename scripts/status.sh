#!/bin/bash
# Monitor the original three-seed P1 campaign run by an external launcher.
#   bash scripts/status.sh          show current status
#   bash scripts/status.sh -f       follow the log (Ctrl+C stops only the viewer)
#   bash scripts/status.sh -e       show errors across attempts
cd "$(dirname "$0")/.." || exit 1
ROOT="${SAMOVAR_OUTPUT_DIR:-output}/runs/causal"
LOG="$ROOT/campaign.log"
# Older external launchers used a different filename and progress markers.
if [[ ! -f "$LOG" && -f "$ROOT/campagne.log" ]]; then
    LOG="$ROOT/campagne.log"
fi
launcher='(campaign|campagne)_p1\.sh'
start='### (STEP A — start|ETAPE A — debut)'
TDLG="$ROOT/tdlg/dmin900s_obs15d_sig7200s_cut3s_deg500_full"

[ "$1" = "-f" ] && exec tail -f "$LOG"
[ "$1" = "-e" ] && exec grep -nE 'Error|Traceback|FAILED|ECHOUEE|rc=[1-9]' "$LOG"
if [ "$1" = "-c" ]; then
    echo "== $(hostname) — $(nproc) cores, $(free -g | awk 'NR==2{print $2}') GB RAM =="
    echo "   load 1/5/15 min : $(cut -d' ' -f1-3 /proc/loadavg)"
    echo
    echo "-- GPU ---------------------------------------------------------------"
    nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu \
               --format=csv,noheader | sed 's/^/   /'
    apps=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader)
    [ -n "$apps" ] && echo "$apps" | sed 's/^/   pid /' || echo "   no GPU process (eigsh runs on CPU)"
    echo
    echo "-- CPU / RAM usage by user ----------------------------"
    top -b -n1 | awk 'NR>7 && $1+0>0 {u[$2]+=$9; m[$2]+=$10} END{
        for(k in u) printf "   %-12s CPU %6.0f%%   RAM %5.1f%%\n", k, u[k], m[k]}' | sort -k3 -rn
    echo
    echo "-- disk usage ------------------------------------------------------------"
    du -sh "$ROOT" 2>/dev/null | sed 's/^/   causal  /'
    df -h . | tail -1 | awk '{printf "   partition %s / %s (%s)\n",$3,$2,$5}'
    exit 0
fi

# The log is append-only. Read the latest attempt.
CUR=$(mktemp); awk -v start="$start" '$0 ~ start {buf=""} {buf=buf $0 "\n"} END{printf "%s",buf}' "$LOG" > "$CUR"
trap 'rm -f "$CUR"' EXIT

echo "======================================================================"
if pgrep -f "$launcher" >/dev/null; then
    echo "  CAMPAIGN: running"
elif grep -Eq '(CAMPAIGN|CAMPAGNE)-DONE' "$CUR"; then
    grep -Eq 'FAILED|ECHOUEE' "$CUR" && echo "  CAMPAIGN: FAILED (run bash scripts/status.sh -e)" \
                             || echo "  CAMPAIGN: finished"
else
    echo "  CAMPAIGN: stopped (no running process or completion marker)"
fi
grep -Eq '(STEP|ETAPE)-A-DONE' "$CUR" && echo "  Step B — remaining runs in P1 (B0/B1/B2/G1/G4/G7/G8)" \
                              || echo "  Step A — TDLG + G2/G3/G5/G6 (primary comparison)"
echo "  Started:   $(grep -E "$start" "$LOG" | tail -1 | sed -E 's/.*(debut|start) //')"
echo "  Attempt:  $(grep -Ec "$start" "$LOG")"
echo "  Current time: $(date -Is)"
echo "======================================================================"

echo
echo "-- Running processes -------------------------------------"
ps -eo pid,etime,pcpu,rss,args --sort=start_time \
  | grep -E '(causal/|epidemic_contact\.causal\.)(tdlg|snapshot|train|run_all|baselines)|(campaign|campagne)_p1\.sh' \
  | grep -v grep \
  | awk '{n=split($0,a," "); job=a[6]; for(i=7;i<=n && i<=9;i++) job=job" "a[i];
          printf "   %-8s %-10s %6s%%  %6.1f GB  %s\n",$1,$2,$3,$4/1048576,job}'
pgrep -f "$launcher" >/dev/null || echo "   (none)"

echo
echo "-- Latest log entries ---------------------------------------------------"
tail -5 "$CUR"

echo
echo "-- Progress --------------------------------------------------------"
uv run python - <<'PY'
import pathlib, collections
import os
root = pathlib.Path(os.getenv("SAMOVAR_OUTPUT_DIR") or "output").expanduser() / "runs/causal/experiments"
A = ["G2_H7_dmin900", "G3_H7_dmin900_sig7200_k16_full_deg500",
     "G5_H7_dmin900_sig7200_k16_full_deg500", "G6_H7_dmin900_sig7200_k16_full_deg500"]
B = ["B0_H7_dmin900","B1_H7_dmin900","B2_H7_dmin900","G1_H7_dmin900",
     "G4_H7_dmin900_sig7200_k16_full_deg500","G7_H7_dmin900_sig7200_k16_full_deg500",
     "G8_H7_dmin900_sig7200_k16_full_deg500"]
d = collections.Counter(f.parts[-4] for f in root.glob("*/fold*/seed*/metrics.json"))
na, nb = sum(d[k] for k in A), sum(d[k] for k in B)
print(f"   Step A : {na:3d} / 60 runs   {'#'*(na//3):<20} {100*na/60:.0f}%")
print(f"   Step B : {nb:3d} / 105 runs  {'#'*(nb//6):<20} {100*nb/105:.0f}%")
print("  ", "  ".join(f"{k.split('_')[0]} {d[k]:2d}/15" for k in A + B if d[k]))
PY

echo
echo "-- TDLG (saved emb.npz files) ----------------------------------"
n=0
for T in 2020-04-20 2020-04-27 2020-05-04 2020-05-11 2020-05-18 2020-05-25 2020-06-01; do
    if [ -f "$TDLG/T$T/emb.npz" ]; then printf "   %s ok\n" "$T"; n=$((n+1))
    else printf "   %s --\n" "$T"; fi
done
echo "   $n / 7"

echo
echo "-- machine -----------------------------------------------------------"
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader | sed 's/^/   GPU  /'
free -g | awk 'NR==2{printf "   RAM  %d / %d GB\n",$3,$2}'
