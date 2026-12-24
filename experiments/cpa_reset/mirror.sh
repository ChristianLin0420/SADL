#!/bin/bash
# Run on the review machine. Copy immutable checkpoints once and telemetry repeatedly.
set -eu
w=${1:-../CPA-review/Feedback/reset}
mkdir -p "$w"
host=(ssh -n -i ~/.ssh/volcengine_rsa -o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 root@10.86.0.163)
prefix='export CUDA_VISIBLE_DEVICES=0,1; cd /dev/shm/agent2_fb14/reset || exit 1;'
set -o pipefail
stage=$(mktemp -d)
collect(){
 "${host[@]}" "$prefix tar czf - --exclude=cache logs out probes *.json *.csv split.npz order*.npz cross_*.npz *.ok 2>/dev/null || test -d logs" | tar xzf - -C "$stage" || return 1
 rsync -rtc "$stage/" "$w/" || return 1
 [[ $(df -k "$w" | tail -1 | awk '{print $4}') -gt 8388608 ]] || return 0
 "${host[@]}" "$prefix find models -type f ! -name resume.pt ! -name '*.tmp' ! -name '*.temp' -printf '%s %p\n'" >"$w/list.txt" || return 1
 while read -r size f; do
   [[ $f =~ ^models/[a-zA-Z0-9_]+/[a-zA-Z0-9_.]+$ ]] || return 1
   case "$f" in
     *_normal/m*.pt|*_prefix_*/m20.pt|*/weights_epoch_1.pt) ;;
     */m*.pt) continue ;;
   esac
   if [[ -e $w/$f && $(wc -c < "$w/$f") -eq $size ]];then continue;fi
   mkdir -p "$w/$(dirname "$f")"
   if [[ $f = */weights_epoch_1.pt && -e ${w}/${f%/*}/m100.pt ]];then
     ln "$w/${f%/*}/m100.pt" "$w/$f" || return 1
     continue
   fi
   "${host[@]}" "$prefix cat $f" >"$w/$f.part" || return 1
   [[ $(wc -c < "$w/$f.part") -eq $size ]] || return 1
   mv "$w/$f.part" "$w/$f"
 done <"$w/list.txt"
}
for ((i=0;i<480;i++));do
 date
 collect && [[ -f $w/observe0.ok && -f $w/observe1.ok && $(find "$w" -name 'cross_*.npz' ! -name '* *' |wc -l) -ge 36 ]] && exit 0
 sleep 120
done
