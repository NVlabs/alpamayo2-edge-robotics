#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Both required G1 protocols, using the native launcher and aggregate. By default 50 episodes of
# each task, spread evenly over its list; --full is every episode.
set -euo pipefail
fatal() { echo "[eval-g1] $*" >&2; exit 2; }
usage='Usage: eval_g1.sh CHECKPOINT [--full|--limit N] [--tasks "r2r rxr"] [--out DIR] [--dry-run]
       Default: 50 episodes of each task; --full: every episode; --limit N: N of each task.'
[[ $# -gt 0 ]] || fatal "$usage"
if [[ $1 == -h || $1 == --help ]]; then echo "$usage"; exit 0; fi
[[ $1 != -* ]] || fatal "$usage"
checkpoint=$(cd "$1" && pwd); shift
package=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
tasks='r2r rxr'; limit=50; full=0; limited=0; out="$PWD/outputs/g1-eval"; dry=0
while (($#)); do
    case "$1" in
        --tasks|--limit|--out)
            (($# >= 2)) || fatal "$1 needs a value"
            case "$1" in --tasks) tasks=$2;; --limit) limit=$2; limited=1;; --out) out=$2;; esac
            shift 2;;
        --full) limit=''; full=1; shift;;
        --dry-run) dry=1; shift;;
        *) fatal "unknown option $1";;
    esac
done
GPUS=${GPUS:-8}
if ! [[ $GPUS =~ ^[0-9]+$ ]] || ((GPUS < 2 || GPUS > 16 || GPUS % 2)); then
    fatal 'GPUS must be an even number from 2 to 16'
fi
((!full || !limited)) || fatal '--full and --limit cannot be combined'
((full)) || [[ $limit =~ ^[1-9][0-9]*$ ]] || fatal '--limit must be positive'
read -r -a selected_tasks <<< "$tasks"
((${#selected_tasks[@]})) || fatal '--tasks is empty'
[[ -z $(printf '%s\n' "${selected_tasks[@]}" | sort | uniq -d) ]] || fatal '--tasks names a task more than once'
mkdir -p "$out"; out=$(cd "$out" && pwd)
export VLNCE_POLICY_CHECKPOINT="$checkpoint" VLNCE_POLICY_SEED_BASE="${VLNCE_POLICY_SEED_BASE:-0}"
# Where setup_g1.sh puts the SONIC weights when VLNCE_SONIC_WEIGHTS is not set.
if [[ -z ${VLNCE_SONIC_WEIGHTS:-} && -n ${VLNCE_DATA_ROOT:-} ]]; then
    export VLNCE_SONIC_WEIGHTS="$VLNCE_DATA_ROOT/sonic_weights"
fi
shopt -s nullglob
cd "$package"
mesh=third_party/sonic/gear_sonic_deploy/g1/meshes/pelvis.STL
if ((!dry)) && { [[ ! -s $mesh ]] || head -c 64 "$mesh" | grep -q git-lfs; }; then
    fatal 'the SONIC robot meshes are missing or are Git LFS pointer files; run: bash scripts/setup_g1.sh'
fi
# N episodes spread evenly over the list, as launch_eval.sh --num-episodes spreads them.
select_episodes() {
    awk -v n="${limit:-0}" '{for (i = 1; i <= NF; i++) id[c++] = $i}
        END {if (!n || n >= c) for (k = 0; k < c; k++) print id[k]
             else for (k = 0; k < n; k++) print id[int((2 * k + 1) * c / (2 * n))]}' \
        "$package/vlnce_eval/configs/episodes/g1/${1}_episodes.txt"
}
# The native aggregate parses JSON and checks completeness; count its per-episode scalars.
count_results() {
    local run=$1 measure=$2 listed=$3 id file values win hit wins=0 blocked=0
    while IFS= read -r id || [[ -n $id ]]; do
        [[ -n $id ]] || continue
        file="$run/episodes/$id/metrics.json"
        [[ -f $file && -f $run/episodes/$id/.done ]] || fatal 'a listed episode has no finished result'
        values=$(awk -v measure="$measure" '''
            function number(v) {
                sub(/,$/, "", v)
                if (v == "true") v=1
                if (v == "false") v=0
                if (v !~ /^-?[0-9]+([.][0-9]+)?([eE][+-]?[0-9]+)?$/ ||
                    tolower(sprintf("%g", v+0)) ~ /inf|nan/ || (v+0 != 0 && v+0 != 1)) bad=1
                return v+0
            }
            /^ "success":/ {success=number($2); have_success=1}
            /^ "stop_reason":/ {reason=$0; sub(/^ "stop_reason": "/, "", reason); sub(/",?$/, "", reason); have_reason=1}
            /^ "extra_measures":/ {extra=1; next}
            extra && $1 == "\"" measure "\":" {score=number($2); have_score=1}
            extra && /^ }/ {extra=0}
            END {
                if (bad || !have_success || !have_reason || !have_score) exit 1
                printf "%d %d\n", measure == "body_collision" ? score : (success && reason != "fall"),
                       measure == "scene_blocked" ? score : 0
            }
        ''' "$file") || fatal 'a listed episode has a missing or non-finite required result'
        read -r win hit <<< "$values"
        wins=$((wins + win)); blocked=$((blocked + hit))
    done < "$listed"
    printf '%s %s\n' "$wins" "$blocked"
}
table=''
# Every task is checked before the first one writes or runs anything.
for task in "${selected_tasks[@]}"; do
    [[ $task == r2r || $task == rxr ]] || fatal "unknown task $task"
    episodes="$out/${task}_episodes.txt"
    [[ ! -f $episodes ]] || cmp -s "$episodes" <(select_episodes "$task") ||
        fatal "$out holds $(wc -w < "$episodes") episodes of $task, another selection; run with the option it was made with (--full, --limit N or none) or use a new --out"
done
for task in "${selected_tasks[@]}"; do
    episodes="$out/${task}_episodes.txt"
    if [[ ! -f $episodes ]]; then
        snapshot=$(mktemp "$out/.${task}-episodes.XXXXXX")
        select_episodes "$task" > "$snapshot"
        mv "$snapshot" "$episodes"
    fi
    chmod a-w "$episodes"
    n=$(wc -w < "$episodes")
    for setting in main physical; do
        root="$out/$task-$setting"; mkdir -p "$root"
        export VLNCE_OUTPUT_ROOT="$root"
        flags=(); measure=body_collision
        if [[ $setting == physical ]]; then flags=(--scene-collision); measure=scene_blocked; fi
        args=(--task "$task" --mode g1 --physics
              --shards "$((GPUS / 2))" --measures "$measure" --episodes-file "$episodes" "${flags[@]}")
        runs=("$root"/*/run.env)
        ((${#runs[@]} <= 1)) || fatal "multiple runs in $root; choose a separate --out"
        if ((${#runs[@]})); then args+=(--resume "${runs[0]%/run.env}"); fi
        if ((dry)); then
            bash scripts/launch_eval.sh "${args[@]}" --dry-run
            continue
        fi
        bash scripts/launch_eval.sh "${args[@]}" | tee -a "$root/launch.log"
        runs=("$root"/*/run.env); run="${runs[0]%/run.env}"
        "$HABITAT_PYTHON" -m vlnce_eval.runner.aggregate "$run" --expected-episodes "$n"
        counts=$(count_results "$run" "$measure" "$episodes") || exit 1
        if [[ $setting == main ]]; then
            read -r clear _ <<< "$counts"
        else
            read -r arrival blocked <<< "$counts"
        fi
    done
    if ((!dry)); then
        [[ -n $clear && -n $arrival && -n $blocked ]] || fatal 'native aggregate is missing a required metric'
        if [[ -z $table ]]; then
            table=$(mktemp "$out/.table.XXXXXX")
            trap '[[ ! -e $table ]] || mv "$table" "$table.interrupted"' EXIT
        fi
        printf '%s\t%s\t%s\t%s\t%s\n' "$task" "$n" "$clear" "$arrival" "$blocked" >> "$table"
    fi
done
if ((dry)); then
    echo '[eval-g1] Dry run complete; no episodes executed, no scores and no result files written.'
    exit 0
fi
LC_ALL=C awk -v full="$full" '{n+=$2; safe+=$3; arrived+=$4; blocked+=$5; each = each (NR > 1 ? " and " : "") $2 " " $1 ($2 == 1 ? " episode" : " episodes")}
     END {print "Evaluated: " each (full ? ", every episode of each task (--full)" : ", spread evenly over the list of each task") ".\n";
          print "| Collision-Free SR (%) | Physical-Reach SR (%) | Blocked rate (%) |";
          print "| ---: | ---: | ---: |";
          printf "| %.2f | %.2f | %.2f |\n", 100*safe/n, 100*arrived/n, 100*blocked/n;
          printf "\n**Overall (%d selected episodes): Collision-Free SR %.2f%%; Physical-Reach SR %.2f%%; Blocked rate %.2f%%.**\n", n, 100*safe/n, 100*arrived/n, 100*blocked/n}' "$table" | tee "$out/results.md"
mv "$table" "$out/results.tsv"
trap - EXIT
