# Stage 4D — Controlled within-family oracle comparison

Stage 4C found substantial optimistic local oracle headroom in Room while
β=2 led the global scores. Stage 4D asks whether cross-beta pools reduce
error more than equal-size pools that vary training seed within one beta.
The existing seed-42 Room models are the first replicate. Seeds 43 and 44
add six models. Every model uses the corrected Stage 3B CUDA binary.

## Launcher audit and intervention

The Stage 4 launcher originally used seed 42 and a 3,000-iteration budget.
The vendored trainer steps Adam only when `iteration < opt.iterations`
and captures a checkpoint after topology changes and Adam. Therefore
setting `--iterations 2000` would produce a pre-Adam endpoint that differs
from the existing iteration-2000 checkpoint. It would also change the
exposure learning-rate scheduler's `max_steps`, even though exposure
application is disabled here. The XYZ scheduler independently uses
`position_lr_max_steps`.

The new launcher options retain `opt.iterations=3000` and all existing
scheduler, optimizer, image resolution, exposure, SH and densification
settings. At iteration 2000 it performs normal densification/pruning and
Adam, then writes the ordinary checkpoint. At entry to the iteration-2001
learning-rate callback it verifies the milestone file and exits before
changing the LR or rendering another view. It evaluates only iteration 2000
for the new runs. No opacity reset occurs before or at that milestone.
Existing seed-42 training, recovery and evaluation behavior is preserved.

Each run creates the production Room initialization, verifies its state
against seed 42, and replays that snapshot for all three betas. The new
seeds change the isolated without-replacement camera shuffle sequence
and seed Python, NumPy and Torch. Random split offsets consequently vary
across seeds, and may diverge across betas because the split events select
different points. Camera scheduling does not depend on any of those draws.
The input point cloud and its model parameters are deterministic and held
fixed across seeds, as are all 39 held-out cameras and image content.
CUDA reductions may introduce small run-to-run nondeterminism. This
protocol does not vary the initialization geometry or the data split.

## Oracle definitions and inference

Each pool contains exactly three models. Primary pools are the three
within-beta triples across seeds 42/43/44 and the three cross-beta
triples at matched seed. The sensitivity includes all 27 cross-beta
triples, including 24 mixed-seed combinations. Models share held-out
cameras and GT is verified against the training tensor hashes.

The oracle selects the minimum RGB MSE per pixel or nonoverlapping
16/32/64 cell, with truncated border cells. Within each view, costs are
weighted by pixel area, and every view receives equal scene weight.
Reported gains use two references: the single constituent with the
lowest pooled PNG MSE (selected once per pool), and the common β=2
seed-42 model. Relative gain is reduction divided by the reference MSE.
Per-view and absolute gains are retained. In cross-minus-within
contrasts, negative values favor the cross-beta oracle.

The paired 95% percentile intervals resample the same 39 complete views
for every pool and contrast. Matched and all-cross averages are computed
within view before resampling. These are conditional uncertainty intervals
for this scene and these trained models. The 27 combinations are dependent,
not 27 independent training repeats. No pixel, patch or combination is
used as an independent replicate.

Tie sensitivity reports the unit and area fraction with top-two MSE
gap at most 0, 1e-5, or 5e-5. Ties do not change the oracle minimum.
Descriptive quality/capacity sensitivity reuses all cross-beta pools
within ±5% and ±10% of the within-pool's best individual MSE or total
primitive count, separately. Empty bands remain empty. Individual
model quality and counts and each pool's count range are also reported.
These checks do not control for unequal representation capacity or the
different support bounds. The oracle is an optimistic ground-truth
diagnostic. Three seeds from one scene do not establish generalization
or a causal kernel-only effect.

## Run sequentially on gpu004

```bash
cd /home/rizk_lab/shared/kiran/kernel-specialization-3d-splatting
git switch experiment5-controlled-kernels
git pull --ff-only origin experiment5-controlled-kernels
conda activate /home/rizk_lab/shared/kiran/envs/kernel_exp5
module load cuda/12.3

EXP=experiments/tpami_kernel_intervention
SEED42=${RUN:?Set RUN to the completed seed-42 Room pilot directory}
SOURCE=results/exp5_stage3b/run.c4cw6FKH/stage3b.json
BUILD=$(python -c 'import json,pathlib,sys; print(pathlib.Path(json.load(open(sys.argv[1]))["package"]).parent.parent)' "$SOURCE")
BASE="$PWD/outputs/$EXP/room_stage4d"
mkdir -p "$BASE"
SEED43="$BASE/seed43"
SEED44="$BASE/seed44"
for SEED_VALUE in 43 44; do
  PYTHONHASHSEED="$SEED_VALUE" python -u "$EXP/scripts/room_pilot.py" \
    --seed "$SEED_VALUE" --endpoint 2000 --reference-run "$SEED42" \
    --output "$BASE/seed$SEED_VALUE" --rasterizer-dir "$BUILD" || break
done
```

Confirm both new `comparison.json` files report `passed`, then run
the CPU-only comparison. It needs NumPy and Pillow. Use a fresh
analysis directory and keep the prepared GT images accessible.

```bash
OUT="$PWD/results/exp5_room_stage4d/$(date +%Y%m%d_%H%M%S)"
CUDA_VISIBLE_DEVICES="" python -u "$EXP/scripts/compare_room_oracles.py" \
  --seed42 "$SEED42" --seed43 "$SEED43" --seed44 "$SEED44" --output "$OUT"
```

Start with `oracle_summary.csv`, `paired_contrasts.csv`, and
`individual_models.csv`. The per-view CSVs, tie/quality/capacity sensitivity
tables, and `oracle_summary.json` are written alongside them. If a new seed
run is interrupted, the same training command can use `--recover` against
that seed directory and the same `--seed`, `--endpoint`, and
`--reference-run`. Existing seed-42 outputs are read only.
