# fill experiment

Depth-aware pull-push hole filling for the viewer, moved out of production on
2026-12-05. The user judged that it mostly loses detail: it only spreads the
colours of nearby dots and cannot add any. Most of the code was written by
Claude at the user's "show me".

Production never uses this folder; the code here includes production's
headers (`-I<repo>/production`) and builds with `production/nvcc.sh`.

| File | What |
| --- | --- |
| `fill.h` | `pullPixel` (parent from its 2x2 children: nearest depth, children within 10% averaged), `pushPixel` (a hole whose own parent has colour blends its 4 nearest parents, weights 9-3-3-1, depth-aware) |
| `fill_kernels.cuh` | `depthFromNotesKernel`, `pullKernel`, `pushKernel` |
| `viewer_fill.cu` | production's viewer (2026-12-05) with the fill stage after `resolveKernel`; `viewer_fill <cloud> [levels]`, default 2, 0 = none |
| `tests/` | `test_pull_push.cpp` (CPU hand cases + whole chain), `test_pull_push_kernel.cu` (GPU vs CPU, bit for bit) |
| `run.sh` | builds the tests and the viewer into `build/`, runs the tests |

Run it through production's server:

```sh
experiments/fill/run.sh
python production/replay/server.py --renderer experiments/fill/build/viewer_fill \
    --scene <cloud.bin> --port 8002 --extra 2      # --extra = fill levels
```
