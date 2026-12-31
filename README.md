# placematch-vpr


## Project layout

- `src/placelens_vpr/` holds the dataset loader, shared evaluation rules and retrieval methods.
- `experiments/orb/` holds the ORB inspection and benchmark scripts.
- `data/gardens_point/` holds the local dataset. Generated previews and logs live in `outputs/orb/`.

Run commands from the repository root:

```bash
uv run python experiments/orb/inspect_orb.py
uv run python experiments/orb/evaluate_orb_final.py
```
