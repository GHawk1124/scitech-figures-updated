# SciTech 2027 figure scripts

Each folder is self-contained; dependencies are declared inline (PEP 723), so one
`uv run` installs them and writes the PNG to that folder's `output/`.

| Fig | Command |
|---|---|
| 5 – YBCO coil field map | `cd fig5_coil_field_map && uv run gen_coil.py` |
| 6 – quench boundary | `cd fig6_quench_boundary && uv run gen_quench_boundary.py --full-scale [--jc-basis tape]` |
| 7 – arm IK pose (3D iso) | `cd fig7_arm_3d_iso && uv run snapshot.py` |
| 8 – detumble timeline | `cd fig8_detumble_timeline && uv run gen_detumble_timeline.py` |

Generated figures are committed under each `output/` folder. See `REVIEW_NOTES.md` for the open issues.
