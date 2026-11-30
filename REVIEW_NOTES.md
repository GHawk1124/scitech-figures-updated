# Review notes: SciTech 2027 Figures 5 to 8

Written in ASD-STE100 Simplified Technical English.

## 1. Figure 5: coil field map

- Defect: the script used millimetres. Magpylib 5 and later uses metres and tesla.
- Result: the coil was 1000 times too large. The colorbar showed tesla, not millitesla.
- Correction: the script now gives metres to magpylib. It changes the result to mT.
- The coil is now at full scale. The inner radius is 247.6 mm. The outer radius is 328.6 mm.
- At 800 A, this coil gives a dipole moment of 4,200 A·m². This agrees with the paper.
- The old coil (20 mm to 101 mm) gave only 211 A·m².
- Action: replace Figure 5 in the paper. Make sure that the caption gives the new radii.

## 2. Figure 6: method in the paper is not correct

- The paper says that Figure 6 comes from a coupled finite element model.
- This is not true. `sweep.py` uses `run_analytical`. This is a lumped thermal ODE for each turn.
- Action: change the paper text to "analytical per-turn thermal model".
- Alternative: do the sweep again with the FEniCSx model.

## 3. Figure 6: critical current was too high

- Defect: the model divides the current by the full tape area (4 mm × 100 µm).
- It compares this value with J_c of the YBCO layer only. This layer is 1 µm thick.
- The model also applies the (1 − T/T_c) factor from 0 K, not from 77 K.
- Result: I_c at 77 K and 0 T was 1,960 A. A real 4 mm tape has approximately 100 A to 200 A.
- Correction: the script now converts J_c to an engineering value for the full tape area.
- After the correction, I_c at 77 K and 0 T is 120 A.
- Use `--jc-basis tape` to get the old values again.

| T (K) | Old max safe current (A) | Corrected max safe current (A) |
|---|---|---|
| 20 | 2,250 | 375 |
| 30 | 2,050 | 335 |
| 40 | 1,850 | 295 |
| 50 | 1,600 | 250 |
| 60 | 1,350 | 200 |
| 77 | 800 | 105 |

The values are for the full-scale coil. The old values use 50 A steps. The corrected values use 5 A steps.

- Effect on the design: 20 turns at 800 A is not possible.
- At 20 K and 375 A, the full-scale coil gives approximately 2,000 A·m².
- To get 4,200 A·m², the team must add turns, make the radius larger, or use more tapes in parallel.
- Action: the team must select a new design point. Then update the paper text, Figure 5 and Figure 6.

## 4. Figure 6: other changes

- The old sweep used large steps (2,000 A, then 2,500 A). Thus 20 K and 30 K both showed 2,000 A.
- The new sweep uses small steps. The maximum current is 6,000 A.
- Coil radius has almost no effect on the result. In this model, radius changes only a small local field term.
- The plot now has a legend. It has more space on the right side.

## 5. DDPG model (Figure 7)

- `parameters.py` uses 200 turns and 0.005 m² area. Thus 4,200 A·m² needs 4,200 A.
- This does not agree with the coil in the paper. It has an effect only on the coil power value.
- Action: change these values to agree with the selected design point.

## 6. Paper text to update

- Section on the detumbler: "2,000 A at 20 K" is not correct. The old model gives 2,250 A.
- If the team uses the corrected model, change all values of 800 A and 2,000 A.
- Figure 5 caption: give the coil radii.
