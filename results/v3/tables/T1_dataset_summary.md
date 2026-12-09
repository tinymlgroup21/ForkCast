# T1. Dataset summary

Table `T1_dataset_summary`. Written 2026-11-28T01:14:14Z. Label version v3. Unit table hash `c2d6b10d0f5f`. Splits manifest hash `b08e5070a14a`.

- Registry SHA256: units.jsonl `6bb97053c0e55dd285b50a8604860bda7b6dfccc31e1bf38d5120fde68531d47`, nodes.jsonl `131bbff5f0c898f7c019f879316760554aacf9482151ee32294539661aa6cf33`.
- Label version v3. Parents with a folder: 322. Parents with train or val units: 220.
- Labelled units by split: train 8,380, val 2,490. Unlabelled train and val units: 0, all with a magnitude pruning step (no v2 labels).
- Program length histogram (labelled): 1: 3,543, 2: 3,914, 3: 2,393, 4: 1,020.
- Last action histogram (labelled): cpt 220, ft 1,358, gptq 2,952, lora 2,200, magnitude 930, rtn 1,567, sparsegpt 724, wanda 919.
- State fields: 80 (8 global, 72 block). Runtime fields: 3, absent from the dataset. The fixed-width 429-column vector of the proposal does not exist; the feature vector of spec section 3.3 replaces it.
- Unavailable fields: `rt0.*`, `rtn.*` (3 fields each): unavailable on all 25,358 units; `sn.*` (80 fields): unavailable on 4,519 of 10,870 labelled units (quantized endpoints); `h.tokens_seen`, `h.current_lr`: unavailable on 3,046 labelled units (58 parents without a known schedule); `last_step_measured` mode: unavailable on 565 labelled units (path through a sealed node); `gpu_seconds_path`: unavailable on 565 labelled units.

## Splits and folds

|  | Training units | Score units | Main units | cpt units excluded | Units without labels | Candidate sets of size 3 or more | Units in those sets | Swapped-order pairs | Sibling triples | Units with last step unavailable | Replicate pairs on the score parents | Noise floor of the split |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| heldout_seed | 4,766 | 1,080 | 1,003 | 77 | 0 | 166 | 781 | 6 | 176 | 0 | 1,984 | 0.0225 [0.0172, 0.0289] |
| heldout_size | 3,811 | 2,035 | 1,863 | 172 | 0 | 308 | 1,430 | 26 | 330 | 113 | 1,492 | 0.0079 [0.0053, 0.0107] |
| heldout_stage | 1,895 | 789 | 726 | 63 | 0 | 105 | 581 | 19 | 166 | 48 | 656 | 0.0497 [0.0377, 0.0645] |
| heldout_stage_b | 5,057 | 789 | 726 | 63 | 0 | 105 | 581 | 19 | 166 | 48 | 656 | 0.0497 [0.0377, 0.0645] |
| loso/seed1 | 7,075 | 1,049 | 952 | 97 | 0 | 156 | 744 | 18 | 186 | 61 | 1,919 | 0.0225 [0.0172, 0.0289] |
| loso/seed2 | 7,219 | 905 | 832 | 73 | 0 | 148 | 619 | 5 | 132 | 52 | 0 | 0.0225 [0.0172, 0.0289] |
| loso/seed3 | 7,187 | 937 | 854 | 83 | 0 | 148 | 649 | 4 | 134 | 41 | 0 | 0.0225 [0.0172, 0.0289] |
| loso/seed4 | 7,197 | 927 | 853 | 74 | 0 | 147 | 645 | 3 | 140 | 43 | 0 | 0.0225 [0.0172, 0.0289] |
| loso/seed5 | 7,176 | 948 | 856 | 92 | 0 | 142 | 631 | 5 | 140 | 41 | 0 | 0.0225 [0.0172, 0.0289] |
| loso/seed6 | 7,044 | 1,080 | 1,003 | 77 | 0 | 166 | 781 | 6 | 176 | 0 | 1,984 | 0.0225 [0.0172, 0.0289] |
| new_family | 5,846 | 2,278 | 2,075 | 203 | 0 | 331 | 1,642 | 34 | 447 | 75 | 872 | 0.0200 [0.0169, 0.0239] |
| new_programs | 6,340 | 368 | 355 | 13 | 0 | 4 | 13 | 0 | 0 | 25 | 1,721 | 0.0221 [0.0168, 0.0284] |
| new_programs_other | 6,340 | 336 | 321 | 15 | 0 | 29 | 129 | 0 | 20 | 8 | 804 | 0.0201 [0.0169, 0.0240] |

## Notes

- Noise floor of the split: unweighted mean of `tau_tie` on `d_c4` over the score parents (spec section 5.6), with the means of the pair-bootstrap bounds. The bounds come from a pair bootstrap inside the replicate parent of each stratum, not from a parent bootstrap, and do not cover the seed-transfer assumption.
- Swapped-order pairs and sibling triples are counted among the main units of the split (spec section 8.6).
- Units without labels: registered train and val units on the score parents without v2 labels (magnitude pruning).
