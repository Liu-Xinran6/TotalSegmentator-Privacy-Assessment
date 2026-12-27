| file | needed to run model | original | minimal |
|---|---|---|---|
| `.DS_Store` | no | present | — |
| `._.DS_Store` | no | present | — |
| `<trainer>/dataset.json` | yes | present | present |
| `<trainer>/dataset_fingerprint.json` | no | present | — |
| `<trainer>/fold_N/checkpoint_final.pth` | yes | present: timestamps; optimizer state; training curves | present |
| `<trainer>/fold_N/debug.json` | no | present: hostname; paths; timestamps | — |
| `<trainer>/fold_N/progress.png` | no | present: training curves | — |
| `<trainer>/plans.json` | yes | present | present |