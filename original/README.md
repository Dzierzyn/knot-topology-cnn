# Original thesis scripts (2023)

These files are preserved **verbatim** from the original repository, with only their
filenames normalised. They are here for provenance: everything in `src/` is a cleanup
of the code below, and the Evaluation section of the top-level README is a critique of it.

| File | Original name |
|---|---|
| `model1_cnn.py` | `final_models/Model 1.py` — six-class variant (includes `6_1`) |
| `model2_cnn_closed_knots.py` | `final_models/Model 2 - closed knots.py` — five-class variant, the one reported |
| `FFNN_MLP/mlp_keras_tuner.py` | `FFNN_MLP/srcipt_with_keras_tuner.py` — 30-trial random search |
| `FFNN_MLP/mlp_best_hyperparameters.py` | `FFNN_MLP/script_best_hyperparameters.py` |
| `FFNN_MLP/mlp_evaluate.py` | `FFNN_MLP/open_model.py` |
| `FFNN_MLP/gpu_check.py` | `FFNN_MLP/tensortest.py` |

They will not run as-is: every one of them hardcodes
`/home/daniel/PycharmProjects/Magisterka/...`. That is one of the things `src/knots/data.py` fixes.
