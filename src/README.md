# Source

[`p4_sim.py`](p4_sim.py) is the rolling simulation that all experiments use: at each retraining day T it trains the balanced random forest on all labelled joints before T, sets the threshold t from the latest labelled true defects (Neyman–Pearson rank), and decides the joints up to the next retraining (released if the score is below t). Operator labels and the random audit of released joints feed the next step.

How it is used: the scripts in [`../scripts`](../scripts). How it is tested: [`../tests`](../tests).
