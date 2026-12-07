# ML-F1-Race-Prediction
CSCI 467 Final Project

## How to reproduce our results?

First install requirements:

```pip install -r requirements.txt```

Dataset already provided, but here is how to generate new one (with f1 creds in env file): 

```python data_gen.py```

To run the models and re-generate our table 3:

```python src/model.py```

To generated the 3 figures and the csv with data for analysis:

```python src/plots.py```

To generate table 2, and the analysis mentioned above (must be ran after command above (plots.py)):

```python src/analysis.py```
