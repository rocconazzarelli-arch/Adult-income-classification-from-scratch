<picture><source media="(prefers-color-scheme: dark)" srcset="docs/cover-dark.svg"><img src="docs/cover-light.svg" alt="The accuracy of one neural network over 100 epochs, trained with RMSProp, AdaGrad and SGD with momentum" width="100%"></picture>

# Adult Income Classification from Scratch

Can a census form tell whether a person earns more than 50,000 dollars a year? This project answers with a neural
network written by hand, down to the optimisers, and compares it with a k-nearest neighbours pipeline on the
UCI Adult dataset (32,561 people).

The animation replays the training saved in the notebook: one network, three ways to learn. In every block, the lit
dots are the share of validation cases it gets right at that epoch.

## Results

Accuracy on 6,513 people never seen during training:

| Model | Test accuracy |
|---|---:|
| Neural network, RMSProp | **85.4%** |
| Neural network, AdaGrad | 85.2% |
| Neural network, SGD with momentum | 84.4% |
| k-nearest neighbours (k = 17) | 84.4%, ROC-AUC 0.893 |
| Always answering "up to $50K" | 75.9% |

The three optimisers start very differently and end within one point of each other. The last row is there for
perspective: three people in four earn less than the threshold, so accuracy alone flatters every model.

### Who gets missed

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/missed-dark.svg"><img src="docs/missed-light.svg" alt="Dots showing the test set: 92 percent of people earning up to 50 thousand dollars are recognised, against 61 percent of those earning more" width="100%"></picture>

The same 84.4% of the k-nearest neighbours model, split by class. It recognises 92% of the people below the threshold
and only 61% of those above it.

## Three ways to learn

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/descent-dark.svg"><img src="docs/descent-light.svg" alt="Contour lines of a valley with three paths to the bottom: Momentum overshoots and swings back, AdaGrad takes shorter and shorter steps, RMSProp keeps an even stride" width="100%"></picture>

The same three update rules as the notebook, here on a valley with only two weights so that their paths can be seen.

## What is written by hand

[`01_ann_from_scratch.ipynb`](notebooks/01_ann_from_scratch.ipynb) uses JAX only for arrays and gradients:

- Glorot initialisation, a 105 → 256 → 512 → 256 → 2 network with `tanh` layers, cross-entropy and accuracy;
- RMSProp, AdaGrad and SGD with momentum, each with its own training loop on mini-batches;
- a grid search over layers, batch size, learning rate and decay, and the learning curves of the three optimisers.

[`02_knn_pipeline.ipynb`](notebooks/02_knn_pipeline.ipynb) uses scikit-learn: scaling and one-hot encoding in one
pipeline, stratified cross-validation, a grid search over neighbours, distance and weighting, then confusion matrix,
ROC, precision-recall and learning curves.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

The notebooks download the public UCI Adult dataset when no local CSV is found.

## Author

Rocco Nazzarelli, MSc student in Computer Science and Engineering (Artificial Intelligence) at Politecnico di Milano.
