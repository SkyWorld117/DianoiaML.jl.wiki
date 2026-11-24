Pass a loss value as `loss` in [training](https://github.com/SkyWorld117/DianoiaML.jl/wiki/Training).

- `MeanSquaredError()` averages squared errors over each example's features.
- `QuadraticLoss()` and `AbsoluteLoss()` sum feature errors.
- `CrossEntropyWithLogits()` and `BinaryCrossEntropyWithLogits()` take raw scores.
- `CategoricalCrossEntropy()` and `BinaryCrossEntropy()` take probabilities.

To define a custom loss, subtype `AbstractLoss` and implement
`loss_gradient!(dest, loss, predictions, targets)`.
