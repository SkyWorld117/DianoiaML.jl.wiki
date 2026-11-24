Pass a loss module as `loss_function` in [training](https://github.com/SkyWorld117/DianoiaML.jl/wiki/Training).

- `Mean_Squared_Error` averages squared errors over the features of each example.
- `Quadratic_Loss` uses squared errors and `Absolute_Loss` uses absolute errors.
- `Categorical_Cross_Entropy_Loss` works with class probabilities from `Softmax`.
- `Binary_Cross_Entropy_Loss` works with probabilities from `Sigmoid`.
