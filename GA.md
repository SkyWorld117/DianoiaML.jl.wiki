`GA.fit` takes `models`, `input_data`, `output_data`, `monitor`, and
`num_copy`. Supply distinct model instances. `num_copy` selects the number
of candidates to carry over and `α` sets the mutation probability.

Defaults are `α=0.01`, `epochs=20`, and `batch=32`. `mini_batch` can
override `batch`.
