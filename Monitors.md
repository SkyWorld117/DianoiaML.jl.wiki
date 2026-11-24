Pass `monitor=Absolute()` to sum absolute errors or
`monitor=Classification()` to count wrong predictions before epoch averaging.
Classification uses the largest score along the first axis. Single-output
classification uses threshold 0.5 by default. Set `threshold=0` for logits.
