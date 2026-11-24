Pass `monitor=Absolute` to sum absolute errors or `monitor=Classification`
to count incorrect predictions before averaging over an epoch. Classification
uses the largest score on the first axis, or a threshold of 0.5 when there
is one score per prediction.
