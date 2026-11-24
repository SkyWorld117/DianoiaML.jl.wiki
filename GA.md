Use `fit_population!(models, batches; monitor, keep, mutation=0.01, epochs=1)`
to select and recombine a population. Candidates must own distinct
parameter arrays with matching shapes and ties. The monitor scores a batch,
with lower scores preferred. `keep` is the number of candidates retained.
