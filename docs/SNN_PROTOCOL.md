# SNN temporal benchmark (exploratory)
This experiment implements a software-simulated recurrent leaky integrate-and-fire (LIF) network, not a physical popcorn experiment, biological hypothalamus or consciousness measurement. It supplements the earlier seven-family paired-probe benchmark; that earlier package has not yet been imported into this repository.

## Protocol
Four synthetic popcorn-like event regimes have exactly eight binary events in each of three channels over 80 unitless time steps: synchronous, delayed, advanced, independent. The third channel is distractor activity. Each of five seeds defines one 24-neuron random sparse recurrent network and separate training, held-out and shifted datasets. Each split has 4 classes, 120 training or 80 evaluation cases per class; shifted increases relative timing jitter. Same data and linear ridge readout (penalty 10, standardized training features) for all arms. No hyperparameter search or independent preregistration. The direct lag baseline exposes correlations at lags -6 through +6, and is intentionally strong for this constructed task.

Network update: v(t) = leak*v(t-1) + bias + input weights*x(t) + recurrent weights*spikes(t-1). At v >= 1, emit a binary spike and reset to zero; otherwise clip below at -1. Four signed recurrent edges per neuron, fixed random input weights. Readout pools spikes into four 20-step windows; the analog comparator uses the same weights and pooling, with clipped continuous states instead of spikes and reset. Recurrence ablation removes only recurrent edges. Time shuffle permutes each channel separately for train and evaluation, preserving counts. Label shuffle randomizes training labels. These controls do not hold every feature distribution or compute budget constant.

Primary exploratory contrast: recurrent SNN minus direct lag classifier accuracy, with a practical target of >5 percentage points in each seed. Report every arm regardless of result. No inferential confidence claim from five seeds. No actual acoustic recordings, physical power measurements, neural hardware, or language model interventions. This is a task constructed to contain temporal information, not a test of the overall seven-family hypothesis. Even a positive contrast would establish only this simulation's performance under its assumptions.

## Reproduce
Node.js 20+; no dependencies.
```sh
node experiments/snn.mjs --test
node experiments/snn.mjs --out evidence/snn-reproduction
```
Outputs: all predictions, confusion matrices per seed, four full spike/voltage traces, summary and SHA-256 manifest. The committed summary was executed from the same function bodies in a V8 JavaScript environment before packaging the Node CLI; the CLI and CI workflow were not executed there. Do not interpret modeled spike activity as power consumption.
