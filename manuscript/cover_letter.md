Sabeen Parii\
School of Computer Science and Artificial Intelligence, Wuhan University of Technology, Wuhan 430070, China\
sabeenparii@whut.edu.cn

2 December 2026

The Editor\
AIMS Mathematics

Dear Editor,

We submit our manuscript "Does the quantum feature map help? Parameter-matched classical controls for a time-only hybrid quantum surrogate of a cardiotoxicity model" for consideration as a research article in AIMS Mathematics.

**Why the paper is a valuable addition.** Hybrid quantum neural networks are being proposed as surrogates for compartmental disease models, but their accuracy is rarely compared with classical networks of the same size. We test this directly. A five-qubit hybrid network and three controls that share its classical head and its 1,154 trainable parameters were trained under one protocol, written before the runs, on deterministic trajectories and stochastic sample paths with held-out interpolation and extrapolation windows (480 runs, crossed bootstrap with Holm correction). The protocol's criterion for a benefit of the circuit, a lower error than both classical layers after Holm correction, was met in none of the six settings, and a dated amendment with the exact published circuit (240 further runs) gave the same picture. Post hoc checks did not change this result. They include a learning-rate search, an output without the sigmoid ceiling, a classical layer with the fixed frequencies of the circuit, scoring of the noisy-data models against the deterministic trajectory, an extension to 20 sample paths per noise level, a circuit with trainable input scaling, four times longer training and readouts of untrained circuit features, which separate the function class from training. Six inferential methods gave the same answer to the benefit question. A positive control on a periodically forced version of the model, whose frequency lies inside the spectrum of the circuit, tests whether the spectral argument also predicts when the circuit does well; there, a cosine layer whose frequencies could reach the forcing extrapolated better than the circuit. The paper provides a reusable protocol for evaluating quantum surrogates of differential equation models. The protocol, the amendment, the code and every run are public (GitHub, archived on Zenodo, doi:10.5281/zenodo.24728092), and the protocol documents are also included as Supplementary file 2.

**Mathematical content.** Proposition 3.1 gives the frequency spectrum of every feature of the circuits in terms of the encoding gates in the light cone of the measured qubit. It shows that entanglement raises the degree of the standard circuit from three to at most 15. Proposition 3.3 sharpens this bound with a Pauli-path argument for any single-qubit Pauli encoding, and an exact rational computation certifies that the sharper bound is attained for almost every parameter vector. Proposition 6.1 uses Chebyshev polynomials to show how strongly a linear readout of such features can amplify small errors beyond the training window, which turns the spectral explanation of the extrapolation gap into a quantitative statement. Proposition 2.1 shows that the second moment of the cardiotoxicity compartment grows without bound at the higher noise level, and exact moment equations show why the mean trajectory is not a typical path. The experiments then test whether the larger spectrum of the entangled circuit helps.

**Relation to previously published work.** The study builds directly on A. Alrajhi and M. Ullah, AIMS Mathematics 11 (2026) 38850-38894, who analyzed the deterministic and stochastic cardiotoxicity model and trained a hybrid quantum network on it. Their ablation already removed the entangling gates and varied the circuit, and the authors stated that no advantage over conventional networks had been established. Our study adds what that ablation did not contain: classical feature layers of exactly the same size, held-out extrapolation, several seeds and sample paths, and prespecified inference. We report our results as a complement to that work; on the shared interpolation window, our error for the circuit without entanglement agrees with the published one (normalized error 0.060).

**Decision rule.** The protocol requires, for a benefit of the circuit, that both contrasts with the classical layers lie significantly below zero after Holm correction, and it calls a single contrast a difference when its 95% interval excludes zero. The manuscript therefore reports the Holm-adjusted test as the primary verdict and the unadjusted interval beside it. The two differ in two of 36 contrasts, and the benefit criterion is met under neither. An earlier rule, fixed after the results, is kept as a sensitivity analysis and agrees with the Holm-adjusted test in every contrast.

**Reviewers.** We have no opposed reviewers.

**Declarations.** All authors confirm that the manuscript will be considered for publication in AIMS Mathematics in Open Access format, that it has not been published and is not under consideration for publication elsewhere, and that no previously published material is reproduced in it. The paper has not been submitted before to any AIMS mathematics journal. This research received no external funding, and all authors declare no conflicts of interest. The use of generative AI tools is declared in the manuscript.

Thank you for considering our manuscript.

Yours sincerely,

Sabeen Parii (corresponding author), on behalf of all authors
