# Prior-work gate (checked 2026-11-18)

- [Pyramidal Flow Matching](https://arxiv.org/abs/2410.05954): original shared transformer with spatial pyramid and temporal history compression. Existing local inference already supports stage-specific step counts. Merely changing the list is not a novel architecture.
- [Video-T1, ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Liu_Video-T1_Test-time_Scaling_for_Video_Generation_ICCV_2025_paper.pdf): test-time search, including PF SD3/FLUX evaluations. Broad claims of first PF test-time compute optimization are ruled out.
- [Dynamic Video Generation](https://arxiv.org/abs/2605.21042), v2 October 2026: training-free content-aware compute allocation over time and space. Broad adaptive spatiotemporal allocation is already covered.
- [Heterogeneous Step Allocation](https://arxiv.org/abs/2605.06892): token-specific step budgets using velocity dynamics and cache synchronization, evaluated on Wan-2 and LTX-2. Broad nonuniform step allocation is already covered.
- PyramidalWan also appeared in search and should be reviewed in full before proceeding; publisher PDF access failed during this check. This is an unresolved literature item, not evidence of novelty.

Decision: proceed only with the bounded diagnostic requested by the user. No publication contribution has been established. A reproducible PF-specific motion/runtime tradeoff could motivate further research, but cannot alone justify novelty. This targeted review is not exhaustive and cannot prove absence of prior work.
