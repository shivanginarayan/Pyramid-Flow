# Assistant inspection of sampled frames

This assessment uses seven timestamped frames per clip (0–5 seconds, spaced 20 frames apart), inspected for all 24 clips. It is an assistant assessment of contact sheets, not full video playback, human ratings, or a blinded evaluation. The assistant had already seen the arm mapping. No numerical human scores were entered, and the frozen continuation gate remains undecided.

| Scene, seed | Observation across the three schedules |
|---|---|
| Horse, 2101 | All show substantial horse/rider deformation and changing obstacle/background geometry. No clear motion-plausibility improvement is visible across the sampled frames. |
| Horse, 2102 | All show severe later-frame deformation or loss of coherent horse/rider structure. Fine-emphasized output loses much of the target behind the obstacle in the sampled frames; this does not demonstrate more plausible motion. |
| Airplane, 2101 | All show small apparent airplane/scene shifts. The starting image shows an airplane on a wet runway, whereas the prompt asks for motion across water. This is a prompt/source mismatch that weakens task-validity and interpretation. |
| Airplane, 2102 | Similar limited apparent changes across schedules; no clear useful-motion advantage. The same prompt/source mismatch applies. |
| Schoolgirls, 2101 | All progress toward the foreground. Fine-emphasized output appears to merge or obscure a smaller person later; other outputs also show changing figures and distorted detail. No consistent integrity advantage. |
| Schoolgirls, 2102 | Walking is apparent in all schedules, with changing body/face shapes. Differences are scene-specific; sampled frames do not support a robust preference. |
| Train, 2101 | All show the train moving along the curved track and exiting toward the right; trajectories look broadly similar. |
| Train, 2102 | All show broadly similar train movement and exit. Extra sharpness alone cannot establish better dynamics. |

## Decision

There is no clear consistent visual advantage sufficient to justify a larger GPU sweep from this inspection. This is a qualitative triage recommendation, not a failed preregistered human-rating gate or proof that stage allocation cannot help. Complete independent blinded playback ratings if pursuing a formal pilot decision.

All 16 alternative comparisons met the ±5% measured latency band, so timing feasibility is established for this setup. The coarse allocation averaged 65.9 s versus 67.2 s uniform; this small difference is not evidence of a meaningful deployment speedup. The four development images and two seeds do not support a publication claim.

Before any new generation experiment, inspect source images and choose compatible prompts in a new frozen protocol. Preserve the current prompts and outputs as recorded; editing them retrospectively would invalidate this run's provenance. A broader experiment also needs a specific contribution beyond fixed schedule tuning, given the prior work in protocol/RELATED_WORK.md.
