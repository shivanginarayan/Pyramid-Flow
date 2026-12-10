# Original and adapted figures together

All seven pictures are here in PDF, PNG, and SVG formats.
Use PDFs for Overleaf; they preserve the source artwork as well as vector
content where present in the original. PNG previews are 500 dpi for original
crops and 400 dpi for adapted diagrams.

| Original artwork | Our adapted implementation |
| --- | --- |
| `original_pyramidal_flow` — Jin et al., Figure 2, PDF page 4 | `adapted_pyramidal_flow` |
| `original_flowse` — Wang et al., Figure 1, PDF page 2 | `adapted_flowse` |
| `original_cnn_tcn` — Liu et al., Figure 4, PDF page 6 | `adapted_cnn_tcn` |
| No original counterpart: this is our experiment pipeline | `adapted_end_to_end` |

`original_` files are cropped from the papers without redrawing, recoloring,
or changing their labels. The surrounding article caption/body is excluded;
figure panel labels remain. Their colors are intentionally preserved.
`adapted_` files are our generated black-and-white schematics.
The original PF figure illustrates its spatial pyramid, not every internal
transformer layer. The original CNN--TCN figure does not establish that our
implementation exactly reproduces the authors' network.

Sources:

- PF: https://arxiv.org/pdf/2410.05954 (citation b5).
- FlowSE: https://www.isca-archive.org/interspeech_2025/wang25s_interspeech.pdf (b4).
- CNN--TCN: https://doi.org/10.1016/j.measurement.2025.118482 (b1), extracted
  from the locally supplied paper.

`original_sources.json` records crop bounds, source PDF hashes, page numbers,
and attribution. Cite the original paper when using an `original_` image.
The files do not establish publisher permission: reuse-license/permission
status has not been verified. Do not write “reproduced with permission” unless
permission has actually been obtained or the applicable license authorizes it.

Upload this folder as `all_figures` in Overleaf. `figure_includes.tex` contains
copy-paste figure blocks. Original colors and source labels have been retained;
the adapted end-to-end diagram is our own and requires no original-paper figure.
