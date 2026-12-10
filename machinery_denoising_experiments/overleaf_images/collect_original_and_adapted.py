"""Crop original paper artwork without redrawing and collect figure pairs.

Requires PyMuPDF. The two downloaded public PDFs live in source_papers.
The local CNN--TCN paper is already present in the repository.
"""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile

import fitz

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
DEST = ROOT / "all_figures"

ORIGINALS = [
    dict(stem="original_pyramidal_flow", path=ROOT / "source_papers/pyramidal_flow.pdf",
         page=4, figure="Figure 2", clip=[107, 74, 505, 205],
         source="https://arxiv.org/pdf/2410.05954",
         citation="Jin et al., Pyramidal Flow Matching for Efficient Video Generative Modeling, ICLR 2025 (b5)."),
    dict(stem="original_flowse", path=ROOT / "source_papers/flowse.pdf",
         page=2, figure="Figure 1", clip=[311, 73, 541, 278],
         source="https://www.isca-archive.org/interspeech_2025/wang25s_interspeech.pdf",
         citation="Wang et al., FlowSE: Efficient and High-Quality Speech Enhancement via Flow Matching, Interspeech 2025 (b4)."),
    dict(stem="original_cnn_tcn", path=REPO / "Research papers/Acoustic fault diagnosis method.pdf",
         page=6, figure="Figure 4", clip=[37, 51, 289, 405],
         source="https://doi.org/10.1016/j.measurement.2025.118482",
         citation="Liu et al., Acoustic fault diagnosis method for rotating machinery based on improved spectral subtraction and CNN-TCN model, Measurement 256, 118482, 2025 (b1)."),
]


def main():
    DEST.mkdir(exist_ok=True)
    records = []
    for item in ORIGINALS:
        with fitz.open(item["path"]) as source:
            crop = fitz.Rect(item["clip"])
            out = fitz.open()
            page = out.new_page(width=crop.width, height=crop.height)
            page.show_pdf_page(page.rect, source, item["page"] - 1, clip=crop)
            out.save(DEST / (item["stem"] + ".pdf"), garbage=4, deflate=True)
            page.get_pixmap(matrix=fitz.Matrix(500 / 72, 500 / 72), alpha=False).save(
                DEST / (item["stem"] + ".png"))
            (DEST / (item["stem"] + ".svg")).write_text(page.get_svg_image(), encoding="utf-8")
            out.close()
        records.append(dict(filename=item["stem"], source=item["source"],
                            citation=item["citation"], figure=item["figure"],
                            pdf_page=item["page"], crop_points_top_left=item["clip"],
                            source_sha256=hashlib.sha256(item["path"].read_bytes()).hexdigest(),
                            treatment="Cropped from original PDF; artwork and colors unchanged; external caption excluded."))

    pairs = [
        ("01_end_to_end/denoising_classification_pipeline", "adapted_end_to_end"),
        ("02_pyramidal_flow/adapted_pyramidal_flow", "adapted_pyramidal_flow"),
        ("03_flowse/adapted_flowse", "adapted_flowse"),
        ("04_cnn_tcn/adapted_cnn_tcn", "adapted_cnn_tcn"),
    ]
    for existing, name in pairs:
        for ext in ("pdf", "png", "svg"):
            shutil.copy2(ROOT / (existing + "." + ext), DEST / (name + "." + ext))
    (DEST / "original_sources.json").write_text(json.dumps(records, indent=2) + "\n")
    with zipfile.ZipFile(ROOT / "all_figures.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(DEST.iterdir()):
            if path.is_file():
                archive.write(path, Path("all_figures") / path.name)
    print("Collected", len(list(DEST.glob("*.pdf"))), "figures in", DEST)


if __name__ == "__main__":
    main()
