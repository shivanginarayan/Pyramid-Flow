"""Draw original monochrome schematics of the implemented model adaptations.

Run with the pyramid Python environment. Architecture is checked against local
code; original papers provide the reference structure, not copied artwork.
"""

from pathlib import Path
import runpy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

ROOT = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                     "pdf.fonttype": 42, "ps.fonttype": 42,
                     "svg.fonttype": "none"})


class Diagram:
    def __init__(self, height):
        self.fig, self.ax = plt.subplots(figsize=(7.0, height * 0.7))
        self.fig.subplots_adjust(left=0.012, right=0.988, bottom=0.015, top=0.985)
        self.ax.set(xlim=(0, 10), ylim=(0, height))
        self.ax.axis("off")

    def text(self, x, y, label, size=8, weight="normal", ha="center", va="center"):
        return self.ax.text(x, y, label, fontsize=size, ha=ha, va=va,
                            fontweight=weight, linespacing=1.3, zorder=4)

    def box(self, x, y, w, h, label, changed=False, size=8):
        self.ax.add_patch(Rectangle((x, y), w, h, fill=True,
                         facecolor="white", edgecolor="black", linewidth=0.8,
                         linestyle=(0, (4, 2)) if changed else "solid", zorder=2))
        self.text(x+w/2, y+h/2, label, size=size)

    def line(self, points, dashed=False):
        self.ax.plot(*zip(*points), color="black", linewidth=0.8,
                     linestyle="--" if dashed else "-", zorder=1)

    def arrow(self, a, b, dashed=False):
        self.ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>",
                         mutation_scale=8, color="black", linewidth=0.8,
                         linestyle="--" if dashed else "-", shrinkA=0,
                         shrinkB=0, zorder=1))

    def heading(self, label, y):
        self.text(0.15, y, label, size=9, weight="bold", ha="left")

    def save(self, folder, stem):
        dest = ROOT/folder
        dest.mkdir(exist_ok=True)
        for ext in ("pdf", "svg", "png"):
            path = dest/f"{stem}.{ext}"
            self.fig.savefig(path, dpi=400, facecolor="white")
            print(path)
        plt.close(self.fig)


def pf():
    d = Diagram(6.25)
    d.heading("(a) Adapted PF: connected coarse-to-fine inference", 6.0)
    d.box(.15, 5.11, 1.55, .55, "Noisy motor audio\n44.1 kHz; 3 s", True)
    d.box(2.02, 5.11, 2.03, .55, "Normalized log-Mel\n128 × 259", True)
    d.box(4.37, 5.11, 2.25, .55, "Pad to 128 × 288\nPixel-unshuffle ×4", True)
    d.box(6.94, 5.11, 2.91, .55, "Packed tensor: 16 × 1 × 32 × 72\nBilinear spatial pyramid", True, 7.5)
    for a, b in [(1.70,2.02),(4.05,4.37),(6.62,6.94)]:
        d.arrow((a,5.385),(b,5.385))

    # Stage dimensions are packed tensor H x W, not the Mel dimensions.
    d.line([(8.395,5.11),(8.395,4.79),(.98,4.79)])
    d.arrow((.98,4.79),(.98,3.77))
    d.arrow((4.17,4.79),(4.17,3.95))
    d.arrow((8.395,4.79),(8.395,4.12))
    d.text(5.02,4.95,"Observed noisy pyramid supplies the start and stage transitions",7)

    d.box(.2,3.1,1.56,.67,"Stage 1: coarse\n8 × 18\n8 Euler steps",size=7.5)
    d.box(3.32,2.92,1.7,1.03,"Stage 2: middle\n16 × 36\n8 Euler steps",size=7.5)
    d.box(7.50,2.75,1.8,1.37,"Stage 3: fine\n32 × 72\n8 Euler steps",size=7.5)
    d.arrow((1.76,3.435),(3.32,3.435))
    d.text(2.54,3.94,"Estimate clean\nUpsample + mix",7)
    d.arrow((5.02,3.435),(7.50,3.435))
    d.text(6.26,3.94,"Estimate clean\nUpsample + mix",7)
    d.text(4.16,2.61,"One shared pretrained PF transformer across all three stages",8,weight="bold")
    d.text(4.16,2.33,'Fixed prompt: “machinery audio”; text encoder frozen',7.5)
    d.arrow((8.40,2.75),(8.40,2.05))
    d.box(7.08,1.48,2.64,.57,"Pixel shuffle + crop\nClean log-Mel: 128 × 259",True,7.5)

    d.box(.20,1.48,6.20,.57,
          "Retained backbone: input projection → 8 joint-attention blocks\n"
          "→ 16 single-stream blocks → output projection",size=7.5)
    d.line([(.15,1.19),(9.85,1.19)])
    d.text(.2,.99,"(b) Changes relative to video PF",9,"bold",ha="left")
    d.text(.2,.72,"ADDED / CHANGED: waveform → log-Mel → direct packing; paired noisy-to-clean flow.",7.4,ha="left")
    d.text(.2,.47,"NOT USED: video VAE encoder/decoder; multi-frame autoregressive history; Gaussian restart/renoising.",7.1,ha="left")
    d.text(.2,.22,"RETAINED: shared transformer, spatial pyramid, scheduler structure. One temporal slice (T = 1).",7.2,ha="left")
    d.save("02_pyramidal_flow","adapted_pyramidal_flow")


def flowse():
    d = Diagram(7.15)
    d.heading("(a) Adapted FlowSE: velocity-network architecture",6.91)
    d.box(.15,5.98,2.05,.58,"Current flow state Z(t)\n259 frames × 128 bands",True,7.5)
    d.box(2.60,5.98,2.07,.58,"Noisy condition Y\n259 frames × 128 bands",True,7.5)
    d.box(5.08,5.98,2.44,.58,"Null token → text embedding\n4 ConvNeXt V2 blocks",True,7.2)
    d.box(7.94,5.98,1.91,.58,"Flow time t\nTime embedding",size=7.5)
    d.line([(1.175,5.98),(1.175,5.70),(6.30,5.70),(6.30,5.98)])
    d.line([(3.635,5.98),(3.635,5.70)])
    d.arrow((3.635,5.70),(3.635,5.43))
    d.box(1.92,4.83,3.43,.60,"Concatenate → linear projection\nConvolutional position embedding",size=7.5)
    d.arrow((3.635,4.83),(3.635,4.49))
    d.box(1.92,3.79,3.43,.70,"22 DiT blocks\nWidth 1,024; 16 attention heads",size=8)
    d.line([(8.895,5.98),(8.895,4.14)])
    d.arrow((8.895,4.14),(5.35,4.14))
    d.text(7.10,4.36,"Time modulation",7.5)
    d.arrow((3.635,3.79),(3.635,3.49))
    d.box(1.92,2.89,3.43,.60,"Adaptive output normalization\nLinear projection → 128-band velocity",True,7.5)
    d.text(7.50,3.27,"Random initialization\nNo speech checkpoint\nNo transcript content",8)

    d.line([(.15,2.62),(9.85,2.62)])
    d.heading("(b) Inference: noisy Mel is the condition, not the initial state",2.39)
    d.box(.20,1.47,1.95,.58,"Gaussian initial state\nZ(0) ~ N(0, I)",size=7.5)
    d.box(2.73,1.47,3.40,.58,"Conditional velocity network + Euler\n24 updates; noisy Y fixed throughout",size=7.4)
    d.box(6.71,1.47,3.07,.58,"Predicted clean log-Mel\nDirect input to CNN–TCN",True,7.5)
    d.arrow((2.15,1.76),(2.73,1.76))
    d.arrow((6.13,1.76),(6.71,1.76))
    d.text(.20,1.10,"Training: Z(t) = (1 − t)ε + tX; target velocity = X − ε; X is the paired clean target.",7.5,ha="left")
    d.line([(.15,.87),(9.85,.87)])
    d.text(.20,.65,"CHANGED: 24 kHz / 100 bands → 44.1 kHz / 128 bands; shared normalized machinery frontend.",7.3,ha="left")
    d.text(.20,.40,"NOT USED: speech transcripts, released speech weights, vocoder, waveform output, classifier-free guidance.",7.0,ha="left")
    d.text(.20,.15,"RETAINED: conditional Gaussian-to-clean flow, text-embedding module (null input), DiT and ODE structure.",7.0,ha="left")
    d.save("03_flowse","adapted_flowse")


def cnn_tcn():
    d = Diagram(6.1)
    d.heading("(a) Adapted CNN–TCN: serial condition classifier",5.86)
    d.box(.15,4.75,1.92,.81,"Normalized log-Mel\n128 Mel channels\n259 time frames",True,7.1)
    widths=[(2.45,1.98),(4.81,1.98),(7.17,2.10)]
    labels=["Conv1d: 128 → 32\nReLU + MaxPool(2)\nOutput: 32 × 129",
            "Conv1d: 32 → 64\nReLU + MaxPool(2)\nOutput: 64 × 64",
            "Conv1d: 64 → 128\nReLU + MaxPool(2)\nOutput: 128 × 32"]
    for (x,w), label in zip(widths,labels): d.box(x,4.70,w,.91,label,size=7.4)
    for a,b in [(2.07,2.45),(4.43,4.81),(6.79,7.17)]: d.arrow((a,5.155),(b,5.155))
    d.text(5.67,4.42,"All CNN convolutions: kernel 3, stride 1, padding 1",7.5)

    # Snake from the CNN row into temporal blocks, then the prediction head.
    d.line([(9.27,5.155),(9.67,5.155),(9.67,3.55)])
    d.arrow((9.67,3.55),(8.91,3.55))
    d.box(6.64,3.09,2.27,.92,"Temporal block 1\n128 → 128; dilation 1\nOutput: 128 × 32",size=7.5)
    d.arrow((6.64,3.55),(5.95,3.55))
    d.box(3.68,3.09,2.27,.92,"Temporal block 2\n128 → 64; dilation 2\nOutput: 64 × 32",size=7.5)
    d.arrow((3.68,3.55),(3.03,3.55))
    d.box(.72,3.09,2.31,.92,"Global average pooling\n64 features\nLinear: 64 → 3",True,7.5)
    d.arrow((1.875,3.09),(1.875,2.66))
    d.text(1.875,2.48,"Good / Broken / Heavy load",7.5)

    d.line([(.15,2.15),(9.85,2.15)])
    d.heading("(b) Each temporal block",1.91)
    d.box(.20,.94,1.05,.50,"Input",size=7.5)
    d.box(1.68,.84,2.06,.70,"Causal Conv1d\nWeight norm\nReLU + dropout",size=7.5)
    d.box(4.20,.84,2.06,.70,"Causal Conv1d\nWeight norm\nReLU + dropout",size=7.5)
    d.box(6.85,.94,1.30,.50,"Add + ReLU",size=7.5)
    d.box(8.65,.94,1.10,.50,"Output",size=7.5)
    for a,b in [(1.25,1.68),(3.74,4.20),(6.26,6.85),(8.15,8.65)]: d.arrow((a,1.19),(b,1.19))
    d.line([(.73,.94),(.73,.55),(7.50,.55)])
    d.arrow((7.50,.55),(7.50,.94))
    d.text(4.0,.50,"Residual: identity or 1 × 1 projection; dropout = 0.5",7.2,va="top")
    d.text(.20,.10,"ADAPTED: log-Mel replaces CEEMDAN/IMF inputs; 3-class head. Residual/padding details are local choices.",7,ha="left")
    d.save("04_cnn_tcn","adapted_cnn_tcn")


def main():
    runpy.run_path(str(ROOT/"01_end_to_end"/"generate_pipeline.py"),run_name="__main__")
    pf()
    flowse()
    cnn_tcn()


if __name__ == "__main__":
    main()
