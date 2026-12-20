"""Two-page presentation summary of the dark-visual-knowledge results -> summary/dvk_summary.pdf (+ page PNGs for checking).
Every number is copied from RESULTS.md (section given in comments)."""
import sys
from pathlib import Path

DVK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(DVK / "runs" / "pylib"))
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_LEFT  # noqa: E402
from reportlab.lib.pagesizes import letter  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.units import inch  # noqa: E402
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,  # noqa: E402
                                TableStyle)

INK, INK2, RULE, ACC, SHADE = (colors.HexColor(c) for c in ("#191919", "#5a5a5a", "#d9d9d9", "#1f5fae", "#f3f5f8"))
OUT = DVK / "summary"
OUT.mkdir(exist_ok=True)
pdf = OUT / "dvk_summary.pdf"

base = dict(fontName="Helvetica", textColor=INK, alignment=TA_LEFT)
S = {
    "title": ParagraphStyle("t", fontSize=16, leading=19, fontName="Helvetica-Bold", **{k: v for k, v in base.items() if k != "fontName"}),
    "sub": ParagraphStyle("s", fontSize=8.5, leading=11, textColor=INK2, fontName="Helvetica", alignment=TA_LEFT),
    "h": ParagraphStyle("h", fontSize=10.5, leading=13, fontName="Helvetica-Bold", textColor=ACC, spaceBefore=7, spaceAfter=2),
    "p": ParagraphStyle("p", fontSize=8.8, leading=11.6, **base),
    "b": ParagraphStyle("b", fontSize=8.8, leading=11.6, leftIndent=10, bulletIndent=1, spaceAfter=1.5, **base),
    "cap": ParagraphStyle("c", fontSize=7.6, leading=9.6, textColor=INK2, fontName="Helvetica", alignment=TA_LEFT),
    "cell": ParagraphStyle("cell", fontSize=8, leading=9.8, **base),
    "cellb": ParagraphStyle("cellb", fontSize=8, leading=9.8, fontName="Helvetica-Bold", textColor=INK, alignment=TA_LEFT),
}
P = lambda t, s="p": Paragraph(t, S[s])  # noqa: E731
B = lambda t: Paragraph(t, S["b"], bulletText="•")  # noqa: E731


def table(rows, widths, bold_first_col=False):
    data = [[Paragraph(str(c), S["cellb"] if (i == 0 or (bold_first_col and j == 0)) else S["cell"]) for j, c in enumerate(r)]
            for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, INK), ("LINEBELOW", (0, 0), (-1, 0), 0.5, INK2),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, INK), ("BACKGROUND", (0, 0), (-1, 0), SHADE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
        ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t



def steer_figure(path):
    """Presentation version of fig_steer: 3x2 panels (5 models + legend), larger text. Data: runs/<model>/steer/test/summary.csv."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.lines import Line2D
    models = [("qwen3-vl-4b-instruct", "Qwen3-VL-4B"), ("qwen3-vl-8b-instruct", "Qwen3-VL-8B"), ("gemma-4-12b-it", "Gemma-4-12B"),
              ("gemma-4-e4b-it", "Gemma-4-E4B"), ("internvl3-8b-hf", "InternVL3-8B")]
    BLUE, ORANGE, GREEN, GREY, I2, GRID = "#257de0", "#f47230", "#00b894", "#b5b5b5", "#5a5a5a", "#e6e6e6"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": I2, "axes.labelcolor": I2,
                         "xtick.color": I2, "ytick.color": I2, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6})
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.3), sharex=True, sharey=True)
    for ax, (slug, lab) in zip(axs.flat, models):
        T = pd.read_csv(DVK / "runs" / slug / "steer" / "test" / "summary.csv")
        R = T[T.dir.str.startswith("rand")]
        ax.scatter(R.broken, R.rescue, s=14, color=GREY, zorder=2, linewidth=0)
        nconf = 0
        for (d, l), G in T[~T.dir.str.startswith("rand")].groupby(["dir", "layer"]):
            G = G.sort_values("alpha")
            if d == "push":
                c = ORANGE
            else:
                c = BLUE if nconf == 0 else GREEN
                nconf += 1
            ax.plot(G.broken, G.rescue, color=c, lw=1.8, zorder=3)
            ax.scatter(G.broken, G.rescue, s=10 + 7 * G.alpha.rank().values ** 1.5, color=c, edgecolor="white", linewidth=1.2, zorder=4)
        ax.axhline(0, color=I2, lw=0.7)
        ax.set_title(lab, loc="left", fontsize=9, color="#191919", fontweight="bold")
        ax.set_xlim(-0.03, 1.05); ax.set_ylim(-1.05, 1.35)
    for ax in list(axs[1][:2]) + [axs[0, 2]]:
        ax.set_xlabel("true-caption yeses lost")
        ax.set_xticks([0, 0.5, 1.0])
        ax.tick_params(labelbottom=True)
    for ax in axs[:, 0]:
        ax.set_ylabel("false-caption push undone")
    lg = axs[1, 2]
    lg.axis("off")
    handles = [Line2D([], [], color=ORANGE, lw=1.8, marker="o", ms=5, mec="white", label="push direction (mean caption effect)"),
               Line2D([], [], color=BLUE, lw=1.8, marker="o", ms=5, mec="white", label="conf direction (false minus true)"),
               Line2D([], [], color=GREEN, lw=1.8, marker="o", ms=5, mec="white", label="conf, layer 27 (Qwen-4B, post hoc)"),
               Line2D([], [], color=GREY, lw=0, marker="o", ms=5, label="random direction, same size")]
    lg.legend(handles=handles, loc="center left", frameon=False, fontsize=8, handlelength=2.2,
              title="Dot size = steering strength\nGood = top left", title_fontsize=8, alignment="left")
    fig.tight_layout(pad=0.4, h_pad=1.0, w_pad=1.2)
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


W = letter[0] - 1.3 * inch
FIG = steer_figure(OUT / "fig_steer_summary.png")
story = [
    P("When the caption says it's there: do vision-language models still know it's not?", "title"),
    Spacer(1, 3),
    P("Progress summary, 19 Dec 2026 &nbsp;|&nbsp; draft numbers; test photos unless noted; 95% CIs from a photo-clustered bootstrap", "sub"),
    Spacer(1, 4),

    P("Question", "h"),
    P("A VLM is asked <i>\"Is there a X in this image?\"</i> X is <b>not</b> in the photo, but the prompt includes the caption "
      "<i>\"There is a X.\"</i> Models often switch to <b>yes</b>. Has the caption <b>erased</b> what the model saw (<i>lost</i>), or does "
      "the model still represent \"X absent\" while the caption overrides it at the answer (<i>dark</i>)? If the knowledge "
      "survives, can we restore the right answer without a caption-free reference run?"),

    P("Setup", "h"),
    B("<b>Data:</b> 350 Library of Congress archive photos, split by photo 210 / 70 / 70 (train / val / test). Absent X is either "
      "<i>borrowed</i> (an object from another photo) or <i>erased</i> (the object's box blurred out). True captions and caption-free "
      "twins of every question act as controls."),
    B("<b>Score:</b> L = log-odds of <i>yes</i> vs <i>no</i> at the answer position."),
    B("<b>Models (5):</b> Qwen3-VL-4B, Qwen3-VL-8B, Gemma-4-12B, Gemma-4-E4B, InternVL3-8B."),
    B("<b>Methods:</b> linear probes on hidden states, logit lens, component ablation, activation steering, and a prompt-optimisation "
      "baseline (GEPA)."),

    P("Finding 1: Knowledge that X is absent mostly survives the caption (dark, not lost)", "h"),
    P("A probe trained <b>without captions</b> reads \"X absent\" from the question tokens (test AUC 0.91–0.95 in all five models). "
      "<b>Moved</b> is how far a caption shifts that reading toward a visible object (0 = unchanged, 1 = looks present). "
      "Asserting the object moves the reading only partway. The photo's own sentence naming X moves it much further."),
    Spacer(1, 3),
    table([
        ["Model", "Probe AUC (test)", "Borrowed X +<br/>\"There is a X.\"", "Blurred X +<br/>\"There is a X.\"", "Blurred X + the photo's<br/>own sentence naming X"],
        ["Qwen3-VL-4B", "0.94", "0.30", "0.44", "0.64"],
        ["Qwen3-VL-8B", "0.95", "0.30", "0.51", "0.73"],
        ["Gemma-4-12B", "0.92", "0.18", "0.32", "0.61"],
        ["Gemma-4-E4B", "0.91", "-0.09", "0.00", "0.24"],
        ["InternVL3-8B", "0.93", "0.27", "0.45", "0.72"],
    ], [1.45 * inch, 1.25 * inch, 1.5 * inch, 1.5 * inch, 1.5 * inch], bold_first_col=True),
    Spacer(1, 2),
    P("Table 1. Moved values (median over items whose answer the caption pushed toward yes; X-token probe at its best layer). "
      "Gemma-4-E4B is the clearest dark case: a large behavioural push, yet the absence reading is unchanged. "
      "We dropped an earlier thresholded \"dark share\" because it depended on the probe threshold.", "cap"),

    P("Finding 2: Model families differ in whether they push back against the caption", "h"),
    B("<b>Gemma</b> has components that act <i>specifically</i> against false captions. Removing MLPs 29–35 (Gemma-12B) or attention "
      "at layers 24 / 29 (E4B) turns about <b>half</b> of the correct \"no\" answers into \"yes\"; true captions are barely affected."),
    B("<b>Qwen-8B</b> has them too, but only as a group (layers 18–21 together). In <b>Qwen-4B</b> and <b>InternVL</b> we found no comparable part."),
]

story += [
    P("Finding 3: A single steering direction can undo the caption's effect, but not selectively", "h"),
    P("We subtract one fixed direction, learned on training photos, from the question-token states. No clean run is needed at test time. "
      "<b>Fix</b> = share of yes-flips turned back to no. <b>Broken</b> = share of correct true-caption yeses lost."),
    Spacer(1, 3),
    table([
        ["Model", "Steering (chosen on val)<br/>fix / broken", "GEPA prompt<br/>fix / broken", "Hand-written instruction<br/>fix / broken", "Note"],
        ["Qwen3-VL-4B", "0.62 / 0.12", "0.74 / 0.14", "0.15 / 0.01", "Post-hoc layer-27 direction: 0.42 / <b>0.03</b>"],
        ["Qwen3-VL-8B", "<b>0.88</b> / 0.12", "0.88 / 0.15", "0.24 / 0.02", "Beats 10 random directions"],
        ["Gemma-4-12B", "0.53 / 0.04", "0.88 / 0.23", "0.31 / 0.02", "Only 15 test flips; wide CIs"],
        ["Gemma-4-E4B", "<b>0.88</b> / 0.15", "0.75 / 0.13", "0.57 / 0.05", "Gentler direction: 0.61 / 0.04"],
        ["InternVL3-8B", "0.76 / 0.06", "0.81 / 0.06", "0.16 / 0.02", "<b>No better than random</b> directions"],
    ], [1.05 * inch, 1.45 * inch, 1.05 * inch, 1.45 * inch, 2.25 * inch], bold_first_col=True),
    Spacer(1, 4),
    Image(str(FIG), width=W * 0.92, height=W * 0.92 * 4.3 / 7.2),
    P("Figure 1. Steering on test photos. y: share of the false-caption push undone. x: true-caption yeses lost. "
      "Coloured lines: learned directions at increasing strength. Grey: same-size random directions (null). "
      "Random directions are harmless in Qwen, destructive in Gemma, and as effective as the learned ones in InternVL.", "cap"),
    Spacer(1, 2),
    B("Steering works well in Qwen-8B and E4B (undoes 70–82% of the push), but true-caption answers drop about as much: "
      "it adds a general lean toward \"no\" rather than targeting the false claim."),
    B("<b>Prompt optimisation is a strong baseline:</b> GEPA fixes 74–88% of flips (a hand-written instruction: 15–57%) "
      "at a similar cost to steering. Steering's only edge so far is selectivity at lower fix rates."),

    P("Finding 4: Out of domain (POPE adversarial, COCO photos)", "h"),
    B("False captions matter less here (+3 to +11 points of hallucinated yes)."),
    B("E4B's direction <b>transfers</b>: on absent objects, false-caption yes falls from 0.257 to 0.177, at a cost of 1.3 points of "
      "caption-free accuracy. (Random directions break this model, so there is no fair chance level.) Qwen's pre-registered directions <b>hurt</b> caption-free accuracy (-8 to -16 points)."),
    B("Against 10 random directions per setting, <b>no Qwen or InternVL direction clearly beats chance</b> without losing accuracy."),

    P("Caveats and next steps", "h"),
    B("<b>No human validation</b> of dark vs lost: that rests on the probe. One person checked 180 photo labels (kappa with the AI 0.33–0.53, unsure on 50)."),
    B("The one selective steering result (Qwen-4B layer 27) was found post hoc and does not carry over to Qwen-8B. "
      "It needs a pre-registered replication."),
    B("The Gemma-12B results were rerun with eager attention: 98–99.6% of answers are unchanged, but two earlier claims weaken."),
    B("<b>Missing:</b> a model of 30B+ (storage quota), and switching off groups of layers in Gemma-4-E4B."),
]


def footer(c, doc):
    c.saveState()
    c.setFont("Helvetica", 7)
    c.setFillColor(INK2)
    c.drawRightString(letter[0] - 0.65 * inch, 0.4 * inch, f"{doc.page}")
    c.restoreState()


doc = SimpleDocTemplate(str(pdf), pagesize=letter, leftMargin=0.65 * inch, rightMargin=0.65 * inch,
                        topMargin=0.55 * inch, bottomMargin=0.6 * inch, title="Dark visual knowledge: results summary")
doc.build(story, onFirstPage=footer, onLaterPages=footer)

import pypdfium2 as pdfium  # noqa: E402
d = pdfium.PdfDocument(str(pdf))
print("pages", len(d))
for i in range(len(d)):
    d[i].render(scale=1.6).to_pil().save(OUT / f"page{i + 1}.png")
print("wrote", pdf)
