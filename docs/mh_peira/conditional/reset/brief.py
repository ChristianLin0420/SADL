"""Rebuild the standalone review with reportlab 4 and mechanism.png."""

from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.platypus import Paragraph
from reportlab.lib.styles import ParagraphStyle

D = Path(__file__).resolve().parent
c = Canvas(str(D / "brief.pdf"), pagesize=(612, 792))
title = "Breaking Incumbent Lock-in in Latent World Models through Conditional Predictive Alignment"
c.setTitle(title)
navy = "#142D46"
teal = "#00746C"
gray = "#425B6D"
light = "#E9F5F2"
rust = "#B64120"


def txt(x, y, s, n=11, font="Helvetica", color=navy):
    c.setFillColor(HexColor(color))
    c.setFont(font, n)
    c.drawString(x, y, s)


def block(y, body, n=11.4, w=513, x=49, color=navy):
    p = Paragraph(
        body,
        ParagraphStyle(
            "text",
            fontName="Helvetica",
            fontSize=n,
            leading=1.36 * n,
            textColor=HexColor(color),
        ),
    )
    _, h = p.wrap(w, 792)
    p.drawOn(c, x, y - h)
    return y - h


def rule(y):
    c.setStrokeColor(HexColor("#C4D6DB"))
    c.setLineWidth(0.6)
    c.line(49, y, 563, y)


def page(number, label):
    txt(49, 747, "CPA     /     RESEARCH RESET", 10, "Helvetica-Bold", teal)
    txt(390, 747, label, 10, "Helvetica-Bold", gray)
    rule(733)
    rule(52)
    txt(
        49,
        34,
        "Proposal for review     /     Visual experiments pending",
        9,
        "Helvetica",
        gray,
    )
    txt(527, 34, f"0{number} / 04", 9, "Helvetica-Bold", teal)


def heading(y, s):
    txt(49, y, s, 16, "Helvetica-Bold")


def box(y, body):
    c.setFillColor(HexColor(light))
    c.rect(49, y - 68, 514, 68, stroke=0, fill=1)
    assert block(y - 11, body, 11.1, 483, 64) > y - 66


def links(y, ls):
    x = 49
    for name, url in ls:
        txt(x, y, name, 9, "Helvetica-Bold", teal)
        w = c.stringWidth(name, "Helvetica-Bold", 9)
        c.linkURL("https://arxiv.org/abs/" + url, (x, y - 3, x + w, y + 10), relative=0)
        x += w + 16
    assert x < 584


page(1, "01     /     RESEARCH QUESTION")
for j, s in enumerate(
    [
        "Breaking Incumbent Lock-in in Latent",
        "World Models through Conditional",
        "Predictive Alignment",
    ]
):
    txt(48, 692 - 32 * j, s, 28, "Times-Bold")
box(
    602,
    "<b>Proposal.</b> Change how the shared encoder learns from both ends of a transition. Keep the downstream system fixed. Fund a bounded PushT test before a full benchmark campaign.",
)
heading(501, "Why start over?")
block(
    482,
    "A world model can predict its own representation well while ignoring a factor needed for control. The strongest synthetic donors recovered equally under single- and multi-horizon PEIRA. Later PushT experiments exposed weaknesses in the controller, but correcting the predicted future never established that the encoder had regained missing information.",
)
heading(387, "Three observations the new method must explain")
for y, name, s in [
    (
        363,
        "01    Previous advantage",
        "In the selected synthetic cohort, H1 and MH each recovered 68 of 68 donors. The synthetic result did not establish a benefit from adding horizons.",
    ),
    (
        285,
        "02    Performance",
        "On the corrected eight-plan PushT panel, paired CPA scored 86.33% native and 38.74% on matched poses. Centered MSE reached 86.98% and 40.17%.",
    ),
    (
        207,
        "03    Mechanism",
        "Some PushT runs lost pusher access. In the earlier Cube cohort, none of twelve baseline seeds had established sustained height access before the deficit. Recovery and acquisition need distinct evidence.",
    ),
]:
    txt(49, y, name, 11.8, "Helvetica-Bold", teal)
    block(y - 8, s, 11.1)
block(
    111,
    "<b>Evidence trail</b> &nbsp; The accompanying report links the original donor, visual, Cube and corrected repair studies. The old eight-plan panel is separate from closed-loop benchmark success.",
    9.8,
    color=gray,
)
c.showPage()
page(2, "02     /     THEORY AND LIMITS")
txt(49, 690, "Why a useful factor may stay out", 26, "Times-Bold")
block(
    667,
    "If the encoder drops the object in the present and in the future, each omission weakens the incentive to repair the other. During training, expose a fixed, wider visual reference at one end of each alignment term. The native controller keeps its usual code at inference.",
)
c.drawImage(str(D / "mechanism.png"), 39, 373, 534, 211)
heading(351, "A falsifiable result at a fixed optimum")
block(
    331,
    "For a common diagonal linear response model, let p denote object share, D the squared difference between two response profiles and G the object strength advantage. Maximizing the tied objective incurs an extra D p(1-p) penalty. Opening one side removes that penalty while retaining the same best coordinate endpoint.",
)
block(
    250,
    "Here D = 1 and G = 0.28. The inferior mode loses local stability above a mixing fraction of 0.72. The sign of the curvature can be checked before training. The number 0.72 is specific to this example. It is not a recommended neural loss weight.",
)
box(
    174,
    "<b>Adverse case.</b> When predictive effects travel between different axes, the proposed objective can keep only one end of the relationship. A verified rank-one example captures 0.01 joint energy with 0.25 available. Measure this loss on held-out transitions.",
)
links(
    77,
    [
        ("Slow SVReg", "2611.35007"),
        ("Predictive Closure", "2610.27364"),
        ("Spectral JEPA", "2606.27014"),
        ("Bilinear World Models", "2609.36305"),
    ],
)
c.showPage()
page(3, "03     /     DECISIVE EXPERIMENT")
txt(49, 690, "Does the failure occur in PushT?", 26, "Times-Bold")
block(
    664,
    "A new diagnostic examined 76,800 recorded action prefixes from 1,024 training roots per domain. It used physical coordinates, 16 overlapping pusher and block comparisons, and a rank-one proxy. No test or certification episodes were used.",
)
for i, row in enumerate(
    [
        ("Moment channels", "Multiple peaks", "Weaker arm peak", "Object best"),
        ("Temporal + action", "0 / 16", "0 / 16", "16 / 16"),
        ("Temporal only", "0 / 16", "0 / 16", "16 / 16"),
        ("Action only", "8 / 16", "1 / 16", "2 / 16"),
    ]
):
    y = 585 - i * 26
    for x, s in zip([49, 229, 345, 484], row):
        txt(
            x,
            y,
            s,
            10.4,
            "Helvetica-Bold" if i == 0 else "Helvetica",
            teal if i == 0 else navy,
        )
    rule(y - 7)
block(
    483,
    "<b>Warning.</b> The one action-only case changed across halves. This scan weakens a simple arm-dominance story. It does not measure the actual visual network loss surface.",
    11,
    color=rust,
)
heading(414, "A finite test of path dependence")
for y, label, s in [
    (
        388,
        "A    Ordinary training",
        "Three matched seeds and four arms give 12 full runs. Compare the unchanged host, both endpoints compressed, one side open, and a plain forward reference. Measure actual Direct and actor-disabled CEM success.",
    ),
    (
        300,
        "B    Same data in reversed order",
        "Reverse two early training blocks, then hold the remaining 80% identical. Fork the entire optimizer state at the common boundary. Capture acquisition, selective loss, spontaneous recovery and recovery after intervention.",
    ),
    (
        212,
        "C    Verify use",
        "Manipulate object pose at fixed robot state and history. Execute identical commands. Trace what changes in the representation, predicted future, chosen action and physical outcome. Compare both bodies and report all failed cases.",
    ),
]:
    txt(49, y, label, 12, "Helvetica-Bold", teal)
    block(y - 9, s, 11)
block(
    115,
    "<b>Maximum first decision cost</b> &nbsp; 32.4 one-epoch training equivalents plus calibration and evaluation. Benchmark throughput before quoting elapsed time. No jobs were launched for this review.",
    10.2,
    color=gray,
)
c.showPage()
page(4, "04     /     PERFORMANCE CLAIM")
txt(49, 690, "What would earn a strong claim?", 26, "Times-Bold")
block(
    663,
    "The four primary papers answer different questions. Their reported numbers provide context. A credible performance claim needs the strongest eligible system under the same evaluator, information, training and search budget.",
)
for y, name, body in [
    (
        583,
        "LeWM",
        "Reports 96% PushT and 74% Cube under its ten-epoch planning protocol. Use the original CEM settings for replication and a fixed budget for paired comparisons.",
    ),
    (
        511,
        "SADL",
        "Measure encoder supply and projector demand. Use its full loss and match attention backends. Macro gains can hide manipulation regressions.",
    ),
    (
        439,
        "PEIRA",
        "Its two-view spectral stability theorem does not prove recovery in a shared visual world model. Run an explicitly labeled temporal adaptation.",
    ),
    (
        367,
        "INTACT",
        "One-epoch Direct reports 87.44% PushT and 100% Cube. Separate Direct, Guarded and actor-disabled CEM. Measure preservation at ceiling and strict Cube separately.",
    ),
]:
    txt(49, y, name, 12, "Helvetica-Bold", teal)
    block(y + 2, body, 10.8, 416, 145)
heading(291, "One expansion decision")
block(
    271,
    "Require a reproducible deficit in at least two of three seeds, better recovery than matched continued training, retained incumbent access, and a native gain of at least two percentage points on one controller with at most one point lost on the other. Require an advantage over simple extra-target training.",
)
box(
    179,
    "<b>Confirmation.</b> Use fresh paired training seeds, independent episodes and simultaneous uncertainty estimates. A within-host gain supports that contrast. A benchmark record requires beating the strongest comparable result under the declared budget.",
)
links(
    77,
    [
        ("LeWM", "2603.19312v3"),
        ("SADL", "2611.21596v2"),
        ("PEIRA", "2605.17671v3"),
        ("INTACT", "2607.26056v2"),
        ("Fork-JEPA", "2611.28350"),
        ("Fast-LeWM", "2606.26217"),
    ],
)
c.showPage()
c.save()
