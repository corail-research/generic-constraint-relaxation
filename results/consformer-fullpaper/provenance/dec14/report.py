"""Typeset the checked result map. Use ReportLab with Arial and Georgia or DejaVu."""

from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from pathlib import Path
from map_pdf import HERE, PRIOR, FRESH, GH, SHA, NAMES, csv_rows

W, H = 620, 844
L, R = 40, 580
ink = "#102F44"
accent = "#006D67"
muted = "#466074"
orange = "#984414"
tint = "#E9F5F2"
blue = "#EDF2F6"
pale = "#F6F8FA"
line = "#CBDAE1"
white = "#FFFFFF"
for face, apple, linux in [
    ("A", "Arial", "DejaVuSans"),
    ("B", "Arial Bold", "DejaVuSans-Bold"),
    ("G", "Georgia", "DejaVuSerif"),
]:
    file = Path("/System/Library/Fonts/Supplemental") / (apple + ".ttf")
    if not file.exists():
        file = Path("/usr/share/fonts/truetype/dejavu") / (linux + ".ttf")
    pdfmetrics.registerFont(TTFont(face, str(file)))
c = Canvas(str(HERE / "protocol-map.pdf"), pagesize=(W, H), invariant=1)
c.setTitle("ConsFormer | Protocol map for the December 14 manuscript")
c.setAuthor("ConsFormer reproducibility audit")
rows = csv_rows(HERE / "results.csv")
checks = csv_rows(HERE / "controls.csv")
assert len(rows) == 102 and len(checks) == 20


def txt(x, y, s, size=10, face="A", color=ink, right=False, limit=None):
    s = str(s)
    length = pdfmetrics.stringWidth(s, face, size)
    if limit and length > limit:
        size *= limit / length
        assert size >= 8.15, (s, size)
    c.setFillColor(HexColor(color))
    c.setFont(face, size)
    (c.drawRightString if right else c.drawString)(x, H - y, s)


def box(x, y, w, h, col):
    c.setFillColor(HexColor(col))
    c.rect(x, H - y - h, w, h, fill=1, stroke=0)


def para(y, s, size=11, leading=15, color=ink, face="A", x=L, width=540):
    lines = simpleSplit(s, face, size, width)
    for t in lines:
        txt(x, y, t, size, face, color)
        y += leading
    return y


def start(n, kicker, title, sub):
    c.bookmarkPage(str(n))
    c.addOutlineEntry(title, str(n))
    box(L, 29, 15, 4, accent)
    txt(62, 34, "CONSFORMER    /    PROTOCOL AUDIT", 9, "B", accent)
    txt(R, 34, kicker, 9, "B", muted, True)
    txt(L, 80, title, 27, "G", ink, limit=540)
    y = para(108, sub, 11.4, 15.8, muted)
    box(L, 798, 540, 0.7, line)
    txt(L, 817, "Generic_CSP_Transformer_Majeed_CPAIOR27.pdf    /    14 December 2026", 8.8, "A", muted)
    txt(R, 817, f"{n}    /    5", 9, "B", accent, True)
    return y + 9


def finish(y):
    print("Bottom", y)
    assert y < 796
    c.showPage()


def note(y, title, s):
    txt(L, y, title, 13.1, "B", ink)
    return para(y + 19, s, 10.65, 14.2, muted) + 12


def link(y, label, url):
    txt(L, y, label, 10.3, "B", accent, limit=540)
    c.linkURL(url, (L, H - y - 4, R, H - y + 12), relative=0, thickness=0)
    return y + 18


def table(y, head, body, widths, align=(), green=(), amber=(), rh=23, fs=10):
    assert sum(widths) == 540
    for i, row in enumerate([head] + body):
        assert len(row) == len(head)
        color = (
            ink
            if not i
            else tint
            if i in green
            else "#FBF0E7"
            if i in amber
            else pale
            if i % 2 == 0
            else white
        )
        box(L, y, 540, rh, color)
        x = L
        for j, (s, w) in enumerate(zip(row, widths)):
            right = j in align
            col = (
                white
                if i == 0
                else accent
                if i in green and j == 0
                else orange
                if i in amber and j == 0
                else ink
            )
            txt(
                x + w - 7 if right else x + 7,
                y + rh * 0.5 + 3.3,
                s,
                fs if i else 9.2,
                "B" if not i or not j else "A",
                col,
                right,
                limit=w - 14,
            )
            x += w
        y += rh
    box(L, y, 540, 0.6, line)
    return y + 23


def score(r, field="pdf"):
    if field == "pdf":
        a, b = r["pdf_pct"], r["pdf_sd"]
        if not a:
            return "—"
        if r["printing"] == "SD placeholder":
            b = "…"
    else:
        a, b = r["earlier_mean"], r["earlier_sample_sd"]
        if not a:
            return "—"
    return a + (" ± " + b if b else "")


def method(r):
    return NAMES[r["method"]] + (" NLL" if r["objective"] == "nll" else "")


def cell(i, j):
    return rows[6 * i + j]


y = start(
    1,
    "SOURCE REVIEW    /    TABLES 3 AND 4",
    "Which protocol produced each result?",
    "The PDF gives a protocol for each benchmark. The available records cannot establish one common protocol for all 89 scores. The strongest evidence is the graph-coloring NLL series.",
)
y = table(
    y,
    ["Evidence for neural results", "Cells", "Where the numbers appear"],
    [
        ["Mean and SD agree", "14", "12 graph NLL cells, Original ID and Gödel OOD on Sudoku"],
        ["Mean agrees, SD missing", "2", "Łukasiewicz and Gödel NLL on hard Sudoku"],
        ["Earlier results differ", "5", "The other five hard Sudoku methods"],
        ["No comparable early runs", "51", "7 Sudoku ID, 20 standard graph and 24 additional CSP cells"],
    ],
    [157, 49, 334],
    (1,),
    green=(1, 2),
    amber=(3,),
    rh=27,
)
y = note(
    y,
    "The critical difference is the five-color training budget",
    "The six five-color NLL scores match a campaign that trained three layers for 3,000 epochs. Appendix A specifies four layers for 5,000 epochs. The archive uses fixed iteration limits on H100 GPUs. The paper describes ten seconds per graph on an A100. A match in the numbers cannot resolve these differences.",
)
y = note(
    y,
    "How to read the evidence",
    "Each result was matched by task, size, method, objective and split. The comparison uses the mean and sample SD of the five unrounded solve rates, then rounds to two decimals. The PDF lists no run IDs or checkpoint hashes. Matching values identify candidate runs. No cell is assigned to a job solely because a number agrees.",
)
y = note(
    y,
    "What the manuscript specifies on pages 12–13",
    "The neural solver starts from random domain values, trains with AdamW and scores the fraction of instances solved within budget. The paper reports five training seeds per setting on an A100-SXM4-40GB. It names neither the seeds nor a checkpoint rule. The 17 CP-SAT reference scores use a separate solver protocol.",
)
y = note(
    y,
    "What the records establish",
    "The December 9 Sudoku and December 10 NLL releases use seeds 1479–1483. Their job records and the December 11 export agree. The December 13–14 reproduction used a separate implementation of the training loop. Its scores are kept in distinct columns of results.csv, including when they happen to agree with this PDF.",
)
y = note(
    y,
    "What would establish a shared protocol",
    "The unresolved rows need the original run identifiers, data split, initialization setting, checkpoint rule and scoring budget. For graph coloring, the standard and NLL results must use matched depth and training duration before their difference can be attributed to the loss.",
)
y = note(
    y,
    "Guide to the map",
    "Pages 2–4 cover every numeric cell and the unreported positions. Page 5 covers the claim about 20 constraint types. ID means in distribution, OOD means out of distribution and NLL means negative log-likelihood. All solve rates are percentages. Spreads are in percentage points.",
)
finish(y)

y = start(
    2,
    "PAPER PAGE 14    /    TABLE 3",
    "Sudoku",
    "The five archived Original evaluations match the ID score of 100 ± 0.00%. The same five checkpoints average 62.46% on RRN. The paper reports 62.76%.",
)
items = []
for i in range(9):
    a, b = cell(i, 0), cell(i, 1)
    items.append(
        [
            method(a),
            score(a),
            score(b),
            score(b, "earlier"),
            [
                "Reference",
                "Differs",
                "Differs",
                "Differs",
                "Differs",
                "Matches",
                "Differs",
                "Mean only",
                "Mean only",
            ][i],
        ]
    )
y = table(
    y,
    ["Method", "PDF ID", "PDF OOD", "Earlier OOD", "OOD evidence"],
    items,
    [128, 96, 107, 110, 99],
    (1, 2, 3),
    green=(6, 8, 9),
    rh=23.5,
)
y = note(
    y,
    "Appendix A, page 21",
    "SATNet supplies 9×9 training and ID puzzles with 31–42 clues. RRN supplies OOD puzzles with 17–34 clues. The Transformer uses seven layers, three heads, no masked relative positional encoding (RPE), 5,000 epochs, batch size 512, learning rate 0.0001, dropout 10%, update probability 0.5 and at most 2,000 test iterations.",
)
y = note(
    y,
    "Candidate runs for the eight OOD methods",
    "The December 9 campaign covered the five standard rows and Product NLL. The December 10 campaign covered all three NLL variants. The archived solver starts free cells with a soft probability distribution. It trains on 9,000 SATNet boards and selects the earliest minimum on 1,000 SATNet boards every ten epochs after ten refinements. It then evaluates 18,000 RRN boards. Both campaigns have identical Product NLL checkpoint hashes across all five seeds.",
)
y = note(
    y,
    "What remains unverified",
    "The Original evaluation files record 1,000 of 1,000 SATNet puzzles solved per seed. Those same boards were used for selection. The fork’s validation losses do not establish its seven ID rates. The PDF prints “100…” for Gödel NLL ID. The missing OOD spreads of 1.03 and 3.05 are estimates from the archived runs only. Many failed runs could produce the same zero.",
)
y = note(
    y,
    "A checkpoint rule matters for reproducing these scores",
    "The December 9 branch defaults to validation on RRN. The archived jobs overrode that default to keep RRN separate until selection. The PDF does not specify which split selected the original checkpoints.",
)
y = link(
    y,
    "December 9 Sudoku table and selection rule",
    GH + "c13b2b0e20ff2f902432d01b15e9cba2c765c11e/results/sudoku-rrn/README.md",
)
y = link(y, "Archived counts, selected epochs and checkpoint hashes", PRIOR + "existing_per_seed.csv")
finish(y)

y = start(
    3,
    "PAPER PAGE 14    /    TABLE 3",
    "Graph coloring",
    "Each highlighted row matches four archived means and four SDs. The other five neural rows have no corresponding standard-loss seed records in the earlier export.",
)
items = [[method(cell(i, 0))] + [score(cell(i, j)) for j in range(2, 6)] for i in range(9)]
y = table(
    y,
    ["PDF method", "5 colors ID", "5 colors OOD", "10 colors ID", "10 colors OOD"],
    items,
    [128, 103, 103, 103, 103],
    (1, 2, 3, 4),
    green=(7, 8, 9),
    rh=22.5,
)
y = table(
    y,
    ["Setting", "5 colors", "10 colors"],
    [
        ["ID and OOD sizes", "50 and 100 vertices", "100 and 200 vertices"],
        ["Appendix A", "4 layers, 5,000 epochs", "7 layers, 5,000 epochs"],
        ["Matched NLL runs", "3 layers, 3,000 epochs", "7 layers, 5,000 epochs"],
        ["Scoring in the archive", "2,300 steps", "1,450 steps"],
        ["PDF scoring", "10 seconds per graph", "10 seconds per graph"],
    ],
    [151, 195, 194],
    amber=(3,),
    rh=21.5,
)
y = note(
    y,
    "Protocol behind the matching export",
    "The three archived NLL variants use hard one-hot initialization, masked attention, three heads, AdamW, batch 512, learning rate 0.0001, dropout 10% and update probability 0.3. A fixed permutation with seed 64031 splits 9,000 graphs into 8,500 for training and 500 for selection. Every ten epochs the runner measures ten-step validation loss and keeps the earliest minimum. It scores both 1,200-graph splits with every graph in the denominator.",
)
y = note(
    y,
    "Standard rows and solver references",
    "The caption explains why Dedicated and Product agree. No independent runs are established for the two rows. The four CP-SAT means also appear in the November 29 table. The original code uses ten seconds per graph and counts unresolved and infeasible cases as unsolved. No repeat records substantiate the printed zero SDs.",
)
y = link(
    y,
    "Original graph CP-SAT script",
    GH + "f3a9a09f93127cec84e688b8a572641126bd6ff2/cpmpy/cpmpy/consformer/ortools-test.py",
)
finish(y)
y = start(
    4,
    "PAPER PAGE 15    /    TABLE 4",
    "Additional constraint problems",
    "The PDF states the settings below. I found no source run logs for its 24 neural percentages or 11 CP-SAT percentages. The December 8 draft reports a 100-trial pilot without separate scores for these methods.",
)
tasks = [
    "Social golfers 3-3-3",
    "Social golfers 3-3-3",
    "Magic sequence 4",
    "Magic sequence 7",
    "All-interval 3",
    "All-interval 4",
    "Nonogram 3×3",
    "Nonogram 4×4",
    "Nonogram 5×5",
    "Minesweeper 4×4",
    "Minesweeper 5×5",
    "Minesweeper 6×6",
]
items = []
for j, name in enumerate(tasks):
    cp, original, luka, prod = [rows[54 + i * 12 + j] for i in range(4)]
    items.append(
        [name, "Standard" if j == 1 else "NLL", score(luka), score(prod), score(cp), score(original)]
    )
y = table(
    y,
    ["PDF problem", "Loss", "Łukasiewicz", "Product", "CP-SAT", "Original"],
    items,
    [154, 79, 86, 75, 75, 71],
    (2, 3, 4, 5),
    rh=20.5,
)
y = note(
    y,
    "How the columns map to the losses",
    "The second Social golfers column disables NLL for both neural methods. The other eleven columns use NLL. A dash is an unreported value. There is one solver reference for Social golfers. The paper reports no Original ConsFormer results in this table and gives no per-seed SDs.",
)
y = note(
    y,
    "Appendix B, pages 21–22",
    "All five problems use four layers, three heads, one-dimensional absolute positions, learned RPE and update probability 0.5. Each test set has 500 trials and a cap of 2,000 iterations. Social golfers, Magic sequence and All-interval use 512 random assignments per epoch for up to 2,000 epochs. Each size fixes the CSP. Repeated attempts therefore measure search success on the same problem.",
)
y = note(
    y,
    "Grid generation and stopping",
    "Both grid tasks use 4,096 training grids and a limit of 4,000 epochs. Nonogram uses shading probability 0.5. Minesweeper uses mine probability 0.2 and reveals a hint with probability 0.6 on safe cells. The PDF leaves the convergence criterion, exact epochs, dataset seeds, learning rate and batch size unspecified for this experiment.",
)
y = note(
    y,
    "Why the separate replay cannot identify these runs",
    "The replay used 1,000 epochs for grids and masked RPE for All-interval. Its 3×3 Nonogram test inputs all occurred in training. Historical overlap is unknown. Its outcomes remain separate from this table.",
)
finish(y)

y = start(
    5,
    "PAPER PAGE 15    /    SUPPORT TESTS",
    "Constraint checks and sources",
    "The 20 supported constraints and functions have a separate test protocol. These checks measure feasibility on discrete assignments, independently of neural training accuracy.",
)
items = [
    [
        checks[i]["constraint"],
        f"{int(checks[i]['solutions_per_method']):,}",
        checks[10 + i]["constraint"],
        f"{int(checks[10 + i]['solutions_per_method']):,}",
    ]
    for i in range(10)
]
y = table(
    y,
    ["Constraint or function", "Solutions", "Constraint or function", "Solutions"],
    items,
    [193, 77, 193, 77],
    (1, 3),
    rh=20.8,
)
y = note(
    y,
    "Support checks recovered",
    "The benchmark uses small satisfiable CSPs with solution density below 1%. CP-SAT supplies valid assignments. Each loss must vanish on solutions and remain positive on invalid samples. The December 8 job passed all 20 cases. The later audit checked 48,311 solution records and 5,120 additional invalid assignments per relaxation. All 60 case and relaxation combinations passed. Sampling cannot certify every invalid assignment.",
)
y = note(
    y,
    "Solver evidence across both tables",
    "The paper names OR-Tools 9.14 on a six-core Intel i7-10750H. I found no original per-instance outputs. The separate reproduction used six workers and ten seconds per case. The 10-color reference rates were 53.83% and 12.17%, compared with 53.58% and 11.17% in the PDF. The reproduction cannot establish the original SDs.",
)
y = note(
    y,
    "Where to find the evidence",
    "The accompanying results.csv gives PDF row and column numbers, source settings, per-seed counts, selected epochs and Git file lines. controls.csv locates all 60 checks. Click the links below to inspect the frozen records.",
)
y = link(y, "Earlier seed records   /   07731c2", PRIOR + "existing_per_seed.csv")
y = link(y, "Independent check of the 20 constraint families   /   a339aef", FRESH + "constraints.csv")
y = link(y, "Separate reproduction protocol   /   a339aef", FRESH + "neural/plan.json")
y = link(y, "Separate CP-SAT reference results   /   a339aef", FRESH + "cp_sat.csv")
y += 5
txt(L, y, "Source PDF SHA-256    " + SHA, 8.9, "A", muted)
finish(y + 5)
c.save()
