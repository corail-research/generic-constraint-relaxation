"""Markdown tables of the results. Their columns are aligned, to be readable in the terminal too."""

from cpmpy.consformer.benchmark import constants as cst
from cpmpy.consformer.benchmark.validate import FRACTIONAL_EXAMPLES, GROUPS, loss_is_wrong, pacc_is_wrong


def width(text):  # emojis take two columns, and the variation selector of ⚠️ none
    return sum(0 if c == "️" else 2 if c in "✅❌⚠" else 1 for c in text)


def md_table(headers, rows):
    rows = [[str(c).replace("|", "\\|") for c in row] for row in [headers, *rows]]
    widths = [max(width(row[k]) for row in rows) for k in range(len(headers))]
    lines = ["| " + " | ".join(c + " " * (w - width(c)) for c, w in zip(row, widths)) + " |" for row in rows]
    return "\n".join([lines[0], "|" + "|".join("-" * (w + 2) for w in widths) + "|", *lines[1:]])


def num(x, digits=3):
    if abs(x) < 1e-12:  # 0, up to the rounding errors
        return "0"
    return f"{x:.1e}" if abs(x) < 1e-3 else f"{x:.{digits}g}"


def percent(x, digits=2):
    return "-" if x is None else f"{100 * x:.1e}%" if 0 < x < 1e-4 else f"{100 * x:.{digits}f}%"


def warn_if(condition, text):
    return f"⚠️{text}" if condition else text


# ------------------------------------------------------------------------------------------------------------------- part A

def config_table(results):
    rows = []
    for r in results:
        problems = "; ".join(dict.fromkeys(p["category"] for p in r["problems"]))
        sizes = [r.get("n_vars", "-"), r.get("domain", "-"), r.get("n_aux", "-")]
        counts = ["-", "-", "-"]
        if "density" in r:
            at_least = ">=" if r["n_solutions"] >= cst.MAX_COUNT else ""   # count stopped at MAX_COUNT
            at_most = "<=" if r["n_prim_solutions"] >= cst.MAX_COUNT else ""
            counts = [warn_if(r["n_solutions"] < cst.MIN_SOLUTIONS, f"{at_least}{r['n_solutions']}"),
                      warn_if(r["density"] >= cst.MAX_DENSITY, at_least + percent(r["density"])),
                      warn_if(r["share"] > cst.MAX_SHARE, at_most + percent(r["share"]))]
        rows.append([r["case"], "✅" if r["supported"] else "❌", *sizes, *counts, problems or "-"])
    return md_table(["problem", "ok", "vars", "domain", "aux vars", "solutions", "density", "P(global / prims)", "issues (details below)"], rows)


def loss_table(results):
    headers = ["problem"]
    for group in GROUPS:
        headers += [f"{group}: pacc", f"{group}: loss {'/'.join(f'ld{ld}' for ld in cst.LOSS_DIMS)}"]
    rows = []
    for r in results:
        if not r["loss"]:
            continue
        row = [r["case"]]
        for group in GROUPS:
            pacc = r["pacc"].get(group)
            losses = [r["loss"].get(ld, {}).get(group) for ld in cst.LOSS_DIMS]
            row.append("-" if pacc is None else warn_if(pacc_is_wrong(group, pacc), num(pacc["mean"])))
            row.append("/".join("-" if l is None else warn_if(loss_is_wrong(group, l), num(l["mean"])) for l in losses))
        diffs = [r["seq_diff"].get(ld) for ld in cst.LOSS_DIMS]
        row.append("❌ crash" if None in diffs else "✅" if max(diffs) <= cst.SEQ_TOL else f"⚠️{num(max(diffs))}")
        rows.append(row)
    return md_table(headers + ["seq = par"], rows)


def fractional_table(results):
    dims = "/".join(f"ld{ld}" for ld in cst.LOSS_DIMS)
    headers = ["problem"]
    for group in FRACTIONAL_EXAMPLES:
        headers += [f"soft {group}: values", f"total {dims}", f"global only {dims}"]
    rows = []
    for r in results:
        if not r["fractional"]:
            continue
        row = [r["case"]]
        for group in FRACTIONAL_EXAMPLES:
            example = r["fractional"].get(group)
            if example is None:
                row += ["-", "-", "-"]
                continue
            row.append(" ".join(str(v) for v in example["values"]))
            row += ["/".join(num(example[part][ld], 4) for ld in cst.LOSS_DIMS) for part in ("total", "global")]
        rows.append(row)
    return md_table(headers, rows)


def issue_list(results):
    lines = []
    for r in results:
        by_message = {}
        for p in r["problems"]:  # the same message for several loss_dim is written once
            by_message.setdefault((p["category"], p["message"]), []).append(p["step"])
        lines += [f"- {r['case']} - {category} [{', '.join(steps)}]: {message}" for (category, message), steps in by_message.items()]
    return "\n".join(lines) or "None."


def validation_report(results):
    return f"""## 1. Problems

ok: the loss of the problem can be computed. P(global / prims): share of the solutions of the primitives that satisfy the global.
⚠️: target missed (density < {percent(cst.MAX_DENSITY, 0)}, P <= {percent(cst.MAX_SHARE, 0)}, at least {cst.MIN_SOLUTIONS} solutions).

{config_table(results)}

## 2. Partial accuracy and losses

Means over the predictions of each group (use_nested_loss_dim={cst.NESTED}). sol: solutions, near: a solution with one variable changed,
prims only: satisfies the primitives but not the global, non-sol: random non-solution, soft sol: softened solution (see 3),
random: random softmax. pacc of the fractional groups (soft sol, random): pacc of their argmax.
⚠️: not as expected for at least one prediction (sol: loss = 0 and pacc = 1; near, prims only, non-sol: loss > 0 and pacc < 1).

{loss_table(results)}

## 3. Fractional example

One prediction per problem, where the loss_dims can differ (on one-hot predictions, they are equal). Each variable has the
probability {cst.CONFIDENCE:g} + {1 - cst.CONFIDENCE:.3g}/D on its value below and {1 - cst.CONFIDENCE:.3g}/D on the D - 1 others, D being the size of its domain.
soft sol: from a solution. soft prims only: from an assignment that satisfies the primitives, but not the global.
values: one per variable (sorted by name). total: loss of the global and of the primitives. global only: without the primitives.

{fractional_table(results)}

## 4. Issues

{issue_list(results)}
"""


# ------------------------------------------------------------------------------------------------------------------- part B

def overfit_table(rows):
    headers = ["problem", "loss_dim", "protocol", "density", "P(global / prims)", "ortools", "untrained", "control", "control on prims",
               "trained", "train s", "note"]
    return md_table(headers, [[
        r["case"], r.get("loss_dim", "-"), r.get("protocol", "-"), percent(r.get("density")), percent(r.get("share")),
        *[percent(r.get(key), 0) for key in ("ortools", "untrained", "control", "control_prims", "trained")],
        f"{r['train_s']:.0f}" if "train_s" in r else "-", r.get("note", "")] for r in rows])
