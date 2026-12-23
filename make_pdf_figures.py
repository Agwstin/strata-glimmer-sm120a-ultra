"""Generate crisp vector PDF figures for arXiv pdflatex directly from measured JSON benchmark artifacts.
Uses reportlab (vector graphics + embedded standard Helvetica fonts, tiny file size, infinite zoom).
"""
import json
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor

ROOT = Path(r"D:\LLM\Muse5070\paper")
RES = ROOT / "results"
OUT = ROOT / "arxiv_submit"
OUT.mkdir(parents=True, exist_ok=True)


def draw_bar(c, x, y, w, h, fill_hex, radius=2.5):
    c.saveState()
    c.setFillColor(HexColor(fill_hex))
    c.setStrokeColor(HexColor(fill_hex))
    c.setLineWidth(0.5)
    c.roundRect(x, y, w, max(h, 0.5), radius, stroke=0, fill=1)
    c.restoreState()


def make_fig1():
    d = json.loads((RES / "pub_ladder.json").read_text(encoding="utf-8"))
    unc = d["models"]["uncensored-rco-q8emb.gguf"]
    ora = d["models"]["ora-q8emb.gguf"]

    labels = [
        ("Autoregressive", "T=1 (no draft)"),
        ("Stock Strata", "0.1.91 + DFlash2"),
        ("Ultra v1", "SM120a + PDL"),
        ("Ultra v3", "+ Tree-16 v1"),
        ("Ultra v4", "+ Raw-592 + Parity"),
    ]
    W, H = 560, 275
    c = canvas.Canvas(str(OUT / "fig1_progression_ladder.pdf"), pagesize=(W, H))
    c.setTitle("Figure 1: 5-Stage System Progression Ladder on RTX 5070 Ti 16 GB")

    c.setFillColor(HexColor("#111827"))
    c.setFont("Helvetica-Bold", 11)
    c.drawString(48, H - 20, "End-to-End Decode Progression on RTX 5070 Ti 16 GB (Muse Glimmer 1.5 30B)")
    c.setFillColor(HexColor("#4b5563"))
    c.setFont("Helvetica", 7.8)
    c.drawString(48, H - 32, "3-rep median, 4-prompt bench.py (512 tok, low effort, greedy T=0, ok=True, rep_same=True). VRAM: 12.81 -> 11.95 GiB.")

    # Legend
    draw_bar(c, 352, H - 48, 9, 9, "#2563eb", 1.5)
    c.setFillColor(HexColor("#374151"))
    c.setFont("Helvetica", 8)
    c.drawString(365, H - 46, "ora-q8emb (3.1bpw)")
    draw_bar(c, 452, H - 48, 9, 9, "#0d9488", 1.5)
    c.drawString(465, H - 46, "uncensored-rco")

    x0, y0, pw, ph = 48, 52, 494, 165
    ymax = 300.0

    for v in range(0, 301, 50):
        yy = y0 + (v / ymax) * ph
        c.setStrokeColor(HexColor("#e5e7eb"))
        c.setLineWidth(0.6)
        c.line(x0, yy, x0 + pw, yy)
        c.setFillColor(HexColor("#374151"))
        c.setFont("Helvetica", 7.8)
        c.drawRightString(x0 - 6, yy - 2.5, str(v))

    c.saveState()
    c.translate(15, y0 + ph / 2)
    c.rotate(90)
    c.setFillColor(HexColor("#374151"))
    c.setFont("Helvetica-Bold", 8.2)
    c.drawCentredString(0, 0, "Decode Speed (tok/s)")
    c.restoreState()

    slot = pw / len(labels)
    bw = 29
    ora_t1 = ora[0]["avg_tok_s"]
    unc_t1 = unc[0]["avg_tok_s"]

    for i, (l1, l2) in enumerate(labels):
        cx = x0 + (i + 0.5) * slot
        vo = ora[i]["avg_tok_s"]
        vu = unc[i]["avg_tok_s"]
        ho = (vo / ymax) * ph
        hu = (vu / ymax) * ph

        draw_bar(c, cx - bw - 2.5, y0, bw, ho, "#2563eb", 2)
        c.setFillColor(HexColor("#1d4ed8"))
        c.setFont("Helvetica-Bold", 7.8)
        c.drawCentredString(cx - bw / 2 - 2.5, y0 + ho + 4, f"{vo:.1f}")
        if i > 0:
            c.setFillColor(HexColor("#ffffff"))
            c.setFont("Helvetica-Bold", 6.8)
            c.drawCentredString(cx - bw / 2 - 2.5, y0 + ho - 10, f"{vo/ora_t1:.2f}x")

        draw_bar(c, cx + 2.5, y0, bw, hu, "#0d9488", 2)
        c.setFillColor(HexColor("#0f766e"))
        c.setFont("Helvetica-Bold", 7.8)
        c.drawCentredString(cx + bw / 2 + 2.5, y0 + hu + 4, f"{vu:.1f}")
        if i > 0:
            c.setFillColor(HexColor("#ffffff"))
            c.setFont("Helvetica-Bold", 6.8)
            c.drawCentredString(cx + bw / 2 + 2.5, y0 + hu - 10, f"{vu/unc_t1:.2f}x")

        c.setFillColor(HexColor("#111827"))
        c.setFont("Helvetica-Bold", 7.8)
        c.drawCentredString(cx, y0 - 13, l1)
        c.setFillColor(HexColor("#4b5563"))
        c.setFont("Helvetica", 7.0)
        c.drawCentredString(cx, y0 - 24, l2)
        c.drawCentredString(cx, y0 - 34, f"{ora[i]['vram_gib']:.2f} GiB")

    c.setStrokeColor(HexColor("#374151"))
    c.setLineWidth(0.9)
    c.line(x0, y0, x0 + pw, y0)
    c.showPage()
    c.save()


def make_fig2():
    u_lin = json.loads((RES / "std60_unc_0_linear_noraw.json").read_text(encoding="utf-8"))
    u_v4 = json.loads((RES / "std60_unc_2_tree16_v1.json").read_text(encoding="utf-8"))
    o_lin = json.loads((RES / "std60_ora_0_linear_noraw.json").read_text(encoding="utf-8"))
    o_v4 = json.loads((RES / "std60_ora_2_tree16_v1.json").read_text(encoding="utf-8"))
    st_sum = json.loads((RES / "pub_std60_summary.json").read_text(encoding="utf-8"))

    cats = [("code", "Code (15)"), ("math", "Math (15)"), ("prose", "Prose (15)"), ("refactor", "Refactor (15)"), ("all", "Overall (60)")]
    W, H = 560, 275
    c = canvas.Canvas(str(OUT / "fig2_std60_ablation.pdf"), pagesize=(W, H))
    c.setTitle("Figure 2: 60-Prompt Held-Out Multi-Domain Ablation")

    u_pct = st_sum["unc_stats"]["treev1_vs_linear"]["delta_pct"]
    o_pct = st_sum["ora_stats"]["treev1_vs_linear"]["delta_pct"]
    c.setFillColor(HexColor("#111827"))
    c.setFont("Helvetica-Bold", 11)
    c.drawString(46, H - 20, "60-Prompt Held-Out Multi-Domain Ablation (medium effort, 384 tok)")
    c.setFillColor(HexColor("#4b5563"))
    c.setFont("Helvetica", 7.8)
    c.drawString(46, H - 32, f"Ultra v4 vs Linear DFlash-2: uncensored +{u_pct:.1f}% (57/60 wins, p=2.3e-10) | ora +{o_pct:.1f}% (60/60 wins, p=1.6e-11).")

    leg = [("#93c5fd", "ora Linear"), ("#2563eb", "ora Ultra v4"), ("#99f6e4", "unc Linear"), ("#0d9488", "unc Ultra v4")]
    lx = 232
    for col, txt in leg:
        draw_bar(c, lx, H - 48, 8.5, 8.5, col, 1.5)
        c.setFillColor(HexColor("#374151"))
        c.setFont("Helvetica", 7.8)
        c.drawString(lx + 11.5, H - 46, txt)
        lx += 78

    x0, y0, pw, ph = 46, 46, 498, 168
    ymax = 280.0
    for v in range(0, 281, 40):
        yy = y0 + (v / ymax) * ph
        c.setStrokeColor(HexColor("#e5e7eb"))
        c.setLineWidth(0.6)
        c.line(x0, yy, x0 + pw, yy)
        c.setFillColor(HexColor("#374151"))
        c.setFont("Helvetica", 7.8)
        c.drawRightString(x0 - 6, yy - 2.5, str(v))

    c.saveState()
    c.translate(15, y0 + ph / 2)
    c.rotate(90)
    c.setFillColor(HexColor("#374151"))
    c.setFont("Helvetica-Bold", 8.2)
    c.drawCentredString(0, 0, "Mean Decode Speed (tok/s)")
    c.restoreState()

    def get_v(obj, k):
        return obj["mean_tps"] if k == "all" else obj["by_cat"][k]["mean_tps"]

    slot = pw / len(cats)
    bw = 17.5
    for i, (ck, clabel) in enumerate(cats):
        cx = x0 + (i + 0.5) * slot
        vals = [
            (get_v(o_lin, ck), "#93c5fd", "#1e40af"),
            (get_v(o_v4, ck),  "#2563eb", "#1d4ed8"),
            (get_v(u_lin, ck), "#99f6e4", "#115e59"),
            (get_v(u_v4, ck),  "#0d9488", "#0f766e"),
        ]
        bx0 = cx - 2 * bw - 4.5
        for j, (val, fill, tcol) in enumerate(vals):
            bx = bx0 + j * (bw + 3)
            bh = (val / ymax) * ph
            draw_bar(c, bx, y0, bw, bh, fill, 1.5)
            c.setFillColor(HexColor(tcol))
            c.setFont("Helvetica-Bold", 6.8)
            c.drawCentredString(bx + bw / 2, y0 + bh + 3.5, f"{val:.0f}")

        c.setFillColor(HexColor("#111827"))
        c.setFont("Helvetica-Bold", 7.8)
        c.drawCentredString(cx, y0 - 13, clabel)
        d_o = 100.0 * (get_v(o_v4, ck) / get_v(o_lin, ck) - 1.0)
        d_u = 100.0 * (get_v(u_v4, ck) / get_v(u_lin, ck) - 1.0)
        c.setFillColor(HexColor("#4b5563"))
        c.setFont("Helvetica", 6.8)
        c.drawCentredString(cx, y0 - 24, f"ora +{d_o:.1f}% | unc +{d_u:.1f}%")

    c.setStrokeColor(HexColor("#374151"))
    c.setLineWidth(0.9)
    c.line(x0, y0, x0 + pw, y0)
    c.showPage()
    c.save()


def make_fig3():
    u0 = json.loads((RES / "std60_unc_0_linear_noraw.json").read_text(encoding="utf-8"))["mean_tps"]
    u1 = json.loads((RES / "std60_unc_1_linear_raw27.json").read_text(encoding="utf-8"))["mean_tps"]
    u2 = json.loads((RES / "std60_unc_2_tree16_v1.json").read_text(encoding="utf-8"))["mean_tps"]
    u3 = json.loads((RES / "std60_unc_3_tree16_v2.json").read_text(encoding="utf-8"))["mean_tps"]
    u4 = json.loads((RES / "std60_unc_4_ultrav4_full.json").read_text(encoding="utf-8"))["mean_tps"]

    bars = [
        ("Linear DFlash-2", "no Raw-592", u0, "#94a3b8"),
        ("+ Raw-592 (mask=27)", "60/60 wins (p=1.6e-11)", u1, "#64748b"),
        ("+ Tree-16 (Champion)", "tau=1.75, 0 VRAM", u2, "#16a34a"),
        ("+ gamma=0.92, rho=0.80", "overfit to 16-prompt dev", u3, "#f59e0b"),
        ("+ DevSuffix (ctx>=6)", "demoted to opt-in", u4, "#ef4444"),
    ]
    W, H = 560, 235
    c = canvas.Canvas(str(OUT / "fig3_ablation_overfit_audit.pdf"), pagesize=(W, H))
    c.setTitle("Figure 3: 60-Prompt Cumulative Ablation & Overfitting Audit")

    c.setFillColor(HexColor("#111827"))
    c.setFont("Helvetica-Bold", 11)
    c.drawString(24, H - 20, "60-Prompt Held-Out Cumulative Ablation (uncensored-rco-q8emb)")
    c.setFillColor(HexColor("#4b5563"))
    c.setFont("Helvetica", 7.8)
    c.drawString(24, H - 32, "Held-out evaluation caught dev-set overfitting in gamma/rho & DevSuffix and selected the true champion defaults.")

    x0, y0, pw, ph = 148, 32, 342, 152
    xmax = 210.0

    for v in range(0, 201, 40):
        xx = x0 + (v / xmax) * pw
        c.setStrokeColor(HexColor("#e5e7eb"))
        c.setLineWidth(0.6)
        c.line(xx, y0, xx, y0 + ph)
        c.setFillColor(HexColor("#374151"))
        c.setFont("Helvetica", 7.6)
        c.drawCentredString(xx, y0 - 12, f"{v} tok/s")

    row_h = ph / len(bars)
    for i, (name, sub, val, col) in enumerate(bars):
        cy = y0 + ph - (i + 0.5) * row_h
        bw = (val / xmax) * pw
        c.setFillColor(HexColor("#111827"))
        c.setFont("Helvetica-Bold", 8.0)
        c.drawRightString(x0 - 8, cy + 1, name)
        c.setFillColor(HexColor("#4b5563"))
        c.setFont("Helvetica", 7.0)
        c.drawRightString(x0 - 8, cy - 9, sub)
        draw_bar(c, x0, cy - 9, bw, 18, col, 2.5)
        c.setFillColor(HexColor("#111827"))
        c.setFont("Helvetica-Bold", 8.0)
        c.drawString(x0 + bw + 6, cy - 2.5, f"{val:.2f} tok/s")

    c.setStrokeColor(HexColor("#374151"))
    c.setLineWidth(0.9)
    c.line(x0, y0, x0, y0 + ph)
    c.showPage()
    c.save()


def make_fig4():
    lc = json.loads((RES / "pub_longctx.json").read_text(encoding="utf-8"))
    rows = lc["rows"]
    W, H = 560, 225
    c = canvas.Canvas(str(OUT / "fig4_longctx_scaling.pdf"), pagesize=(W, H))
    c.setTitle("Figure 4: Long-Context Prefill & Decode Scaling (32K to 200K)")

    c.setFillColor(HexColor("#111827"))
    c.setFont("Helvetica-Bold", 11)
    c.drawString(48, H - 20, "Long-Context Scaling on Single RTX 5070 Ti 16 GB (NVFP4 Global + Q8_0 SWA)")
    c.setFillColor(HexColor("#4b5563"))
    c.setFont("Helvetica", 7.8)
    c.drawString(48, H - 32, "Segmented FP16 KV staging + Elastic KV (11.93 GiB init VRAM, 512K max ctx). All contexts achieve 3/3 exact needle retrieval.")

    x0, y0, pw, ph = 48, 42, 488, 134
    ymax = 5000.0
    for v in range(0, 5001, 1000):
        yy = y0 + (v / ymax) * ph
        c.setStrokeColor(HexColor("#e5e7eb"))
        c.setLineWidth(0.6)
        c.line(x0, yy, x0 + pw, yy)
        c.setFillColor(HexColor("#374151"))
        c.setFont("Helvetica", 7.8)
        c.drawRightString(x0 - 6, yy - 2.5, str(v))

    c.saveState()
    c.translate(15, y0 + ph / 2)
    c.rotate(90)
    c.setFillColor(HexColor("#374151"))
    c.setFont("Helvetica-Bold", 8.2)
    c.drawCentredString(0, 0, "Prefill Speed (tok/s)")
    c.restoreState()

    slot = pw / len(rows)
    bw = 58
    for i, r in enumerate(rows):
        cx = x0 + (i + 0.5) * slot
        bh = (r["pp_tok_s"] / ymax) * ph
        draw_bar(c, cx - bw / 2, y0, bw, bh, "#4f46e5", 2.5)
        c.setFillColor(HexColor("#3730a3"))
        c.setFont("Helvetica-Bold", 8.0)
        c.drawCentredString(cx, y0 + bh + 4, f"{r['pp_tok_s']:.0f} tok/s ({r['pp_s']:.1f}s)")
        c.setFillColor(HexColor("#111827"))
        c.setFont("Helvetica-Bold", 8.0)
        c.drawCentredString(cx, y0 - 13, f"{r['label'].upper()} ({r['prompt_tokens']:,} tok)")
        c.setFillColor(HexColor("#4b5563"))
        c.setFont("Helvetica", 7.2)
        c.drawCentredString(cx, y0 - 24, f"Decode: {r['dec_tok_s']:.1f} tok/s | Needles: {r['needles_found']}/{r['needles_total']}")

    c.setStrokeColor(HexColor("#374151"))
    c.setLineWidth(0.9)
    c.line(x0, y0, x0 + pw, y0)
    c.showPage()
    c.save()


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("Generated 4 vector PDF figures in", OUT)
