"""Regenerate docs/slides.pdf - the 10-slide deck, following the brief's outline.

Slide 7 carries the measured timing table from section 5.4 of the documentation:
three runs on one laptop, all numbers read off the run output. The worker
speedup sweep is still unmeasured, and the slide says so instead of guessing.
"""
from pathlib import Path

from reportlab.lib.pagesizes import landscape
from reportlab.lib.units import cm
from reportlab.pdfgen import canvas

HERE = Path(__file__).resolve().parent
OUT = HERE / "slides.pdf"
W, H = landscape((33.87 * cm, 19.05 * cm))  # 16:9

SLIDES = [
    ("Federated learning on handwritten digits", [
        "FedAvg across 5 non-IID MNIST clients on a 3-node MPI cluster",
        "",
        "Team MPI Ay7aga - SCx61 Distributed Computing",
        "BFCAI, Benha University - Fall 2026",
        "",
        "Result: skewed data costs 8.9 accuracy points, 8.8 macro F1 points and 30+ rounds vs IID",
    ]),
    ("The problem", [
        "The data cannot move: it is private, regulated, or too big to centralise.",
        "So the training has to happen where the data already is.",
        "",
        "The clients are not alike: a Dirichlet(alpha) split gives each one a different mixture.",
        "And in any round, only some of them are available.",
        "",
        "A naive implementation deadlocks the first time a client is missing.",
    ]),
    ("Architecture", ["__ARCH__"]),
    ("What is distributed, and how", [
        "Rank 0 (server): no data. Holds the test set, the model, the schedule.",
        "Ranks 1-5 (clients): one non-IID shard each, local SGD.",
        "",
        "Per round:",
        "  1. server picks a subset of clients",
        "  2. Comm.Split builds a communicator with only those clients",
        "  3. Bcast the global model (7 850 doubles = 63 KB)",
        "  4. each client returns (n_k * theta_k, n_k)",
        "  5. Reduce(SUM) -> weighted average -> next round",
        "",
        "A client that is not selected gets MPI.COMM_NULL and skips the round.",
    ]),
    ("Live demo", ["__MENU__"]),
    ("Correctness: the distributed answer is the same answer", [
        "We compare against a SERIAL ORACLE, not against centralized training:",
        "the same shards, the same schedule, the same seeds, the same aggregation,",
        "executed in one process.",
        "",
        "PASS requires: final models agree to 1e-6, accuracies within 0.5 pp.",
        "",
        "Measured: max |weight difference| = 8.3e-17   (float64 summation order only)",
        "",
        "Centralized vs federated accuracy is reported separately - the gap is the",
        "cost of non-IID federation, not a bug.",
    ]),
    ("Benchmarks", ["__TIMING__"]),
    ("The failure: every client trained on the wrong rows", [
        "Symptom:  no crash, plausible accuracy - but the distributed model disagreed",
        "          with the serial oracle by 0.128 on round 1",
        "",
        "Hypotheses we considered:",
        "  - schedule differs?  -> both printed selected=[0,1,3]        -> rejected",
        "  - seeds differ?      -> same client_seed(), same local_train  -> rejected",
        "",
        "  - aggregation differs? -> same weighted sum, by inspection  -> rejected",
        "  - wrong rows?        -> Scatterv counts said 'shard order',",
        "                          the buffer was in row order        -> CONFIRMED",
        "Root cause: send buffer layout did not match sendcounts/displs",
        "Fix: X_all = vstack([X[s] for s in shards])",
        "Verification: oracle and MPI agree to 8.3e-17, tests/test_correctness.py -> PASS",
        "",
        "Full write-up: docs/FAILURE_LOG.md",
    ]),
    ("Our extension + limitations", [
        "Extension: non-IID severity sweep",
        "  same data, same clients, same rounds, same seed - only the split's",
        "  Dirichlet alpha changes: 0.05, 0.1, 0.3, 1, 10, 1000, plus an explicit IID split",
        "  result: 92.52% (IID) -> 83.67% (alpha 0.05) = -8.85 pp accuracy",
        "          macro F1 92.41% -> 83.64% = -8.77 pp",
        "          rounds to 90%: 2 (IID) -> 10 (alpha 0.3) -> never (alpha 0.1, 0.05)",
        "",
        "Limits, honestly:",
        "  - client dropout mid-round is still unhandled",
        "  - linear softmax, not a CNN (CPU-only lab machines)",
        "  - scaling is bounded by the fixed dataset size",
    ]),
    ("Who did what", [
        "Doaa Ahmed     cluster, image, networking",
        "Bassant Mostafa  data pipeline + the three splits",
        "Mohamed Ebrahim  model, schedule, presets",
        "Adham Abdelkader serial baseline + correctness",
        "Sama Mohamed   MPI federated version",
        "Zahraa Mohamed benchmarks, extension, docs",
        "",
        "Everyone can explain their part and how it feeds the next one.",
    ]),
]


def wrap(text, width=95):
    out, line = [], ""
    for word in text.split():
        if len(line) + len(word) + 1 > width:
            out.append(line)
            line = word
        else:
            line = (line + " " + word).strip()
    if line:
        out.append(line)
    return out


def main():
    c = canvas.Canvas(str(OUT), pagesize=(W, H))
    for i, (title, lines) in enumerate(SLIDES, start=1):
        # header band
        c.setFillColorRGB(0.12, 0.23, 0.35)
        c.rect(0, H - 2.6 * cm, W, 2.6 * cm, stroke=0, fill=1)
        c.setFillColorRGB(1, 1, 1)
        c.setFont("Helvetica-Bold", 22)
        c.drawString(1.6 * cm, H - 1.75 * cm, title)
        c.setFont("Helvetica", 9)
        c.setFillColorRGB(0.75, 0.82, 0.9)
        c.drawRightString(W - 1.4 * cm, H - 2.15 * cm, f"SCx61 - MPI Ay7aga - {i}/10")

        y = H - 4.1 * cm
        c.setFillColorRGB(0.1, 0.1, 0.1)

        if lines and lines[0] == "__ARCH__":
            img = HERE / "architecture.png"
            if img.exists():
                c.drawImage(str(img), 1.4 * cm, 1.6 * cm, width=W - 2.8 * cm,
                            height=H - 5.4 * cm, preserveAspectRatio=True, anchor="n")
            else:
                c.setFont("Helvetica-Oblique", 13)
                c.drawString(1.6 * cm, y, "docs/architecture.png (missing)")
        elif lines and lines[0] == "__MENU__":
            left = 1.7 * cm
            yy = y
            c.setFillColorRGB(0.1, 0.1, 0.1)
            c.setFont("Courier-Bold", 20)
            c.drawString(left, yy, "bash demo.sh")
            yy -= 1.0 * cm
            c.setFillColorRGB(0.35, 0.35, 0.35)
            c.setFont("Helvetica", 14)
            c.drawString(left, yy,
                         "then press 2, 3, 4    (and 1 first if the cluster is down)")
            yy -= 1.35 * cm
            c.setFillColorRGB(0.1, 0.1, 0.1)
            for key, text in [
                ("1", "cluster up"),
                ("2", "serial baseline, timed"),
                ("3", "federated run over MPI"),
                ("4", "correctness gate"),
                ("5", "quick extension sweep"),
                ("6", "cluster down"),
                ("q", "quit"),
            ]:
                c.setFont("Courier-Bold", 13.5)
                c.drawString(left + 0.2 * cm, yy, key)
                c.setFont("Helvetica", 14)
                c.drawString(left + 1.9 * cm, yy, text)
                yy -= 0.72 * cm

            yy -= 0.75 * cm
            c.setFont("Helvetica", 12.5)
            c.drawString(left, yy,
                         "(Fallback: the recorded demo video, linked in the README.)")
        elif lines and lines[0] == "__TIMING__":
            left = 1.7 * cm
            cols = [22.4 * cm, 25.9 * cm, 29.4 * cm, 32.5 * cm]
            heads = ["Accuracy", "Macro F1", "Train (s)", "Load (s)"]
            rows = [
                ("Serial centralized baseline (24 epochs)",
                 "0.9251", "0.9239", "13.806", "1.617"),
                ("Distributed, 5 clients, all ten digits (Dirichlet alpha = 1000)",
                 "0.9214", "0.9202", "70.842", "5.316"),
                ("Distributed, 5 clients, Dirichlet alpha = 0.5 (team preset)",
                 "0.9079", "0.9067", "61.426", "5.628"),
            ]
            c.setFillColorRGB(0.12, 0.23, 0.35)
            c.setFont("Helvetica-Bold", 11)
            c.drawString(left, y, "Run")
            for head, x in zip(heads, cols):
                c.drawRightString(x, y, head)
            c.setStrokeColorRGB(0.45, 0.55, 0.7)
            c.setLineWidth(0.9)
            c.line(left - 0.2 * cm, y - 0.3 * cm, W - 1.2 * cm, y - 0.3 * cm)

            yy = y - 1.0 * cm
            c.setFillColorRGB(0.1, 0.1, 0.1)
            for i, (label, acc, f1, tr, ld) in enumerate(rows):
                c.setFont("Helvetica-Bold" if i == 0 else "Helvetica", 11.5)
                c.drawString(left, yy, label)
                for value, x in zip((acc, f1, tr, ld), cols):
                    c.drawRightString(x, yy, value)
                yy -= 0.8 * cm

            yy -= 0.5 * cm
            c.setFillColorRGB(0.1, 0.1, 0.1)
            c.setFont("Helvetica", 11.5)
            for note in [
                "On one laptop the distributed run is slower, not faster: 4.45x at",
                "alpha = 0.5 and 5.13x at alpha = 1000, because six MPI ranks share one CPU.",
                "The 1/2/4-worker speedup sweep needs three separate machines and is still",
                "unmeasured, so no speedup number is claimed here.",
            ]:
                c.drawString(left, yy, note)
                yy -= 0.62 * cm

            c.setFillColorRGB(0.45, 0.45, 0.45)
            c.setFont("Helvetica-Oblique", 9.5)
            c.drawString(left, 2.1 * cm,
                         "Measured on one laptop (WSL2 + Docker Desktop), 8 rounds x 3 "
                         "local epochs, participation 0.8, seed 42.")
        else:
            for raw in lines:
                if not raw.strip():
                    y -= 0.42 * cm
                    continue
                bullet = raw.startswith("  ")
                c.setFont("Helvetica-Bold" if raw.endswith(":") and not bullet else "Helvetica", 13)
                for ln in wrap(raw, 92):
                    c.drawString((2.4 if bullet else 1.7) * cm, y, ln)
                    y -= 0.62 * cm

        c.setFillColorRGB(0.6, 0.6, 0.6)
        c.setFont("Helvetica", 8)
        c.drawString(1.6 * cm, 0.9 * cm,
                     "SCx61 Distributed Computing - BFCAI Benha University - Fall 2026")
        c.showPage()
    c.save()
    print("wrote", OUT, f"({len(SLIDES)} slides)")


if __name__ == "__main__":
    main()
