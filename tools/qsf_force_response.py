"""Set Force/Request Response on the rating questions in a Qualtrics QSF export.

The Advanced-Format .txt import can't carry validation; the QSF (JSON) stores it per
question at Payload.Validation.Settings. This edits an exported QSF so the questions
in the real rating blocks get Force (or Request) Response, then you re-import.

Targets ONLY multiple-choice questions that live in **Standard** blocks with at least
--min-block-size questions — i.e. the rating blocks — so it skips the Trash block,
the 1-question consent/completion blocks, and descriptive text.

  1. Qualtrics: Tools -> Import/Export -> Export Survey  (.qsf)
  2. python tools/qsf_force_response.py --in survey.qsf --out survey_forced.qsf [--mode force|request]
  3. Import survey_forced.qsf as a NEW survey; preview -> rating questions show a red *.
"""

from __future__ import annotations

import argparse
import json


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["force", "request"], default="force")
    ap.add_argument("--min-block-size", type=int, default=5,
                    help="only force questions in Standard blocks with >= this many "
                         "questions (rating blocks); skips consent/completion/Trash")
    args = ap.parse_args()

    with open(args.inp, encoding="utf-8") as fh:
        qsf = json.load(fh)
    els = qsf.get("SurveyElements", [])

    # collect QIDs that live in real rating blocks (Standard, big enough)
    target: set[str] = set()
    kept_blocks = []
    for el in els:
        if el.get("Element") != "BL":
            continue
        pl = el.get("Payload")
        blocks = pl.values() if isinstance(pl, dict) else (pl or [])
        for b in blocks:
            if not isinstance(b, dict) or b.get("Type") != "Standard":
                continue
            qids = [x.get("QuestionID") for x in (b.get("BlockElements") or [])
                    if x.get("Type") == "Question" and x.get("QuestionID")]
            if len(qids) >= args.min_block_size:
                target.update(qids)
                kept_blocks.append((b.get("Description"), len(qids)))

    force_type = "ON" if args.mode == "force" else "RequestResponse"
    n_set = 0
    for el in els:
        if el.get("Element") != "SQ":
            continue
        qid = el.get("PrimaryAttribute")
        pl = el.get("Payload") or {}
        if qid not in target or pl.get("QuestionType") != "MC":
            continue
        s = pl.setdefault("Validation", {}).setdefault("Settings", {})
        s["ForceResponse"] = "ON"
        s["ForceResponseType"] = force_type
        s["Type"] = "None"
        n_set += 1

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(qsf, fh)
    print(f"wrote {args.out}: {args.mode}-response set on {n_set} questions")
    print("rating blocks targeted:")
    for d, n in kept_blocks:
        print(f"  {d}: {n}")


if __name__ == "__main__":
    main()
