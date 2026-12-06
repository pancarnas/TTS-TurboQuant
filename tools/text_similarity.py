"""Compare two text files and report how similar they are.

Stdlib-only. Reports three complementary scores:
  - char ratio   : difflib SequenceMatcher on raw text (order matters)
  - word overlap : Jaccard similarity of word sets (order ignored)
  - shared runs  : longest common word runs >= --min-run, i.e. copied phrases

  python tools/text_similarity.py fileA.txt fileB.txt [--min-run 8] [--top 5]
"""

from __future__ import annotations

import argparse
import difflib
import re


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("file_a")
    ap.add_argument("file_b")
    ap.add_argument("--min-run", type=int, default=8,
                    help="min length (words) of a shared phrase to report")
    ap.add_argument("--top", type=int, default=5,
                    help="how many longest shared phrases to print")
    args = ap.parse_args()

    a_text = open(args.file_a, encoding="utf-8", errors="replace").read()
    b_text = open(args.file_b, encoding="utf-8", errors="replace").read()
    a_words, b_words = words(a_text), words(b_text)

    # 1) character-level ratio (0..1), order-sensitive
    char_ratio = difflib.SequenceMatcher(None, a_text, b_text, autojunk=False).ratio()

    # 2) word-set Jaccard (0..1), order-insensitive vocabulary overlap
    sa, sb = set(a_words), set(b_words)
    jaccard = len(sa & sb) / len(sa | sb) if sa | sb else 1.0

    # 3) shared word runs (verbatim phrases)
    sm = difflib.SequenceMatcher(None, a_words, b_words, autojunk=False)
    blocks = [m for m in sm.get_matching_blocks() if m.size >= args.min_run]
    shared_words = sum(m.size for m in blocks)
    denom = min(len(a_words), len(b_words)) or 1

    print(f"A: {args.file_a}  ({len(a_words)} words)")
    print(f"B: {args.file_b}  ({len(b_words)} words)")
    print(f"char similarity (order-sensitive) : {char_ratio:6.1%}")
    print(f"word-set Jaccard (vocabulary)     : {jaccard:6.1%}")
    print(f"verbatim phrases >= {args.min_run} words     : "
          f"{len(blocks)} runs, {shared_words} words "
          f"({shared_words / denom:.1%} of the shorter file)")

    for m in sorted(blocks, key=lambda m: -m.size)[: args.top]:
        phrase = " ".join(a_words[m.a : m.a + m.size])
        if len(phrase) > 160:
            phrase = phrase[:157] + "..."
        print(f"  [{m.size:3d} words] {phrase}")

    verdict = ("essentially the same" if char_ratio > 0.9 else
               "clearly related" if char_ratio > 0.5 or shared_words / denom > 0.3 else
               "mostly different")
    print(f"verdict: {verdict}")


if __name__ == "__main__":
    main()
