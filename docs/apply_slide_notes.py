"""Write docs/slide_notes.NOTES into an existing deck without rebuilding its slides or figures.

    python docs/apply_slide_notes.py [deck.pptx]
"""
from __future__ import annotations

import sys
from pathlib import Path

from pptx import Presentation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from docs.slide_notes import NOTES  # noqa: E402

DECK = ROOT / "Final_Presentation_Agentic_RAG_Digital_Forensics.pptx"


def main(path: Path = DECK) -> None:
    prs = Presentation(str(path))
    for n, slide in enumerate(prs.slides, 1):
        slide.notes_slide.notes_text_frame.text = NOTES.get(n, "")
        if n == 10:                                      # test count on the modules slide
            for shape in slide.shapes:
                if shape.has_table:
                    for row in shape.table.rows:
                        for cell in row.cells:
                            for p in cell.text_frame.paragraphs:
                                for r in p.runs:
                                    if "107 tests" in r.text:
                                        r.text = r.text.replace("107 tests", "109 tests")
    prs.save(str(path))
    print("notes written:", path, len(prs.slides), "slides")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DECK)
