# Copyright & Content Audit Report

Audit date: 3 December 2026 (revised: figure policy updated; repo licensed Apache-2.0 by owner)
Scope: all teaching materials in `CIT471_Sumant_LU` (11 lecture decks, 1 lab
manual, 7 exercise/practical documents, associated figures and scripts).
Originals were **not modified**; every cleaned copy lives in `GitHub_Ready/`.

## Summary

| Item | Count |
|---|---|
| LaTeX sources cleaned and compiled | **20 / 20** |
| Institution logos removed | 24 files (`lu_logo1.jpg` in every source folder) |
| Third-party online figures retained **with "Figure Ref: Online" footnotes** | 68 include instances |
| Original instructor-generated figures kept | 47 PNG files + 7 generator scripts |
| Compiled PDFs shipped (rebuilt from cleaned sources) | 20 |
| Sourceless legacy PDFs excluded | 3 |

## 1. Institutional branding — REMOVED

- `lu_logo1.jpg` deleted from all copies; all `\titlegraphic` logo blocks and
  `\centerlogo`/`\leftlogo`/`\rightlogo` definitions removed.
- Text branding removed: "Liwa University" title-page strings, "Information
  Technology Department" institute lines, institutional `rhead` headers.
- Internal colour identifiers renamed (`LiwaNavy`→`CourseNavy`,
  `LiwaLight`→`CourseLight`, `LiwaGoldDark`→`CourseGoldDark`,
  `LiwaGold`→`CourseGold`).
- "Blackboard" administrative references generalised to
  "the course learning platform".
- Course codes **CIT470/CIT471 preserved** everywhere (also standardised where
  a deck said only "CIT471").

## 2. Sensitive information — REMOVED

- Instructor office number (W1009/E1009), institutional e-mail address
  (`@lu.ac.ae`), and office-hours strings removed from all title pages,
  "About the instructor" frames, and closing frames. The instructor name is
  retained on title pages for academic attribution; remove it in
  `README.md`/`\author{}` if not desired.
- No student names, IDs, grades, or submissions exist in this material set
  (assessment files are kept outside this repository copy).
- No `\note{}` speaker notes are present in any deck.
- Practice-quiz solutions (`CIT470_471_quiz2_practice_with_solutions.*`) are
  retained because they are student-facing practice material — **flagged for
  owner review** in case quiz solution keys should not be public.
- Legacy commented-out draft blocks that referenced other institutions or
  workshops (DIAT, SUAD, Thinkbio, CAIMS, MDSAI course) were removed.

## 3. Copyright audit — figures (updated policy)

**Figure policy (revised at owner's request):** third-party figures taken
from publicly available online sources are **retained in the decks** so the
teaching visuals are complete. Every slide containing such a figure carries a
bottom-of-slide footnote — **"Figure Ref: Online"** — implemented via the
`\onlinefig` macro (68 instances across Sessions 05–11). Instructor-generated
figures (47 matplotlib PNGs reproducible from the 7 shipped generator
scripts, plus all native TikZ diagrams) need no footnote.

**Flagged for manual review:**
- The "Figure Ref: Online" footnote is a *provenance marker*, not a licence.
  Before final release, either (a) replace the marked figures with original
  or openly-licensed equivalents, or (b) add precise source links in place of
  the generic footnote. Ownership of the original images remains with their
  creators.
- `wk4_session4/data_mining_wk4.pdf` — compiled PDF with **no LaTeX source**
  (excluded; rebuild the source to publish).
- `wk9_session9/exercise_clustering.pdf` — compiled PDF with no source
  (excluded).
- `exercises_for_students/CIT470_471_quiz2_practice_exercise_for_BL.pdf` —
  compiled PDF with no source; purpose of "BL" variant unknown (excluded).

## 4. Standardisation applied

- Consistent course title block on every deck:
  `CIT470/471 — Fundamentals of Data Mining`, session subtitle preserved.
- Consistent author/institute metadata (`CIT470/471`, "Fall Semester 2026").
- All 20 documents recompile cleanly with `pdflatex`; build artefacts
  (`.aux/.log/.out/.toc/...`) are not shipped.
- Technical content — definitions, equations, worked examples, Python code,
  exercises, learning objectives — preserved verbatim.

## 5. Files ready for publication

Everything under `GitHub_Ready/` except the flagged items above:

- `01_Lecture_Notes/Session_01 … Session_12` (11 session folders, 20 sources
  incl. the Naive Bayes deck, with compiled PDFs, figures and generator
  scripts)
- `02_Laboratory_Exercises/` — Lab Manual, Anomaly-Detection practical,
  Association-Rules handout, Clustering exercises, ANN numerical workbook,
  Practice quizzes (3 documents)
- `03_Datasets/README.md`, `04_Mini_Projects/README.md`,
  `05_Reference_Materials/REFERENCES.md`, `README.md`

## 6. Excluded from publication

| File | Reason |
|---|---|
| `wk4_session4/data_mining_wk4.pdf` | No LaTeX source; contains branding |
| `wk9_session9/exercise_clustering.pdf` | No LaTeX source |
| `exercises_for_students/…quiz2…for_BL.pdf` | No LaTeX source; purpose unclear |
| all `lu_logo1.jpg`, `.aux/.log/.toc/...` artefacts | Branding / build outputs |
| unreferenced legacy images in week folders | Not cited by any shipped source |
