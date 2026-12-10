# CIT470/471 — Fundamentals of Data Mining: Teaching Materials

Open teaching materials for an undergraduate data mining course (course codes
**CIT470 / CIT471**), covering the full pipeline from data understanding to
association analysis, clustering, anomaly detection, ethics, and modern
advanced topics — with worked numerical examples, original diagrams, and
executable Python exercises.

## Repository structure

| Folder | Contents |
|---|---|
| `01_Lecture_Notes/` | Beamer sources (`.tex`) and compiled slides (`.pdf`) for every lecture session, with figures and the Python scripts that produce them. |
| `02_Laboratory_Exercises/` | Full lab manual, hands-on practical sessions, exercise handouts, numerical workbooks, and practice quizzes. |
| `03_Datasets/` | Pointers to the public datasets used in labs (UCI, Our World in Data). Datasets are not redistributed; download them from the cited sources. |
| `04_Mini_Projects/` | Suggested mini-project briefs drawn from the course case studies. |
| `05_Reference_Materials/` | Textbook and reading references used across the course. |

## Lecture sessions

1. **Session 01 — Introduction to Data Mining**
2. **Session 02 — The Data Mining Process**
3. **Session 03 — Data Quality and Preprocessing**
4. **Session 04 — Descriptive Statistics**
5. **Session 05 — Classification I (k-NN, Naive Bayes, Logistic Regression)**
6. **Session 06 — Classification II (Neural Networks, SVM, Ensembles, XAI)**
7. **Session 07 — Association Analysis-Part A (Apriori, FP-Growth)**
8. **Session 08 — Association Analysis-Part B (Apriori, FP-Growth)**
9. **Session 09 — Clustering (K-means, Hierarchical, DBSCAN, Grid-based)**
10. **Session 10 — Anomaly Detection**
11. **Session 11 — Social and Ethical Issues (Privacy, Bias, Fairness, GDPR, Sustainability)**
12. **Session 12 — Advanced Topics (Big Data, Deep Learning, IoT, Future Trends)**

## Building the slides

Each `.tex` file compiles with `pdflatex` (two passes recommended):

```bash
cd 01_Lecture_Notes/Session_01_Introduction
pdflatex data_mining_wk1.tex
pdflatex data_mining_wk1.tex
```


## Educational Purpose and Acknowledgement

The materials in this repository are provided strictly for educational and
teaching purposes to support students, educators, and individuals interested
in learning Data Mining, including Anomaly Detection.

If you find these resources useful in your learning journey, you are welcome
to follow my academic and professional updates on LinkedIn. If you use this
course content to support your learning or professional development, I would
appreciate it if you acknowledged or mentioned this learning resource on your
LinkedIn profile.

Please respect the original authorship and provide appropriate attribution
whenever you reuse, share, or adapt these materials.

Happy Learning!

## Datasets used (download from source)

- UCI Bike Sharing Dataset — `https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset`
- UCI Appliances Energy Prediction — `https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction`
- UCI Air Quality — `https://archive.ics.uci.edu/dataset/360/air+quality`
- Our World in Data, Electricity carbon intensity — `https://ourworldindata.org/grapher/electricity-mix`
