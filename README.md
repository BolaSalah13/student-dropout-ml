# Student Dropout Risk

Which students are about to drop out, and can we see it early enough to help them?

This is a machine learning project on real data from a higher-education institution: 4,424 students,
36 facts known at enrolment or after each semester, and one outcome per student (dropped out, still
enrolled, graduated). The notebook trains and evaluates two models, reports honest numbers, and ends
with the factors that actually drive the risk.

![Outcome of the 4,424 students](figures/01_target_distribution.png)

## The problem, in plain words

An education programme spends money on every student it admits. When a student drops out, the money
is gone, the student loses the year, and the programme loses the result it promised its funder.

The usual way to handle this is to notice too late. The programme director looks at the end-of-year
report, sees that 32% of the cohort left, and can only ask what happened.

This project asks the reverse question: at a point in the year where something can still be done,
which students carry the most risk? Not a label for a report, a phone call list. The output the
programme can use is a ranked list of students, most at risk first, with the reasons the model used.

## What I found

1. **Two administrative facts are stronger than anything else on the enrolment form.** Students whose
   tuition fees were not up to date dropped out at **86.6%**, against 24.7% for the rest. Students
   with a debt to the institution: **62.0%** against 28.3%. Students on a scholarship: **12.2%**
   against 38.7%.
2. **Academic progress is the model's main signal.** Units passed and average grade, in each
   semester, carry most of the predictive weight. Family background and demographics contribute
   little once academic progress is in the model.
3. **The model can rank students well enough to be useful.** On students it never saw during
   training, the dropout class reaches a ROC-AUC of **0.901**. Of the 100 students it flags as
   highest risk, **99 actually dropped out**.
4. **Early warning costs accuracy, and it is still worth it.** Dropping every second-semester feature
   (the ones that only exist after the year ends) lowers the dropout ROC-AUC from 0.901 to **0.878**
   and recall from 0.704 to 0.690. That small loss is the price of being able to act in time.

## The data

UCI Machine Learning Repository, dataset 697, *Predict Students' Dropout and Academic Success*
(Realinho, Vieira, Neto & Vieira, 2021): <https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success>

| | |
|---|---|
| Rows | 4,424 students |
| Raw features | 36 |
| Label | `Dropout` 1,421 (32.1%) · `Enrolled` 794 (17.9%) · `Graduate` 2,209 (49.9%) |
| Known at enrolment | course, application route, previous qualification, admission grade, age, gender, scholarship, debt, tuition status, family occupation and qualification |
| Known after each semester | units enrolled / credited / evaluated / approved, average grade, units passed without evaluation |
| Macro context | unemployment rate, inflation, GDP growth for the year |

The file `data/data.csv` is the original download, unchanged. Columns are separated by `;`.

## How it works

1. **Load and inspect.** Target distribution, and dropout rate against three yes/no facts
   (debt, tuition status, scholarship).
2. **Prepare.** One-hot encode the nine columns that hold category *codes* (course 171 is not "more"
   than course 9254), leaving 238 model features. Stratified 75/25 train/test split. Standard scaler
   fitted on the training rows only, so the test rows stay unseen.
3. **Baseline.** Logistic regression with `class_weight="balanced"`. Simple, fast, hard to fool.
4. **Stronger model.** Random forest, 300 trees, `min_samples_leaf=5`, `balanced_subsample`. It
   captures the interactions a linear model cannot: failing the first semester *and* owing money is
   worse than either one alone.
5. **Evaluate.** Accuracy, precision and recall per class, confusion matrix, ROC-AUC for the dropout
   class. The imbalance is handled with class weights, not with resampling, so no student is
   duplicated or thrown away.
6. **Interpret.** Random forest feature importance, translated into plain words.
7. **Stress-test the timing.** Retrain without any second-semester feature and compare.
8. **Turn it into a worklist.** Reframe as one yes/no question ("will this student drop out?"), rank
   the test students by risk, and measure the hit rate at the top of the list.

Everything runs in `student_dropout_ml.ipynb` in about ten seconds. All numbers quoted here are
written by the notebook into `metrics.json`, so nothing in this README is typed by hand.

## Results

Held-out test set: 1,106 students (355 dropouts, 199 enrolled, 552 graduates).

| Model | Accuracy | Precision (dropout) | Recall (dropout) | ROC-AUC (dropout) |
|---|---|---|---|---|
| Logistic regression (baseline) | 0.718 | 0.805 | 0.699 | 0.891 |
| **Random forest** | **0.750** | **0.812** | **0.704** | **0.901** |
| Random forest, no second-semester data | 0.716 | 0.740 | 0.690 | 0.878 |

Per class, random forest:

| Class | Precision | Recall | What it means |
|---|---|---|---|
| Dropout | 0.812 | 0.704 | Of the students it flags, 81% really drop out; it catches 70% of all dropouts |
| Enrolled | 0.465 | 0.593 | Weakest class: these students look like graduates so far |
| Graduate | 0.847 | 0.835 | Reliable |

![Confusion matrices](figures/03_confusion_matrices.png)

![ROC curve for the dropout class](figures/04_roc_dropout.png)

### The worklist version

Reframed as a single yes/no question, the dropout risk model reaches **ROC-AUC 0.898**. Sorted by
predicted risk, on the 1,106 test students:

| Group | Actual dropout rate |
|---|---|
| All test students | 32.1% |
| 100 highest-risk students | 99.0% |
| 200 highest-risk students | 92.0% |

A support team that can make 100 calls would spend almost none of them on students who were going to
stay anyway. That is the practical case for the model.

**Why the top of that list looks too good:** this dataset makes late dropout quite visible. 870
students passed **zero** units in the second semester, and 83.6% of them dropped out. A model given
second-semester results can spot those students almost perfectly. The first-semester-only model is
the honest test of early warning, and it is the one to trust for a real intervention.

## What drives the risk

![Top drivers](figures/05_feature_importance.png)

| Rank | Feature | Importance | In plain words |
|---|---|---|---|
| 1 | Curricular units 2nd sem (approved) | 15.5% | How many second-semester units the student actually passed |
| 2 | Curricular units 2nd sem (grade) | 11.3% | Second-semester average grade |
| 3 | Curricular units 1st sem (approved) | 9.6% | How many first-semester units the student passed |
| 4 | Curricular units 1st sem (grade) | 7.3% | First-semester average grade |
| 5 | Curricular units 2nd sem (evaluations) | 5.4% | How many second-semester assessments they sat |
| 6 | Tuition fees up to date | 5.1% | Whether the fees are paid |
| 7 | Curricular units 1st sem (evaluations) | 4.5% | How many first-semester assessments they sat |
| 8 | Age at enrollment | 3.7% | Age when they enrolled |
| 9 | Admission grade | 3.0% | Grade they entered with |
| 10 | Previous qualification (grade) | 2.6% | Grade of their previous qualification |

Feature importance says what the model leans on, not what causes dropout. A student who stops sitting
assessments is both a signal and a consequence, and this data cannot separate the two.

## Honest limitations

- **One institution, in Portugal, cohorts pooled.** The numbers describe that population. A different
  programme will have different base rates, and the model must be retrained on its own data.
- **The label is the outcome, not the reason.** "Dropout" here means the student did not re-enrol.
  Nothing in the data says why.
- **Second-semester features arrive too late to intervene.** The first-semester-only model exists for
  that reason, and it is the realistic version.
- **A single train/test split.** The numbers move by a point or two with a different seed. Cross
  validation would give tighter ranges; it is listed under next steps.
- **`Enrolled` is a moving target.** Those students had not finished yet when the data was frozen, so
  the class is partly censored and the model handles it worst.
- **No causal claim.** The model ranks risk. It does not say that paying a student's fees would keep
  them enrolled.

## How to run it

Unzip the project folder (or `git clone` it once it is on GitHub), then:

```bash
cd student-dropout-ml

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

jupyter notebook student_dropout_ml.ipynb
```

Run the notebook from the project root so `data/data.csv` and `figures/` resolve. Running it
regenerates `figures/*.png` and `metrics.json`.

To reproduce the numbers without opening Jupyter:

```bash
jupyter nbconvert --to notebook --execute --inplace student_dropout_ml.ipynb
cat metrics.json
```

## What I would do next

1. **Tune the cut-off, not just the model.** A phone call costs staff time; a missed dropout costs a
   student. Set the threshold from those two costs instead of using 0.5.
2. **Cross-validate** (5-fold, stratified) to report a mean and a range instead of one split.
3. **Explain each flagged student, not just the model.** SHAP values would let an advisor see why
   *this* student is on the list, which is what makes a call possible.
4. **Build the mid-year version properly.** Only features available before the second semester, and
   predict from semester-1 results in month four, not month ten.
5. **Treat `Enrolled` as censored.** Survival analysis (time to dropout) fits the real question
   better than a 3-class classifier.
6. **Retrain each year on the institution's own cohorts** and monitor drift: last year's patterns
   are not this year's.

## Repository layout

```
student-dropout-ml/
├── student_dropout_ml.ipynb   # the whole analysis, executed, with outputs
├── data/
│   ├── data.csv               # original UCI file, unmodified
│   └── README.md              # source and citation
├── figures/                   # generated by the notebook
├── metrics.json               # every number quoted above, written by the notebook
├── requirements.txt
└── README.md
```

## Pushing this to GitHub

Create an empty repository first: <https://github.com/new>, name it `student-dropout-ml`, set it to
Public, and **do not** tick "Add a README file" (this one already exists).

Then, from inside the project folder:

```bash
git init
git add .
git commit -m "Student dropout risk: EDA, baseline and random forest"
git branch -M main
git remote add origin https://github.com/BolaSalah13/student-dropout-ml.git
git push -u origin main
```

If git asks who you are:

```bash
git config --global user.name "Bola Salah"
git config --global user.email "your-email@example.com"
```

If you created the repository with a README by mistake, pull it in before pushing:

```bash
git pull --rebase origin main
git push -u origin main
```

## Dataset citation

Realinho, V., Vieira, M., Neto, C., & Vieira, J. (2021). *Predict Students' Dropout and Academic
Success* [Dataset]. UCI Machine Learning Repository.
<https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success>
