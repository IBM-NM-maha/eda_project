import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ------------------------------------------------------------------
# Problem statement
# Which factors (study hours, attendance, assignment score, department)
# are associated with student marks?
# ------------------------------------------------------------------

# ---------- Load data ----------
# Replace 'students.csv' with your dataset file.
# Expected columns: Department, StudyHours, Attendance, AssignmentScore, Marks
if os.path.exists('students.csv'):
    df = pd.read_csv('students.csv')
else:
    # Small sample dataset so the script runs for practice
    rng = np.random.default_rng(42)
    n = 30
    df = pd.DataFrame({
        'Department': rng.choice(['CSE', 'ECE', 'MECH', 'CIVIL'], n),
        'StudyHours': rng.integers(1, 10, n),
        'Attendance': rng.integers(60, 100, n),
        'AssignmentScore': rng.integers(50, 100, n),
    })
    df['Marks'] = (30 + 3 * df['StudyHours'] + 0.3 * df['Attendance']
                   + 0.2 * df['AssignmentScore'] + rng.normal(0, 5, n)).round().clip(0, 100)

# ==================================================================
# TASK 1: Inspect the data
# ==================================================================
print(df.head())
print('Shape:', df.shape)
print(df.info())
print('Missing values:\n', df.isnull().sum())
print('Duplicates:', df.duplicated().sum())
print(df.describe())

# ==================================================================
# TASK 2: Visualize the data
# ==================================================================
# 1. Histogram of Marks
plt.figure(figsize=(6, 4))
plt.hist(df['Marks'], bins=5, edgecolor='black')
plt.title('Distribution of Student Marks')
plt.xlabel('Marks'); plt.ylabel('Students')
plt.tight_layout()
plt.savefig('hist_marks.png', dpi=150)
plt.show()

# 2. Bar chart: average Marks by Department
avg_marks = df.groupby('Department')['Marks'].mean()
print(avg_marks)
plt.figure(figsize=(6, 4))
avg_marks.plot(kind='bar', edgecolor='black')
plt.title('Average Marks by Department')
plt.xlabel('Department'); plt.ylabel('Average Marks')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('bar_avg_marks_dept.png', dpi=150)
plt.show()

# 3. Scatter plot: StudyHours vs Marks
plt.figure(figsize=(6, 4))
plt.scatter(df['StudyHours'], df['Marks'])
plt.title('Study Hours vs Marks')
plt.xlabel('Study Hours'); plt.ylabel('Marks')
plt.tight_layout()
plt.savefig('scatter_hours_marks.png', dpi=150)
plt.show()

# 4. Box plot of Marks
plt.figure(figsize=(6, 4))
plt.boxplot(df['Marks'], vert=False)
plt.title('Box Plot of Marks')
plt.xlabel('Marks')
plt.tight_layout()
plt.savefig('box_marks.png', dpi=150)
plt.show()

# ==================================================================
# TASK 3: Relationships and findings
# ==================================================================
print(df[['StudyHours', 'Attendance', 'AssignmentScore', 'Marks']].corr())

print(df.groupby('Department')['Marks']
        .agg(['count', 'mean', 'median']))

# Unusual observations (IQR rule on Marks)
q1, q3 = df['Marks'].quantile([0.25, 0.75])
iqr = q3 - q1
outliers = df[(df['Marks'] < q1 - 1.5 * iqr) | (df['Marks'] > q3 + 1.5 * iqr)]
print('Potential outliers:\n', outliers)

# ==================================================================
# Findings (edit after looking at YOUR outputs)
# ==================================================================
# Finding 1: StudyHours has a ___ correlation (r = __) with Marks.
# Finding 2: Attendance is ___ associated with Marks (r = __).
# Finding 3: Department ___ has the highest average marks (__), ___ the lowest.
# Limitation: The sample is small, so conclusions are not generalizable;
#             correlation does not imply causation.
# Conclusion: ...