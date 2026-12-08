# Project 41 – Medical Data Analysis Using NumPy

## Overview

This project builds a patient health data analyzer using Python and NumPy.

It generates a synthetic dataset containing 1,000 patient records, cleans missing and invalid measurements, calculates BMI, analyzes health-related measurements, compares age groups, and creates statistical visualizations.

**All records are synthetic. This project is for programming and data-analysis education, not medical diagnosis.**

## Technologies Used

- Python
- NumPy
- Matplotlib
- CSV module

## Dataset Features

| Column | Description |
|---|---|
| Patient_ID | Unique patient identifier |
| Age | Patient age |
| Gender | Female or Male |
| Height_cm | Height in centimeters |
| Weight_kg | Weight in kilograms |
| Systolic_BP | Systolic blood pressure |
| Diastolic_BP | Diastolic blood pressure |
| Heart_Rate | Heart rate |

The dataset is generated automatically by the program.

## Features

1. Synthetic patient dataset generation.
2. CSV data loading.
3. Conversion of columns into NumPy arrays.
4. Missing and invalid value detection.
5. Median-based missing-value replacement.
6. BMI calculation.
7. Illustrative BMI categorization.
8. Age group analysis.
9. Statistical calculations.
10. Blood pressure flag counts using illustrative thresholds.
11. Data visualization.
12. Automated report generation.

## NumPy Concepts Practised

- `np.array()`
- `np.mean()`
- `np.median()`
- `np.std()`
- `np.percentile()`
- `np.isnan()`
- `np.where()`
- `np.select()`
- Boolean masking
- Array arithmetic
- Vectorized operations

## Project Structure

```text
Project41_Medical_Data_Analysis/
│
├── data/
│   └── patient_health.csv
│
├── outputs/
│   ├── cleaned_patient_data.csv
│   ├── bmi_distribution.png
│   ├── age_distribution.png
│   ├── bmi_by_age_group.png
│   ├── blood_pressure_distribution.png
│   └── medical_data_report.txt
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

```bash
python -m pip install -r requirements.txt
```

## Run the Project

```bash
python main.py
```

The program generates the synthetic dataset and saves the analysis results in the `outputs` folder.

## Learning Outcomes

Through this project, I practised using NumPy for data cleaning, numerical calculations, filtering, categorization, and statistical analysis.

I also learned how numerical data can be prepared and analyzed in a workflow relevant to data science and machine learning.

## Limitations

- The dataset is synthetic, not real patient information.
- The thresholds and categories are illustrative.
- The project does not diagnose medical conditions or provide medical advice.

## Project Status

Project 41 – Medical Data Analysis Using NumPy.