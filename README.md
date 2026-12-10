# Task 1 – Data Cleaning & Preprocessing (Titanic)

Elevate Labs AI & ML Internship – Task 1

I cleaned the Titanic dataset (891 passengers) and made it ready for a model. I didn't just follow the 5 steps in the guide one by one. I checked each step against the data first, and in two places (outliers and missing Cabin) the data told me to do something different.

## Files

| File | What it is |
|---|---|
| `Task1_Data_Cleaning_Preprocessing.ipynb` | Main notebook. All code and outputs, step by step |
| `data/titanic_raw.csv` | Original dataset |
| `data/titanic_clean_train.csv`, `data/titanic_clean_test.csv` | Final cleaned data (80/20 split) |
| `images/` | Charts saved from the notebook |
| `INTERVIEW_QUESTIONS.md` | My answers to the 8 interview questions |

## What I did

1. **Explored the data.** Age is 20% missing, Cabin is 77% missing and Embarked is missing in 2 rows. Fare is very skewed: median ~14, max 512, and 15 tickets cost 0.
2. **Checked if the missing values were random.** They aren't. Age is missing for 28% of 3rd class but only 6% of 2nd class. Cabin is recorded for 82% of 1st class but only 2% of 3rd class.
3. **Extracted features:** Title from Name (Mr/Mrs/Miss/Master/Rare), FamilySize, IsAlone, HasCabin, Deck and FreeTicket.
4. **Split into train and test before filling or scaling anything,** so the test data doesn't leak into the fill values.
5. **Filled the missing values:**
   - Age: median age per title. "Master" means a young boy (median 3.5), so filling him with the overall median of 28 is wrong.
   - Cabin: replaced by `HasCabin` and `Deck`. Passengers with a recorded cabin survived 67% of the time, against 30% for everyone else.
   - Embarked: the most common port.
6. **Encoded the categories.** Sex became 0/1. Embarked, Title and Deck were one-hot encoded with `drop_first`. Pclass stayed as a number because its order means something.
7. **Handled outliers.** The IQR rule flags 91 Fare values in the training data. 81 of them are 1st class, and they survived 70% of the time against 34% for the rest. These are real passengers, not errors, so I **capped** the values (after a log transform) instead of deleting the rows.
8. **Standardized** the continuous columns with StandardScaler, fit on the training data only.

## Does preprocessing matter? (tested, not assumed)

I trained the same Logistic Regression on 4 versions of the data and scored each with 5-fold cross-validation:

| Version | CV accuracy | Rows |
|---|---|---|
| Basic (global median, Cabin dropped) | 79.5% | 712 |
| Basic + delete outliers | 78.6% | 597 |
| My pipeline but delete outliers | 80.2% | 597 |
| **My pipeline (cap outliers)** | **82.5%** | 712 |

On the held-out test set, the final version scored **83.2%**.

Deleting outliers made results *worse* and threw away 16% of the training rows.

![comparison](images/05_preprocessing_comparison.png)

## How to run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook Task1_Data_Cleaning_Preprocessing.ipynb
```

## What I learned

The steps in the guide are a good checklist, but each one needs checking against the actual data. Following "remove outliers" blindly would have deleted most of the richest passengers, who are the group with the highest survival rate.
