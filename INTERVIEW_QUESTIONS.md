# Interview Questions – Task 1

Where I could, I answered with what actually happened in this dataset.

### 1. What are the different types of missing data?
- **MCAR (Missing Completely At Random):** the missing values have nothing to do with any data. Example: a form page lost at random.
- **MAR (Missing At Random):** the missing values depend on *other* columns we can see. In Titanic, Age is missing for 28% of 3rd class but only 6% of 2nd class, so it depends on Pclass.
- **MNAR (Missing Not At Random):** the missing values depend on the missing value itself. Example: people with very high incomes skip the income question.

This matters because dropping rows or filling with a plain mean only works well for MCAR. For MAR, fill using the related columns. That's why I filled Age using each passenger's title.

### 2. How do you handle categorical variables?
- **Two categories** (Sex) → 0/1.
- **Ordered categories** (Pclass 1 < 2 < 3, or low/medium/high) → label or ordinal encoding, which keeps the order.
- **Unordered categories** (Embarked, Title) → one-hot encoding.
- **Many categories** (like Ticket or Cabin numbers) → group rare values, pull out a part of the value (Deck from Cabin), or use frequency or target encoding.
- **Rare categories** → merge them into "Rare". I did this for titles like Col, Major and Countess.

### 3. Normalization vs standardization?
- **Normalization (Min-Max):** `(x - min) / (max - min)` puts values between 0 and 1. One extreme value squashes all the others together.
- **Standardization (Z-score):** `(x - mean) / std` gives mean 0 and standard deviation 1. There's no fixed range, and outliers affect it less.
- Use normalization when you need a fixed range, for example image pixels or neural networks. Standardization is the safer default for linear models, SVM, KNN and PCA.
- Tree models (Decision Tree, Random Forest) don't need either one.

### 4. How do you detect outliers?
- **Visually:** boxplots, histograms and scatter plots.
- **IQR rule:** anything below Q1 - 1.5×IQR or above Q3 + 1.5×IQR.
- **Z-score:** |z| > 3. This works best when the data is roughly normal.
- **Model-based** (for many columns at once): Isolation Forest, DBSCAN, Local Outlier Factor.

Detecting an outlier is only half the job. Next you check whether it's an **error** (fix or delete it) or a **real rare value** (keep it, cap it or transform it). In Titanic, the high Fares were real 1st-class tickets.

### 5. Why is preprocessing important in ML?
- Most models can't handle missing values or text, so the data has to be numbers.
- Features on very different scales (Fare up to 512, Parch up to 6) push distance-based and gradient-based models toward the big numbers.
- Bad choices bring in bias (deleting real outliers) or leakage (scaling before the train/test split).
- Better input usually helps more than a better model: "garbage in, garbage out".

### 6. One-hot encoding vs label encoding?
- **Label encoding:** each category gets a number (C=0, Q=1, S=2). It uses only one column, but the model will think S > Q > C. Fine for ordered categories and for tree models.
- **One-hot encoding:** one 0/1 column per category. It implies no order, but it adds many columns when a category has lots of values. Drop one column (`drop_first`) to avoid perfectly correlated columns in linear models.

### 7. How do you handle data imbalance?
- **Check it first.** Titanic is 38% survived / 62% died, which is only mild.
- **Split with `stratify=y`** so train and test have the same ratio. I did this.
- **Use better metrics:** precision, recall, F1 and ROC-AUC instead of only accuracy.
- **Resample:** oversample the minority class (SMOTE) or undersample the majority. Only do this on the training data, never the test data.
- **Class weights:** `class_weight='balanced'` in most sklearn models.
- **Change the decision threshold** instead of using 0.5.

### 8. Can preprocessing affect model accuracy?
Yes, and I measured it here. The same Logistic Regression model got:
- 79.5% with basic preprocessing
- 78.6% after deleting outliers
- 82.5% with title-based imputation, new features, capping and scaling

That's a 3-point gain without changing the model. Preprocessing can also make a model *look* better than it is. Leakage (fitting the scaler on all the data) or deleting hard rows gives scores that won't hold up on new data.
