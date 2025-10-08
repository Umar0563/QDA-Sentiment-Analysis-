\# Methodology



\### Data Preprocessing

\- \*\*Dataset\*\*: Amazon Books reviews dataset

\- \*\*Missing Values\*\*: Removed rows with missing review text or sentiment labels

\- \*\*Text Cleaning\*\*: Basic text preprocessing for review content



\### Feature Engineering

\- \*\*TF-IDF Vectorization\*\*: Converted text reviews to numerical features using `TfidfVectorizer` with `max\_features=1000`



\### Model Implementation

\- \*\*Quadratic Discriminant Analysis (QDA)\*\*: Chosen for class-specific covariance modeling

\- \*\*Train-Test Split\*\*: 71% training, 29% testing with `random\_state=42`



\### Performance on Books Data

\- \*\*Accuracy\*\*: 48.28%

\- \*\*Precision\*\*: 0.22 (Negative) / 0.91 (Positive)

\- \*\*Recall\*\*: 0.80 (Negative) / 0.42 (Positive)

\- \*\*F1-Score\*\*: 0.35 (Negative) / 0.57 (Positive)

