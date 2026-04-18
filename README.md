# ML Job Role → Skills Predictor

Overview

This project predicts the **most relevant job role** based on user input and displays the **required skills** for that role.
It uses **Natural Language Processing (NLP)** techniques to handle partial, vague, or incorrect inputs and still find the closest matching job role.

Features
* Accepts flexible user input (e.g., "data job", "backend dev")
* Uses **TF-IDF Vectorization** for text processing
* Applies **Cosine Similarity** to find the best match
* Displays:
  * Matched Job Role
  * Required Skills
  * Confidence Score
* Works in a continuous loop for multiple queries

Technologies Used
* Python
* Pandas
* Scikit-learn
  * TfidfVectorizer
  * Cosine Similarity

Dataset
A custom dataset (`data.csv`) containing:
* Job Roles
* Associated Skills
Example:
Role,Skills
Data Scientist,python sql pandas machinelearning statistics
Backend Developer,java spring boot api database

How to Run

1. Install dependencies:
pip install pandas scikit-learn

2. Run the program:
python main.py

Example
**Input:**
data job
**Output:**

Best Match: Data Scientist
Required Skills: python, sql, pandas, machinelearning, statistics
Confidence: 78.45%

Future Improvements

* Expand dataset with more job roles
* Add web interface (Streamlit)
* Improve matching using advanced NLP models (BERT)
* 
Author
Nithiya Kumaran R
