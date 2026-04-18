import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

print("=== ML Job Role → Skills Predictor ===")

# Load dataset
try:
    data = pd.read_csv("data.csv")
except:
    print("Error: data.csv not found")
    exit()

# Normalize roles
data["Role"] = data["Role"].str.lower()

# Train vectorizer on roles
vectorizer = TfidfVectorizer()
role_vectors = vectorizer.fit_transform(data["Role"])


while True:
    user_input = input("\nEnter job role (or type 'exit'): ").strip().lower()

    if user_input == "exit":
        print("Exiting...")
        break

    # Convert input to vector
    input_vector = vectorizer.transform([user_input])

    # Compute similarity
    similarity_scores = cosine_similarity(input_vector, role_vectors)[0]

    # Get best match
    best_index = similarity_scores.argmax()
    best_score = similarity_scores[best_index]

    # Get result
    matched_role = data.iloc[best_index]["Role"]
    skills = data.iloc[best_index]["Skills"]

    print("\nBest Match:", matched_role.title())
    print("Required Skills:", ", ".join(skills.split()))
    print(f"Confidence: {best_score * 100:.2f}%")