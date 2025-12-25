import pandas as pd
import numpy as np

# Settings
NUM_ROWS = 2000
OUTPUT_FILE = "dataset.csv"
np.random.seed(42)  # For reproducible results

def generate_data():
    print(f"Generating {NUM_ROWS} student records...")
    
    # 1. Basic Lifestyle Features
    # Normal distribution for study hours (avg 4 hours, std dev 2)
    study_hours = np.clip(np.random.normal(loc=4, scale=2, size=NUM_ROWS), 0, 12)
    
    # Normal distribution for sleep (avg 7 hours, std dev 1.5)
    sleep_hours = np.clip(np.random.normal(loc=7, scale=1.5, size=NUM_ROWS), 3, 10)
    
    # 2. Status Features (Binary 0/1)
    # 30% of students are employed
    is_employed = np.random.choice([0, 1], size=NUM_ROWS, p=[0.7, 0.3])
    
    # 10% are retaking the course
    is_retaking = np.random.choice([0, 1], size=NUM_ROWS, p=[0.9, 0.1])
    
    # 80% want higher education
    wants_higher_edu = np.random.choice([0, 1], size=NUM_ROWS, p=[0.2, 0.8])
    
    # 3. Academic Features (Correlated with lifestyle)
    # Midterm (0-20): Better study/sleep/motivation -> higher score
    base_midterm = np.random.normal(12, 3, NUM_ROWS)
    midterm_grade = (
        base_midterm 
        + (study_hours * 0.5) 
        - (is_employed * 1.5) 
        + (wants_higher_edu * 1.0)
    )
    midterm_grade = np.clip(midterm_grade, 0, 20)

    # Assignments (0-5): High correlation with study time
    base_assignments = np.random.normal(3, 1, NUM_ROWS)
    assignments_completed = (
        base_assignments 
        + (study_hours * 0.2) 
        + (wants_higher_edu * 0.5)
    )
    assignments_completed = np.clip(np.round(assignments_completed), 0, 5)

    # Quiz Grade (0-10)
    base_quiz = np.random.normal(6, 2, NUM_ROWS)
    quiz_grade = (
        base_quiz 
        + (study_hours * 0.3) 
        - (is_retaking * 1.0) # Retakers might struggle slightly
    )
    quiz_grade = np.clip(quiz_grade, 0, 10)

    # 4. Calculate Final Grade (Target)
    # Formula: A weighted sum of all factors + some randomness
    # This ensures the AI can actually find a pattern.
    final_grade = (
        (midterm_grade * 2.5) +       # Midterm is very important
        (quiz_grade * 2.0) +          # Quiz is important
        (assignments_completed * 4) + # Assignments add up
        (study_hours * 1.5) +         # Extra credit for hard work
        (sleep_hours * 0.5) +         # Small bonus for good sleep
        (wants_higher_edu * 2.0) -    # Motivation bonus
        (is_employed * 2.0) -         # Work penalty
        (is_retaking * 3.0) +         # Retake penalty
        np.random.normal(0, 3, NUM_ROWS) # Random noise
    )
    final_grade = np.clip(final_grade, 0, 100)

    # Create DataFrame
    df = pd.DataFrame({
        "study_hours": np.round(study_hours, 1),
        "sleep_hours": np.round(sleep_hours, 1),
        "is_retaking": is_retaking,
        "midterm_grade": np.round(midterm_grade, 1),
        "assignments_completed": assignments_completed.astype(int),
        "quiz_grade": np.round(quiz_grade, 1),
        "is_employed": is_employed,
        "wants_higher_edu": wants_higher_edu,
        "final_grade": np.round(final_grade, 1)
    })

    # Save
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"✅ Success! Created '{OUTPUT_FILE}' with {NUM_ROWS} rows.")
    print(df.head())

if __name__ == "__main__":
    generate_data()
