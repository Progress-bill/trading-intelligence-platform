import json
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from training import extract_features

DB_PATH = "feature_database.json"

def load_feature_db():
    """Loads the feature database from the JSON file."""
    try:
        with open(DB_PATH, 'r') as f:
            # Handle empty file
            content = f.read()
            if not content:
                return []
            return json.loads(content)
    except (FileNotFoundError, json.JSONDecodeError):
        return []

def save_feature_db(db):
    """Saves the feature database to the JSON file."""
    with open(DB_PATH, 'w') as f:
        json.dump(db, f, indent=4)

def add_feature_to_db(image_path, features):
    """Adds a new image feature vector to the database."""
    db = load_feature_db()
    
    # Convert numpy array to list for JSON serialization
    feature_list = features.tolist()
    
    # Avoid adding duplicates
    for entry in db:
        if entry["path"] == image_path:
            return

    db.append({"path": image_path, "features": feature_list})
    save_feature_db(db)

def find_most_similar(new_features):
    """
    Finds the most similar image in the database to the new features.
    Returns the path of the most similar image and the similarity score.
    """
    db = load_feature_db()
    if not db:
        return None, 0

    db_features = [np.array(entry["features"]) for entry in db]
    
    # Reshape new_features for cosine_similarity
    new_features_reshaped = new_features.reshape(1, -1)

    # Calculate cosine similarity
    similarities = cosine_similarity(new_features_reshaped, db_features)
    
    if similarities.size == 0:
        return None, 0

    # Find the highest similarity score
    max_similarity_index = np.argmax(similarities)
    max_similarity_score = similarities[0, max_similarity_index]

    # Convert to percentage
    similarity_percentage = max_similarity_score * 100

    most_similar_entry = db[max_similarity_index]
    
    return most_similar_entry["path"], similarity_percentage
