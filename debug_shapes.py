import joblib
import os
import xgboost as xgb

def check_models():
    print("Loading vectorizer...")
    try:
        vectorizer = joblib.load('tfidf_vectorizer.pkl')
        # Create a dummy input to check output shape
        dummy_input = ["test"]
        transformed_input = vectorizer.transform(dummy_input)
        print(f"Vectorizer produces feature shape: {transformed_input.shape[1]}")
    except Exception as e:
        print(f"Error loading vectorizer: {e}")
        return

    models = {
        "XGBoost": "xgb_model.pkl",
        "Logistic Regression": "logistic_regression_model.pkl",
        "Decision Tree": "decision_tree_model.pkl",
        "Bernoulli Naive Bayes": "bernoulli_naive_bayes_model.pkl"
    }

    print("\nChecking models...")
    for name, filename in models.items():
        if not os.path.exists(filename):
            print(f"[{name}] File not found: {filename}")
            continue
            
        try:
            model = joblib.load(filename)
            print(f"[{name}] Model loaded successfully.")
            
            # Try to predict to trigger shape mismatch or check attributes if possible
            try:
                # Some models expose n_features_in_
                if hasattr(model, 'n_features_in_'):
                    print(f"    Expected features: {model.n_features_in_}")
                # For XGBoost (sklearn wrapper)
                elif hasattr(model, 'get_booster'):
                     print(f"    Expected features: {model.get_booster().num_features()}")
                # Try prediction to be sure
                model.predict(transformed_input)
                print(f"    Compatibility Check: PASSED")
            except Exception as e:
                print(f"    Compatibility Check: FAILED - {e}")

        except Exception as e:
            print(f"[{name}] Error loading/inspecting model: {e}")

if __name__ == "__main__":
    check_models()
