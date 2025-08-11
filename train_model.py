import numpy as np
import pandas as pd
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from imblearn.over_sampling import SMOTE
from collections import Counter
from model import MNARProcessor

def train_personality_model():
    """
    Complete training pipeline for personality prediction model
    """
    print("Starting personality prediction model training...")
    
    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)
    
    # Load and prepare data
    print("\n1. Loading data...")
    try:
        # Update this path to your actual data file location
        df = pd.read_csv('data/train.csv')  # Remove the Windows-specific path
        print(f"Data loaded successfully. Shape: {df.shape}")
        
        # Drop ID column if it exists
        if 'id' in df.columns:
            df = df.drop('id', axis=1)
            print("Dropped 'id' column")
            
    except FileNotFoundError:
        print("Error: train.csv not found. Please ensure your data file is in the 'data/' directory")
        print("Current working directory:", os.getcwd())
        return False
    except Exception as e:
        print(f"Error loading data: {e}")
        return False
    
    # Process data using MNAR processor
    print("\n2. Processing data with MNAR techniques...")
    processor = MNARProcessor()
    df_processed = processor.process_mnar_data(df)
    X, y = processor.prepare_for_modeling(df_processed)
    
    if y is None:
        print("Error: No target variable 'Personality' found in data")
        return False
    
    print(f"Features shape: {X.shape}")
    print(f"Target distribution:\n{pd.Series(y).value_counts()}")
    
    # Apply SMOTE for class balancing
    print("\n3. Applying SMOTE for class balancing...")
    smote = SMOTE(random_state=42)
    X_balanced, y_balanced = smote.fit_resample(X, y)
    
    print(f"After SMOTE - Features shape: {X_balanced.shape}")
    print(f"After SMOTE - Target distribution:\n{pd.Series(y_balanced).value_counts()}")
    
    # Split data
    print("\n4. Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_balanced, y_balanced,
        test_size=0.2,
        stratify=y_balanced,
        random_state=42
    )
    
    print(f"Training set size: {X_train.shape[0]}")
    print(f"Test set size: {X_test.shape[0]}")
    
    # Train model with hyperparameter tuning
    print("\n5. Training Random Forest with hyperparameter tuning...")
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [None, 10, 20],
        'min_samples_split': [2, 5]
    }
    
    rf = RandomForestClassifier(random_state=42)
    rf_grid = GridSearchCV(rf, param_grid, cv=5, scoring='f1_macro', n_jobs=-1, verbose=1)
    
    print("Starting grid search...")
    rf_grid.fit(X_train, y_train)
    
    best_rf = rf_grid.best_estimator_
    print(f"Best parameters: {rf_grid.best_params_}")
    print(f"Best cross-validation score: {rf_grid.best_score_:.4f}")
    
    # Evaluate model
    print("\n6. Evaluating model...")
    train_score = best_rf.score(X_train, y_train)
    test_score = best_rf.score(X_test, y_test)
    
    y_pred = best_rf.predict(X_test)
    f1_macro = f1_score(y_test, y_pred, average='macro')
    f1_weighted = f1_score(y_test, y_pred, average='weighted')
    
    print(f"Training accuracy: {train_score:.4f}")
    print(f"Test accuracy: {test_score:.4f}")
    print(f"F1-score (macro): {f1_macro:.4f}")
    print(f"F1-score (weighted): {f1_weighted:.4f}")
    
    print("\nDetailed classification report:")
    print(classification_report(y_test, y_pred))
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    # Feature importance analysis
    print("\n7. Feature importance analysis...")
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': best_rf.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("Top 10 most important features:")
    print(feature_importance.head(10))
    
    # Save models
    print("\n8. Saving models...")
    try:
        # Save the trained model
        pickle.dump(best_rf, open('models/model.pkl', 'wb'))
        print("✓ Model saved to models/model.pkl")
        
        # Save the processor
        pickle.dump(processor, open('models/processor.pkl', 'wb'))
        print("✓ Processor saved to models/processor.pkl")
        
        # Save feature importance for reference
        feature_importance.to_csv('models/feature_importance.csv', index=False)
        print("✓ Feature importance saved to models/feature_importance.csv")
        
    except Exception as e:
        print(f"Error saving models: {e}")
        return False
    
    # Test loading the saved models
    print("\n9. Testing saved models...")
    try:
        loaded_model = pickle.load(open('models/model.pkl', 'rb'))
        loaded_processor = pickle.load(open('models/processor.pkl', 'rb'))
        print("✓ Models loaded successfully")
        
        # Quick test prediction
        test_pred = loaded_model.predict(X_test[:5])
        print(f"✓ Test prediction successful: {test_pred}")
        
    except Exception as e:
        print(f"Error testing saved models: {e}")
        return False
    
    print("\n" + "="*50)
    print("MODEL TRAINING COMPLETED SUCCESSFULLY!")
    print("="*50)
    print(f"Final model accuracy: {test_score:.4f}")
    print(f"Final F1-score: {f1_macro:.4f}")
    print("Models saved in 'models/' directory")
    print("You can now run your Flask app!")
    
    return True

if __name__ == "__main__":
    success = train_personality_model()
    if not success:
        print("\nTraining failed. Please check the errors above.")
    else:
        print("\nTraining completed successfully!")