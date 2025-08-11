
import patch_imblearn  
from imblearn.over_sampling import SMOTE 
import numpy as np
import pandas as pd
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from imblearn.over_sampling import SMOTE
from collections import Counter


class MNARProcessor:
    """
    Professional MNAR (Missing Not At Random) data processor
    for personality prediction with strategic missing patterns
    """

    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.feature_columns = []

    def process_mnar_data(self, df):
        """
        Complete MNAR processing pipeline
        """
        df_processed = df.copy()

        # Step 1: Create missingness indicators (BEFORE any imputation)
        df_processed = self._create_missingness_indicators(df_processed)

        # Step 2: Strategic imputation for MNAR
        df_processed = self._strategic_imputation(df_processed)

        # Step 3: Label encoding
        df_processed = self._label_encode_categoricals(df_processed)

        # Step 4: Feature engineering
        df_processed = self._engineer_features(df_processed)

        # Step 5: Handle class imbalance info
        self._analyze_class_distribution(df_processed)

        return df_processed

    def _create_missingness_indicators(self, df):
        """
        Step 1: Create binary indicators for strategic missingness
        """
        print("Step 1: Creating missingness indicators...")

        # Social-centric features that introverts strategically skip
        social_features = [
            'Friends_circle_size', 'Going_outside', 'Post_frequency',
            'Social_event_attendance', 'Stage_fear'
        ]

        # Create individual missingness flags
        for feature in social_features:
            if feature in df.columns:
                df[f'{feature}_was_missing'] = df[feature].isnull().astype(int)
                print(f"  - {feature}_was_missing: {df[f'{feature}_was_missing'].sum()} missing values")

        # Create aggregated social avoidance score
        missing_cols = [f'{feat}_was_missing' for feat in social_features if feat in df.columns]
        df['social_avoidance_score'] = df[missing_cols].sum(axis=1)

        print(f"  - Social avoidance score distribution:")
        print(f"    {df['social_avoidance_score'].value_counts().sort_index()}")

        return df

    def _strategic_imputation(self, df):
        """
        Step 2: MNAR-aware imputation strategy
        Professional approach: Multiple strategies combined
        """
        print("\nStep 2: Strategic MNAR imputation...")

        # Strategy A: Create "Unknown/Avoided" category for categoricals
        categorical_features = ['Stage_fear', 'Drained_after_socializing']

        for feature in categorical_features:
            if feature in df.columns:
                # Add "Unknown" as explicit category
                df[feature] = df[feature].fillna('Unknown')
                print(f"  - {feature}: Filled {df[feature].isna().sum()} nulls with 'Unknown'")

        # Strategy B: Conservative imputation for numericals
        numerical_social = ['Friends_circle_size', 'Going_outside', 'Post_frequency', 'Social_event_attendance']

        for feature in numerical_social:
            if feature in df.columns:
                # Use introvert-typical values (25th percentile of introverts if available)
                if 'Personality' in df.columns:
                    introvert_data = df[df['Personality'] == 'Introvert'][feature]
                    if not introvert_data.empty:
                        fill_value = introvert_data.quantile(0.25)
                    else:
                        fill_value = df[feature].quantile(0.25)
                else:
                    fill_value = df[feature].quantile(0.25)

                missing_count = df[feature].isnull().sum()
                df[feature] = df[feature].fillna(fill_value)
                print(f"  - {feature}: Filled {missing_count} nulls with {fill_value:.2f} (introvert 25th percentile)")

        # Strategy C: Non-social features - use median
        non_social_numerical = ['Time_spent_Alone']
        for feature in non_social_numerical:
            if feature in df.columns and df[feature].isnull().sum() > 0:
                fill_value = df[feature].median()
                missing_count = df[feature].isnull().sum()
                df[feature] = df[feature].fillna(fill_value)
                print(f"  - {feature}: Filled {missing_count} nulls with median {fill_value:.2f}")

        return df

    def _label_encode_categoricals(self, df):
        """
        Step 3: Professional label encoding with tracking
        """
        print("\nStep 3: Label encoding categorical features...")

        categorical_features = ['Stage_fear', 'Drained_after_socializing']

        for feature in categorical_features:
            if feature in df.columns:
                le = LabelEncoder()

                # Show original mapping
                unique_values = df[feature].unique()
                print(f"  - {feature} unique values: {unique_values}")

                df[feature] = le.fit_transform(df[feature])
                self.label_encoders[feature] = le

                # Show encoded mapping
                mapping = dict(zip(le.classes_, le.transform(le.classes_)))
                print(f"    Encoded as: {mapping}")

        return df

    def _engineer_features(self, df):
        """
        Step 4: Feature engineering leveraging MNAR patterns
        """
        print("\nStep 4: Engineering MNAR-aware features...")

        # Feature 1: Social Avoidance Pattern (already created)
        print(f"  - social_avoidance_score: Max = {df['social_avoidance_score'].max()}")

        # Feature 2: Introvert Signal Strength
        if 'Time_spent_Alone' in df.columns:
            time_threshold = df['Time_spent_Alone'].median()
            df['strong_introvert_signal'] = (
                (df['Time_spent_Alone'] > time_threshold).astype(int) *
                (df['social_avoidance_score'] + 1)  # +1 to avoid zero multiplication
            )
            print(f"  - strong_introvert_signal: Created (threshold: {time_threshold:.2f})")

        # Feature 3: Social Engagement Score (for non-missing responses)
        social_numeric = ['Social_event_attendance', 'Going_outside', 'Post_frequency']
        available_social = [col for col in social_numeric if col in df.columns]

        if available_social:
            # Normalize social features before combining
            df['social_engagement_score'] = 0
            for feature in available_social:
                if df[feature].std() > 0:  # Avoid division by zero
                    normalized = (df[feature] - df[feature].min()) / (df[feature].max() - df[feature].min())
                    df['social_engagement_score'] += normalized
            df['social_engagement_score'] /= len(available_social)
            print(f"  - social_engagement_score: Created from {len(available_social)} features")

        # Feature 4: Avoidance vs Engagement Contrast
        if 'social_engagement_score' in df.columns:
            df['avoidance_engagement_ratio'] = (
                df['social_avoidance_score'] / (df['social_engagement_score'] + 0.1)  # +0.1 to avoid division by zero
            )
            print(f"  - avoidance_engagement_ratio: Created")

        # Feature 5: Binary social avoidance flag
        df['high_social_avoidance'] = (df['social_avoidance_score'] >= 2).astype(int)
        print(f"  - high_social_avoidance: {df['high_social_avoidance'].sum()} people avoided 2+ social questions")

        return df

    def _analyze_class_distribution(self, df):
        """
        Step 5: Analyze class imbalance after processing
        """
        print("\nStep 5: Class distribution analysis...")

        if 'Personality' in df.columns:
            class_counts = df['Personality'].value_counts()
            total = len(df)

            print("Class distribution:")
            for personality, count in class_counts.items():
                percentage = (count / total) * 100
                print(f"  - {personality}: {count} ({percentage:.1f}%)")

            # Analyze missingness by personality
            print("\nMissingness by personality:")
            for personality in class_counts.index:
                subset = df[df['Personality'] == personality]
                avg_avoidance = subset['social_avoidance_score'].mean()
                print(f"  - {personality}: Average social avoidance = {avg_avoidance:.2f}")

    def prepare_for_modeling(self, df, target_column='Personality'):
        """
        Final preparation for modeling
        """
        print("\nPreparing data for modeling...")

        # Separate features and target
        feature_columns = [col for col in df.columns if col != target_column]
        X = df[feature_columns]
        y = df[target_column] if target_column in df.columns else None

        # Store feature names for later use
        self.feature_columns = feature_columns

        print(f"Final feature set: {len(feature_columns)} features")
        print("Feature categories:")

        # Categorize features for interpretability
        original_features = ['Time_spent_Alone', 'Stage_fear', 'Social_event_attendance',
                            'Going_outside', 'Drained_after_socializing', 'Friends_circle_size', 'Post_frequency']
        missing_indicators = [col for col in feature_columns if '_was_missing' in col]
        engineered_features = [col for col in feature_columns if col not in original_features and col not in missing_indicators]

        print(f"  - Original features: {len(original_features)}")
        print(f"  - Missing indicators: {len(missing_indicators)}")
        print(f"  - Engineered features: {len(engineered_features)}")

        return X, y

    def get_feature_importance_groups(self):
        """
        Return feature groups for interpretability
        """
        if not self.feature_columns:
            return None

        groups = {
            'original': ['Time_spent_Alone', 'Stage_fear', 'Social_event_attendance',
                        'Going_outside', 'Drained_after_socializing', 'Friends_circle_size', 'Post_frequency'],
            'missingness_indicators': [col for col in self.feature_columns if '_was_missing' in col],
            'mnar_engineered': ['social_avoidance_score', 'strong_introvert_signal',
                                'social_engagement_score', 'avoidance_engagement_ratio', 'high_social_avoidance']
        }

        return groups