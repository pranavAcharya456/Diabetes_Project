import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, 
                           roc_auc_score, f1_score, roc_curve)
from sklearn.impute import  KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

class DataPreprocessor:
    """Handles all data preprocessing tasks for real diabetes data"""
    
    def __init__(self):
        self.imputer = None
        self.scaler = None
        self.feature_names = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
                             'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
      
        self.zero_threshold_features = ['Glucose', 'BloodPressure', 'BMI']
       
        self.possible_zero_features = ['SkinThickness', 'Insulin']
        
    def load_and_preprocess(self, filepath):
        """Load real diabetes data and perform comprehensive preprocessing"""
       
        df = pd.read_csv(filepath)
        
        print("\n" + "="*60)
        print("REAL DIABETES DATASET PREPROCESSING REPORT")
        print("="*60)
        
       
        print(f"\n Initial dataset shape: {df.shape}")
        print(f"\nFeature names: {list(df.columns)}")
        
        print(f"\n Missing values before processing:")
        print(df.isnull().sum())
        
        print(f"\n  Zero value counts (medical impossible values):")
        for feature in self.zero_threshold_features:
            if feature in df.columns:
                zero_count = (df[feature] == 0).sum()
                zero_percent = (zero_count / len(df)) * 100
                print(f"  {feature:20s}: {zero_count:4d} ({zero_percent:5.1f}%) - Will be imputed")
        
        print(f"\n  Zero value counts (possibly missing data):")
        for feature in self.possible_zero_features:
            if feature in df.columns:
                zero_count = (df[feature] == 0).sum()
                zero_percent = (zero_count / len(df)) * 100
                print(f"  {feature:20s}: {zero_count:4d} ({zero_percent:5.1f}%) - Will be imputed")
        
    
        df_processed = df.copy()
        
        
        for feature in self.zero_threshold_features:
            if feature in df_processed.columns:
                df_processed.loc[df_processed[feature] == 0, feature] = np.nan
        
      
        for feature in self.possible_zero_features:
            if feature in df_processed.columns:
                zero_count = (df_processed[feature] == 0).sum()
                zero_percent = (zero_count / len(df_processed)) * 100
                if zero_percent > 20:  
                    df_processed.loc[df_processed[feature] == 0, feature] = np.nan
                    print(f"  {feature}: {zero_percent:.1f}% zeros - treating as missing")
        
        print(f"\n After converting zeros to NaN:")
        print(df_processed.isnull().sum())
        
  
        print(f"\n Basic statistics before imputation:")
        print(df_processed.describe())
        
        return df_processed
    
    def create_preprocessing_pipeline(self):
        """Create advanced preprocessing pipeline"""
        numeric_features = self.feature_names
        

        numeric_transformer = Pipeline(steps=[
            ('imputer', KNNImputer(n_neighbors=5, weights='distance')),  
            ('scaler', RobustScaler())  
        ])
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numeric_features)
            ])
        
        return preprocessor
    
    def detect_outliers(self, df):
        """Detect outliers using IQR method"""
        outlier_report = {}
        
        for feature in self.feature_names:
            if feature in df.columns:
                Q1 = df[feature].quantile(0.25)
                Q3 = df[feature].quantile(0.75)
                IQR = Q3 - Q1
                
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                outliers = df[(df[feature] < lower_bound) | (df[feature] > upper_bound)]
                outlier_report[feature] = {
                    'count': len(outliers),
                    'percentage': (len(outliers) / len(df)) * 100,
                    'bounds': (lower_bound, upper_bound)
                }
        
        return outlier_report
    
    def visualize_data_distribution(self, df):
        """Create visualizations of data distribution"""
        fig, axes = plt.subplots(3, 3, figsize=(15, 12))
        axes = axes.ravel()
        
        for idx, feature in enumerate(self.feature_names):
            if idx < len(axes):
                axes[idx].hist(df[feature].dropna(), bins=30, edgecolor='black', alpha=0.7)
                axes[idx].set_title(f'Distribution of {feature}')
                axes[idx].set_xlabel(feature)
                axes[idx].set_ylabel('Frequency')
        
      
        if len(self.feature_names) < len(axes):
            axes[-1].remove()
        
        plt.tight_layout()
        plt.savefig('data_distribution.png')
        plt.show()
   
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        df['Outcome'].value_counts().plot(kind='bar', ax=ax[0])
        ax[0].set_title('Outcome Distribution')
        ax[0].set_xlabel('Outcome (0: No Diabetes, 1: Diabetes)')
        ax[0].set_ylabel('Count')
        
        df['Outcome'].value_counts().plot(kind='pie', ax=ax[1], autopct='%1.1f%%')
        ax[1].set_title('Outcome Distribution (%)')
        
        plt.tight_layout()
        plt.savefig('outcome_distribution.png')
        plt.show()


class ModelTrainer:
    """Handles model training with cross-validation and hyperparameter tuning"""
    
    def __init__(self):
        self.models = {
            'Logistic Regression': {
                'model': LogisticRegression(random_state=42, max_iter=2000),
                'params': {
                    'C': [0.001, 0.01, 0.1, 1, 10, 100],
                    'solver': ['liblinear', 'lbfgs'],
                    'class_weight': ['balanced', None]
                }
            },
            'Random Forest': {
                'model': RandomForestClassifier(random_state=42),
                'params': {
                    'n_estimators': [50, 100, 200, 300],
                    'max_depth': [5, 10, 15, 20, None],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4],
                    'class_weight': ['balanced', 'balanced_subsample', None]
                }
            },
            'SVM': {
                'model': SVC(probability=True, random_state=42),
                'params': {
                    'C': [0.1, 1, 10, 100],
                    'gamma': ['scale', 'auto', 0.01, 0.1],
                    'kernel': ['rbf', 'poly', 'sigmoid'],
                    'class_weight': ['balanced', None]
                }
            }
        }
        
        self.best_models = {}
        self.cv_results = {}
        self.feature_importance = {}
        
    def train_with_cv(self, X_train, y_train, cv_folds=5):
        """Train models with cross-validation and grid search"""
        print("\n" + "="*60)
        print("MODEL TRAINING WITH CROSS-VALIDATION")
        print("="*60)
        
        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        
        for name, model_info in self.models.items():
            print(f"\n{'-'*40}")
            print(f"Training {name}...")
            print(f"{'-'*40}")
            

            grid_search = GridSearchCV(
                model_info['model'],
                model_info['params'],
                cv=skf,
                scoring=['accuracy', 'f1', 'roc_auc'],
                refit='roc_auc',
                n_jobs=-1,
                verbose=1
            )
            
            grid_search.fit(X_train, y_train)
            
            self.best_models[name] = grid_search.best_estimator_
            self.cv_results[name] = {
                'best_params': grid_search.best_params_,
                'best_score': grid_search.best_score_,
                'cv_results': grid_search.cv_results_
            }
            
            print(f"\n Best parameters: {grid_search.best_params_}")
            print(f" Best cross-validation ROC-AUC: {grid_search.best_score_:.4f}")
            
            if name == 'Random Forest':
                self.feature_importance[name] = grid_search.best_estimator_.feature_importances_
    
    def evaluate_models(self, X_test, y_test, feature_names):
        """Comprehensive model evaluation"""
        print("\n" + "="*60)
        print("MODEL EVALUATION ON TEST SET")
        print("="*60)
        
        evaluation_results = {}
        
        for name, model in self.best_models.items():
            print(f"\n{name}:")
            print("-" * 30)
            
            
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            
         
            accuracy = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            roc_auc = roc_auc_score(y_test, y_pred_proba)
            
            evaluation_results[name] = {
                'accuracy': accuracy,
                'f1_score': f1,
                'roc_auc': roc_auc,
                'predictions': y_pred,
                'probabilities': y_pred_proba,
                'model': model
            }
            
            print(f"  Accuracy:  {accuracy:.4f}")
            print(f"  F1-Score:  {f1:.4f}")
            print(f"  ROC-AUC:   {roc_auc:.4f}")
            print(f"\n  Classification Report:")
            print(classification_report(y_test, y_pred, 
                                      target_names=['No Diabetes', 'Diabetes']))
            print(f"\n  Confusion Matrix:")
            print(confusion_matrix(y_test, y_pred))
        
        return evaluation_results
    
    def plot_roc_curves(self, X_test, y_test, evaluation_results):
        """Plot ROC curves for all models"""
        plt.figure(figsize=(10, 8))
        
        for name, results in evaluation_results.items():
            y_pred_proba = results['probabilities']
            fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
            roc_auc = results['roc_auc']
            
            plt.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.3f})', linewidth=2)
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves for All Models')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.savefig('roc_curves.png')
        plt.show()


class DietRecommendationSystem:
    """Personalized diet recommendation system based on real patient data"""
    
    def __init__(self):
        self.food_database = self._create_food_database()
        self.meal_plans = self._create_meal_plans()
        
    def _create_food_database(self):
        """Create comprehensive food database"""
        return {
            'low_gi': {
                'Whole Grains': ['Oats', 'Quinoa', 'Brown Rice', 'Barley', 'Whole Wheat'],
                'Legumes': ['Lentils', 'Chickpeas', 'Black Beans', 'Kidney Beans'],
                'Non-Starchy Vegetables': ['Broccoli', 'Spinach', 'Cauliflower', 'Bell Peppers', 
                                          'Zucchini', 'Tomatoes', 'Cucumber', 'Leafy Greens'],
                'Low-GI Fruits': ['Berries', 'Apples', 'Pears', 'Oranges', 'Peaches', 'Plums'],
                'Lean Proteins': ['Chicken Breast', 'Turkey', 'Fish', 'Eggs', 'Tofu'],
                'Healthy Fats': ['Avocado', 'Olive Oil', 'Nuts', 'Seeds']
            },
            'medium_gi': {
                'Moderate Fruits': ['Banana', 'Grapes', 'Mango', 'Pineapple'],
                'Starchy Vegetables': ['Sweet Potato', 'Corn', 'Peas'],
                'Whole Grain Products': ['Whole Wheat Bread', 'Brown Rice Pasta']
            }
        }
    
    def _create_meal_plans(self):
        """Create meal plans based on risk level"""
        return {
            'high_risk': {
                'Breakfast': 'Steel-cut oats with berries and nuts + 1 boiled egg',
                'Morning Snack': 'Greek yogurt with cinnamon',
                'Lunch': 'Grilled chicken salad with olive oil dressing + quinoa',
                'Afternoon Snack': 'Apple slices with almond butter',
                'Dinner': 'Baked fish with roasted non-starchy vegetables',
                'Evening Snack': 'Handful of almonds'
            },
            'moderate_risk': {
                'Breakfast': 'Whole grain toast with avocado + poached eggs',
                'Morning Snack': 'Mixed berries',
                'Lunch': 'Turkey and vegetable wrap with whole wheat tortilla',
                'Afternoon Snack': 'Carrot sticks with hummus',
                'Dinner': 'Lean protein with sweet potato and vegetables',
                'Evening Snack': 'Small pear'
            },
            'low_risk': {
                'Breakfast': 'Greek yogurt parfait with granola and berries',
                'Morning Snack': 'Apple',
                'Lunch': 'Quinoa bowl with vegetables and chickpeas',
                'Afternoon Snack': 'Mixed nuts',
                'Dinner': 'Grilled salmon with brown rice and vegetables',
                'Evening Snack': 'Herbal tea'
            }
        }
    
    def get_recommendations(self, patient_data, prediction, probability):
        """Generate personalized recommendations based on actual patient data"""
        
       
        if prediction == 1:
            risk_category = 'high_risk'
            risk_level = "HIGH"
        elif probability > 0.3:
            risk_category = 'moderate_risk'
            risk_level = "MODERATE"
        else:
            risk_category = 'low_risk'
            risk_level = "LOW"
        
   
        risk_factors = []
        
        glucose = patient_data.get('Glucose', 0)
        if glucose > 140:
            risk_factors.append(f"High fasting glucose ({glucose} mg/dL)")
        elif glucose > 125:
            risk_factors.append(f"Impaired fasting glucose ({glucose} mg/dL)")
        
        bmi = patient_data.get('BMI', 0)
        if bmi > 30:
            risk_factors.append(f"Obese (BMI: {bmi:.1f})")
        elif bmi > 25:
            risk_factors.append(f"Overweight (BMI: {bmi:.1f})")
        
        bp = patient_data.get('BloodPressure', 0)
        if bp > 80:
            risk_factors.append(f"Elevated blood pressure ({bp} mmHg)")
        
        pedigree = patient_data.get('DiabetesPedigreeFunction', 0)
        if pedigree > 0.5:
            risk_factors.append(f"Strong family history (DPF: {pedigree:.2f})")
        
        age = patient_data.get('Age', 0)
        if age > 45:
            risk_factors.append(f"Age-related risk ({age} years)")
        
        guidelines = self._generate_guidelines(patient_data, risk_category)
        
        return {
            'risk_level': risk_level,
            'risk_probability': probability * 100,
            'risk_factors': risk_factors,
            'meal_plan': self.meal_plans[risk_category],
            'dietary_guidelines': guidelines,
            'foods_to_emphasize': self.food_database['low_gi'],
            'foods_to_limit': self.food_database['medium_gi'],
            'foods_to_avoid': ['Sugary drinks', 'White bread', 'White rice', 
                              'Pastries', 'Candy', 'Ice cream', 'Processed snacks']
        }
    
    def _generate_guidelines(self, patient_data, risk_category):
        """Generate personalized dietary guidelines"""
        guidelines = []
        
        bmi = patient_data.get('BMI', 25)
        if bmi > 30:
            guidelines.append("Aim for gradual weight loss (1-2 lbs per week)")
            guidelines.append("Focus on portion control and calorie reduction")
        
        bp = patient_data.get('BloodPressure', 80)
        if bp > 80:
            guidelines.append("Limit sodium intake to <1500mg per day")
            guidelines.append("Avoid processed and packaged foods")
        
        if risk_category == 'high_risk':
            guidelines.extend([
                "Monitor carbohydrate intake: 30-45g per meal",
                "Eat meals at regular intervals, don't skip meals",
                "Include protein with every meal",
                "Choose high-fiber foods (aim for 25-30g daily)",
                "Drink at least 8 glasses of water daily"
            ])
        elif risk_category == 'moderate_risk':
            guidelines.extend([
                "Choose whole grains over refined carbohydrates",
                "Include vegetables in every meal",
                "Limit added sugars and sweets",
                "Maintain regular physical activity"
            ])
        else:
            guidelines.extend([
                "Continue healthy eating habits",
                "Maintain balanced nutrition",
                "Stay physically active",
                "Regular health check-ups"
            ])
        
        return guidelines


class DiabetesPredictionSystem:
    """Complete diabetes prediction system using real data"""
    
    def __init__(self):
        self.preprocessor = DataPreprocessor()
        self.model_trainer = ModelTrainer()
        self.diet_system = DietRecommendationSystem()
        self.best_model = None
        self.preprocessing_pipeline = None
        self.feature_names = None
        
    def run(self, data_path):
        """Run the complete system"""
        
        print("\n" + "="*60)
        print("STEP 1: LOADING REAL DIABETES DATASET")
        print("="*60)
        
        df = self.preprocessor.load_and_preprocess(data_path)
        
        print("\n" + "="*60)
        print("STEP 2: DATA VISUALIZATION")
        print("="*60)
        self.preprocessor.visualize_data_distribution(df)
        
        outlier_report = self.preprocessor.detect_outliers(df)
        print("\n Outlier Analysis:")
        for feature, stats in outlier_report.items():
            if stats['count'] > 0:
                print(f"  {feature:25s}: {stats['count']:3d} outliers ({stats['percentage']:5.1f}%)")
        
        X = df[self.preprocessor.feature_names]
        y = df['Outcome']
        self.feature_names = self.preprocessor.feature_names
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"\n Data Split:")
        print(f"  Training set: {len(X_train)} samples ({sum(y_train)/len(y_train)*100:.1f}% positive)")
        print(f"  Test set: {len(X_test)} samples ({sum(y_test)/len(y_test)*100:.1f}% positive)")

        self.preprocessing_pipeline = self.preprocessor.create_preprocessing_pipeline()
        
        X_train_processed = self.preprocessing_pipeline.fit_transform(X_train)
        X_test_processed = self.preprocessing_pipeline.transform(X_test)
   
        self.model_trainer.train_with_cv(X_train_processed, y_train, cv_folds=5)
        

        evaluation_results = self.model_trainer.evaluate_models(
            X_test_processed, y_test, self.feature_names
        )
        

        self.model_trainer.plot_roc_curves(X_test_processed, y_test, evaluation_results)
        

        self.best_model = self._select_best_model(evaluation_results)
        
        return {
            'evaluation_results': evaluation_results,
            'best_model': self.best_model,
            'feature_importance': self.model_trainer.feature_importance
        }
    
    def _select_best_model(self, evaluation_results):
        """Select best model based on ROC-AUC"""
        best_model_name = max(evaluation_results, 
                            key=lambda x: evaluation_results[x]['roc_auc'])
        
        print(f"\n{'='*60}")
        print(f"BEST MODEL: {best_model_name}")
        print(f"   ROC-AUC: {evaluation_results[best_model_name]['roc_auc']:.4f}")
        print(f"   Accuracy: {evaluation_results[best_model_name]['accuracy']:.4f}")
        print(f"   F1-Score: {evaluation_results[best_model_name]['f1_score']:.4f}")
        print('='*60)
        
        return evaluation_results[best_model_name]['model']
    
    def predict_patient(self, patient_data):
        """Predict for a single patient"""
        
        patient_df = pd.DataFrame([patient_data])[self.feature_names]
        
        
        for feature in self.preprocessor.zero_threshold_features:
            if feature in patient_df.columns and patient_df[feature].iloc[0] == 0:
                patient_df[feature] = np.nan
        
        patient_processed = self.preprocessing_pipeline.transform(patient_df)
        

        prediction = self.best_model.predict(patient_processed)[0]
        probability = self.best_model.predict_proba(patient_processed)[0][1]

        recommendations = self.diet_system.get_recommendations(
            patient_data, prediction, probability
        )
        
        return prediction, probability, recommendations
    
    def print_patient_report(self, patient_data, prediction, probability, recommendations):
        """Print comprehensive patient report"""
        
        print("\n" + "="*70)
        print("COMPREHENSIVE DIABETES ASSESSMENT REPORT")
        print("="*70)
        
        print("\n PATIENT MEASUREMENTS:")
        print("-" * 40)
        for key, value in patient_data.items():
            if key in self.feature_names:
                unit = {
                    'Glucose': 'mg/dL', 'BloodPressure': 'mmHg', 
                    'Insulin': 'μU/mL', 'BMI': 'kg/m²', 'Age': 'years'
                }.get(key, '')
                print(f"  {key:25s}: {value} {unit}")
        
        print("\n PREDICTION RESULTS:")
        print("-" * 40)
        print(f"  Risk Level      : {recommendations['risk_level']}")
        print(f"  Risk Probability: {recommendations['risk_probability']:.1f}%")
        
        if recommendations['risk_factors']:
            print("\n  IDENTIFIED RISK FACTORS:")
            print("-" * 40)
            for factor in recommendations['risk_factors']:
                print(f"  • {factor}")
        
        print("\n DIETARY GUIDELINES:")
        print("-" * 40)
        for guideline in recommendations['dietary_guidelines']:
            print(f"  ✓ {guideline}")
        
        print("\n RECOMMENDED MEAL PLAN:")
        print("-" * 40)
        for meal, food in recommendations['meal_plan'].items():
            print(f"  {meal:15s}: {food}")
        
        print("\n FOODS TO EMPHASIZE:")
        print("-" * 40)
        for category, foods in list(recommendations['foods_to_emphasize'].items())[:3]:
            print(f"  {category:20s}: {', '.join(foods[:3])}...")
        
        print("\n FOODS TO AVOID/LIMIT:")
        print("-" * 40)
        for food in recommendations['foods_to_avoid'][:5]:
            print(f"  • {food}")
        
        print("\n IMPORTANT NOTES:")
        print("-" * 40)
        print("  1. This is a screening tool - consult healthcare provider")
        print("  2. Individual results may vary")
        print("  3. Combine with regular physical activity")
        print("  4. Monitor blood glucose as recommended by your doctor")

def main():
    """Main execution function"""
    
    print("\n" + "="*70)
    print("DIABETES PREDICTION SYSTEM - REAL DATASET")
    print("="*70)
    
    system = DiabetesPredictionSystem()
    
    results = system.run('diabetes.csv')

    test_patients = [
        {
            'name': 'Patient 1 (From Dataset - High Risk)',
            'data': {
                'Pregnancies': 6,
                'Glucose': 148,
                'BloodPressure': 72,
                'SkinThickness': 35,
                'Insulin': 0, 
                'BMI': 33.6,
                'DiabetesPedigreeFunction': 0.627,
                'Age': 50
            }
        },
        {
            'name': 'Patient 2 (From Dataset - Low Risk)',
            'data': {
                'Pregnancies': 1,
                'Glucose': 85,
                'BloodPressure': 66,
                'SkinThickness': 29,
                'Insulin': 0, 
                'BMI': 26.6,
                'DiabetesPedigreeFunction': 0.351,
                'Age': 31
            }
        },
        {
            'name': 'Patient 3 (From Dataset - Borderline)',
            'data': {
                'Pregnancies': 3,
                'Glucose': 126,
                'BloodPressure': 88,
                'SkinThickness': 41,
                'Insulin': 235,
                'BMI': 39.3,
                'DiabetesPedigreeFunction': 0.704,
                'Age': 27
            }
        }
    ]
    
    for patient in test_patients:
        print(f"\n\n{'#'*70}")
        print(f"TESTING: {patient['name']}")
        print(f"{'#'*70}")
        
        pred, prob, recommendations = system.predict_patient(patient['data'])
        system.print_patient_report(patient['data'], pred, prob, recommendations)
        
        if patient != test_patients[-1]:
            input("\nPress Enter to continue to next patient...")

if __name__ == "__main__":
    main()