import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set style
sns.set(style="whitegrid")

def load_and_clean_data(filepath):
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath)
    
    # Basic inspection
    print("\n--- First 5 rows ---")
    print(df.head())
    print("\n--- Info ---")
    print(df.info())
    print("\n--- Description ---")
    print(df.describe())
    
    # Missing values
    print("\n--- Missing Values ---")
    print(df.isnull().sum())
    
    # Duplicates
    print(f"\nDuplicates: {df.duplicated().sum()}")
    if df.duplicated().sum() > 0:
        print("Removing duplicates...")
        df = df.drop_duplicates()
        
    # Rename columns for easier access
    df.columns = [col.strip().replace(' ', '_').replace('/', '_') for col in df.columns]
    print(f"\nNew column names: {df.columns.tolist()}")
    
    return df

def perform_eda(df):
    output_dir = "analysis_results"
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Target Distribution
    plt.figure(figsize=(8, 6))
    if 'Heart_Disease' in df.columns:
        sns.countplot(x='Heart_Disease', data=df)
        plt.title('Distribution of Heart Disease Presence')
        plt.savefig(os.path.join(output_dir, 'target_distribution.png'))
        plt.close()
        print("Saved target_distribution.png")
    
    # 2. Age Distribution
    plt.figure(figsize=(10, 6))
    sns.histplot(df['Age'], kde=True, bins=20)
    plt.title('Age Distribution')
    plt.savefig(os.path.join(output_dir, 'age_distribution.png'))
    plt.close()
    print("Saved age_distribution.png")
    
    # 3. Correlation Matrix
    # Encode target for correlation if it's categorical
    df_corr = df.copy()
    if 'Heart_Disease' in df_corr.columns and df_corr['Heart_Disease'].dtype == 'object':
         df_corr['Heart_Disease'] = df_corr['Heart_Disease'].apply(lambda x: 1 if 'resence' in x else 0)

    plt.figure(figsize=(12, 10))
    numeric_df = df_corr.select_dtypes(include=['float64', 'int64'])
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Correlation Matrix')
    plt.savefig(os.path.join(output_dir, 'correlation_matrix.png'))
    plt.close()
    print("Saved correlation_matrix.png")

    # 4. Boxplots for numerical features vs Target
    numeric_cols = ['Age', 'BP', 'Cholesterol', 'Max_HR', 'ST_depression']
    if 'Heart_Disease' in df.columns:
        for col in numeric_cols:
            if col in df.columns:
                plt.figure(figsize=(8, 6))
                sns.boxplot(x='Heart_Disease', y=col, data=df)
                plt.title(f'{col} by Heart Disease Status')
                plt.savefig(os.path.join(output_dir, f'{col}_boxplot.png'))
                plt.close()
                print(f"Saved {col}_boxplot.png")

if __name__ == "__main__":
    filepath = "Heart_Disease_Prediction.csv"
    if os.path.exists(filepath):
        df = load_and_clean_data(filepath)
        perform_eda(df)
        print("\nAnalysis Complete. Results saved to 'analysis_results' directory.")
    else:
        print(f"Error: File {filepath} not found.")
