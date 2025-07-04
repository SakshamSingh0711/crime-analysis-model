import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# Set style for visualizations
plt.style.use('ggplot')
plt.rcParams['figure.figsize'] = (12, 8)

class BiharCrimeAnalyzer:
    def __init__(self, excel_path):
        self.excel_path = excel_path
        self.df = None
        self.district_stats = None
        self.last_year = None 
        self.load_data()
        
    def load_data(self):
        """Load data from Excel file"""
        try:
            self.df = pd.read_excel(self.excel_path)
            print("Data loaded successfully!")
            print(f"Total records: {len(self.df)}")
            
            # Data cleaning
            self.clean_data()
            
            # Store the last year in the data
            self.last_year = self.df['Year'].max()
            
        except Exception as e:
            print(f"Error loading Excel file: {e}")
            raise
            
    def clean_data(self):
        """Clean and preprocess the data"""
        # Convert columns to proper case
        self.df['District'] = self.df['District'].str.title().str.strip()
        self.df['Reason for Murder'] = self.df['Reason for Murder'].str.title().str.strip()
        self.df['Modus Operandi'] = self.df['Modus Operandi'].str.title().str.strip()
        self.df['Weapon Used'] = self.df['Weapon Used'].str.title().str.strip()
        
        # Calculate total victims
        self.df['Total Victims'] = self.df['Male Deceased'] + self.df['Female Deceased'] + self.df['Transgender Deceased']
        
    def analyze_data(self):
        """Perform comprehensive crime analysis"""
        print("\n=== Basic Statistics ===")
        print(f"Time Period: {self.df['Year'].min()} to {self.df['Year'].max()}")
        print(f"Districts Covered: {len(self.df['District'].unique())}")
        
        # Victim demographics
        total_victims = self.df[['Male Deceased', 'Female Deceased', 'Transgender Deceased']].sum()
        print("\nTotal Victims by Gender:")
        print(total_victims)
        
        # District-wise statistics
        self.district_stats = self.df.groupby('District').agg({
            'Case Number': 'count',
            'Total Victims': 'sum',
            'Accused Arrested': 'sum'
        }).sort_values('Case Number', ascending=False)
        
        print("\nTop 5 High-Crime Districts:")
        print(self.district_stats.head())
        
        return self.district_stats
    
    def visualize_data(self):
        """Create interactive visualizations"""
        plt.figure(figsize=(18, 12))
        
        # 1. Crime trends by year
        plt.subplot(2, 2, 1)
        yearly_crimes = self.df.groupby('Year')['Case Number'].count()
        yearly_crimes.plot(kind='line', marker='o', color='darkred')
        plt.title('Crime Trends Over Years', pad=20)
        plt.ylabel('Number of Cases')
        plt.grid(True, alpha=0.3)
        
        # 2. District-wise crime distribution
        plt.subplot(2, 2, 2)
        top_districts = self.district_stats.head(10)
        sns.barplot(x=top_districts['Case Number'], y=top_districts.index, palette='Reds_r')
        plt.title('Top 10 High-Crime Districts', pad=20)
        plt.xlabel('Number of Cases')
        
        # 3. Weapon usage patterns
        plt.subplot(2, 2, 3)
        weapon_counts = self.df['Weapon Used'].value_counts()
        weapon_counts.plot(kind='pie', autopct='%1.1f%%', startangle=90, 
                         colors=sns.color_palette('Set3'), wedgeprops={'linewidth': 1, 'edgecolor': 'white'})
        plt.title('Weapons Used in Crimes', pad=20)
        plt.ylabel('')
        
        # 4. Victim demographics
        plt.subplot(2, 2, 4)
        victims = self.df[['Male Deceased', 'Female Deceased', 'Transgender Deceased']].sum()
        victims.plot(kind='bar', color=['#1f77b4', '#ff7f0e', '#2ca02c'])
        plt.title('Victim Demographics', pad=20)
        plt.ylabel('Number of Victims')
        plt.xticks(rotation=0)
        
        plt.tight_layout()
        plt.savefig('crime_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Additional visualizations
        self.plot_crime_reasons()
        self.plot_crime_hotspots()
        
    def plot_crime_reasons(self):
        """Plot top crime reasons"""
        plt.figure(figsize=(12, 6))
        reasons = self.df['Reason for Murder'].value_counts().head(10)
        sns.barplot(x=reasons.values, y=reasons.index, palette='viridis')
        plt.title('Top 10 Reasons for Murder', pad=20)
        plt.xlabel('Number of Cases')
        plt.tight_layout()
        plt.show()
        
    def plot_crime_hotspots(self):
        """Plot crime hotspots by district and crime type"""
        # Create pivot table for heatmap
        heatmap_data = self.df.pivot_table(
            index='District',
            columns='Modus Operandi',
            values='Case Number',
            aggfunc='count',
            fill_value=0
        )
        
        plt.figure(figsize=(14, 8))
        sns.heatmap(heatmap_data, cmap='YlOrRd', annot=True, fmt='d', linewidths=0.5)
        plt.title('Crime Hotspots by District and Crime Type', pad=20)
        plt.xlabel('Modus Operandi')
        plt.ylabel('District')
        plt.tight_layout()
        plt.show()
        
    def predict_crime_trends(self):
        """Predict future crime trends using machine learning"""
        try:
            # Prepare data for modeling
            df_encoded = self.df.copy()
            
            # Encode categorical variables
            label_encoders = {}
            for col in ['District', 'Reason for Murder', 'Modus Operandi', 'Weapon Used']:
                le = LabelEncoder()
                df_encoded[col] = le.fit_transform(df_encoded[col])
                label_encoders[col] = le
            
            # Features and target
            X = df_encoded[['Year', 'District', 'Modus Operandi']]
            y = df_encoded['Total Victims']
            
            # Train-test split
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            # Train model
            model = RandomForestRegressor(n_estimators=100, random_state=42)
            model.fit(X_train, y_train)
            
            # Feature importance
            print("\n=== Feature Importance ===")
            features = pd.DataFrame({
                'Feature': X.columns,
                'Importance': model.feature_importances_
            }).sort_values('Importance', ascending=False)
            print(features)
            
            # Predict for next year
            future_data = []
            
            for district in self.df['District'].unique():
                for crime_type in self.df['Modus Operandi'].unique():
                    future_data.append([
                        self.last_year + 1,  # Use the class attribute
                        label_encoders['District'].transform([district])[0],
                        label_encoders['Modus Operandi'].transform([crime_type])[0]
                    ])
            
            future_df = pd.DataFrame(future_data, columns=X.columns)
            future_df['Predicted Victims'] = model.predict(future_df)
            
            # Decode back to original values
            future_df['District'] = label_encoders['District'].inverse_transform(future_df['District'])
            future_df['Modus Operandi'] = label_encoders['Modus Operandi'].inverse_transform(future_df['Modus Operandi'])
            
            # Get top predicted high-risk districts
            high_risk = future_df.groupby('District')['Predicted Victims'].sum().sort_values(ascending=False).head(10)
            
            print("\n=== Predicted High-Risk Districts for Next Year ===")
            print(high_risk)
            
            # Visualize predictions in 3 different ways
            self.visualize_predictions(future_df, high_risk)
            
            return high_risk
            
        except Exception as e:
            print(f"Error in prediction: {e}")
            return None
    
    def visualize_predictions(self, future_df, high_risk):
        """Visualize future predictions in 4 different graph types"""
        plt.figure(figsize=(18, 14))
        
        # 1. Bar chart of top high-risk districts
        plt.subplot(2, 2, 1)
        high_risk.sort_values(ascending=True).plot(kind='barh', color='#d62728')
        plt.title('Top High-Risk Districts (Predicted Victims)', pad=20)
        plt.xlabel('Predicted Number of Victims')
        plt.grid(True, alpha=0.3)
        
        # 2. Line chart showing trend comparison (actual vs predicted)
        plt.subplot(2, 2, 2)
        # Get actual data for top district
        top_district = high_risk.index[0]
        actual_data = self.df[self.df['District'] == top_district].groupby('Year')['Total Victims'].sum()
        
        # Get predicted value for next year
        predicted_value = high_risk[0]
        
        # Plot actual and predicted
        plt.plot(actual_data.index, actual_data.values, marker='o', label='Actual', color='#1f77b4')
        plt.plot([actual_data.index[-1], self.last_year + 1], 
                 [actual_data.values[-1], predicted_value], 
                 '--', marker='o', color='#ff7f0e', label='Predicted')
        plt.title(f'Crime Trend for {top_district}\n(Actual vs Predicted)', pad=20)
        plt.ylabel('Number of Victims')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 3. Bubble chart showing districts by crime type and predicted victims
        plt.subplot(2, 2, 3)
        bubble_data = future_df.groupby(['District', 'Modus Operandi'])['Predicted Victims'].sum().reset_index()
        top_crimes = bubble_data.groupby('Modus Operandi')['Predicted Victims'].sum().nlargest(5).index
        bubble_data = bubble_data[bubble_data['Modus Operandi'].isin(top_crimes)]
        
        # Scale for bubble sizes
        sizes = (bubble_data['Predicted Victims'] / bubble_data['Predicted Victims'].max() * 1000)
        
        scatter = plt.scatter(
            x=bubble_data['District'],
            y=bubble_data['Modus Operandi'],
            s=sizes,
            alpha=0.7,
            c=sizes,
            cmap='viridis'
        )
        
        plt.title('Predicted Crime Distribution by District and Type', pad=20)
        plt.xlabel('District')
        plt.ylabel('Crime Type')
        plt.xticks(rotation=90)
        plt.colorbar(scatter, label='Relative Risk Level')
        
        # 4. Stacked area chart for crime type distribution in top districts
        plt.subplot(2, 2, 4)
        top_districts_data = future_df[future_df['District'].isin(high_risk.index[:5])]
        stacked_data = top_districts_data.pivot_table(
            index='District',
            columns='Modus Operandi',
            values='Predicted Victims',
            aggfunc='sum'
        ).fillna(0)
        
        # Normalize to percentage
        stacked_data = stacked_data.div(stacked_data.sum(axis=1), axis=0) * 100
        
        stacked_data.plot(kind='area', stacked=True, alpha=0.6, colormap='tab20')
        plt.title('Crime Type Distribution in Top Districts (Predicted %)', pad=20)
        plt.ylabel('Percentage Distribution')
        plt.xlabel('District')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('crime_predictions.png', dpi=300, bbox_inches='tight')
        plt.show()

# Example usage
if __name__ == "__main__":
    # Initialize analyzer with your Excel file path
    analyzer = BiharCrimeAnalyzer('2sampledata-murder-analysis.xlsx')  # Replace with your file path
    
    # Perform analysis
    analyzer.analyze_data()
    
    # Visualize data
    analyzer.visualize_data()
    
    # Predict future trends
    predictions = analyzer.predict_crime_trends()
    
    # Save district statistics to CSV
    analyzer.district_stats.to_csv('district_crime_stats.csv')
    print("\nAnalysis complete! Results saved to 'district_crime_stats.csv' and visualizations saved as images.")