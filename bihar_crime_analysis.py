import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from matplotlib.backends.backend_pdf import PdfPages
import warnings
warnings.filterwarnings('ignore')

# Set visual style
plt.style.use('ggplot')
plt.rcParams['figure.figsize'] = (12, 8)

class CrimePDFReporter:
    def __init__(self, excel_path):
        self.excel_path = excel_path
        self.pdf_path = 'Crime_Analysis_Report.pdf'
        self.crime_types = ['Murder', 'Contract Killing', 'Mob Lynching']  # Excel sheet names
        self.all_data = pd.DataFrame()  # Will store combined data for overall analysis

    def generate_report(self):
        """Main method to generate complete PDF report"""
        with PdfPages(self.pdf_path) as pdf:
            # 1. Process each crime type individually
            for crime_type in self.crime_types:
                self.process_crime_type(pdf, crime_type)
            
            # 2. Generate overall analysis if we have multiple crime types
            if len(self.crime_types) > 1:
                self.generate_overall_analysis(pdf)
        
        print(f"PDF report generated: {self.pdf_path}")

    def process_crime_type(self, pdf, crime_type):
        """Process and visualize data for a single crime type"""
        try:
            # Load and clean data
            df = pd.read_excel(self.excel_path, sheet_name=crime_type)
            df = self.clean_data(df, crime_type)
            
            # Store for overall analysis
            df['Crime Type'] = crime_type
            self.all_data = pd.concat([self.all_data, df])
            
            # Create visualizations
            self.create_crime_page(pdf, df, crime_type)
            self.create_prediction_page(pdf, df, crime_type)
            
        except Exception as e:
            print(f"Skipping {crime_type}: {str(e)}")

    def clean_data(self, df, crime_type):
        """Standard data cleaning for all crime types"""
        # Standardize text columns
        text_cols = ['District', 'Modus Operandi', 'Weapon Used']
        for col in text_cols:
            if col in df.columns:
                df[col] = df[col].str.title().str.strip()
        
        # Calculate victims
        gender_cols = [c for c in ['Male Deceased', 'Female Deceased', 'Transgender Deceased'] 
                      if c in df.columns]
        df['Total Victims'] = df[gender_cols].sum(axis=1)
        
        # Crime-specific cleaning can be added here
        if crime_type == 'Contract Killing':
            if 'Contract Value' in df.columns:
                df['Contract Value'] = pd.to_numeric(df['Contract Value'].replace('[\₹,]', '', regex=True))
        
        return df

    def create_crime_page(self, pdf, df, crime_type):
        """Create analysis page for a crime type"""
        fig = plt.figure(figsize=(11, 8.5))
        plt.suptitle(f"{crime_type} Analysis", fontsize=16, y=0.98)
        
        # Grid layout: 3 rows, 2 columns
        gs = fig.add_gridspec(3, 2, hspace=0.4, wspace=0.3)
        
        # Plot 1: Yearly Trend
        ax1 = fig.add_subplot(gs[0, 0])
        yearly = df.groupby('Year')['Total Victims'].sum()
        yearly.plot(ax=ax1, marker='o', color='darkred')
        ax1.set_title('Yearly Trend', pad=10)
        
        # Plot 2: Top Districts
        ax2 = fig.add_subplot(gs[0, 1])
        top_districts = df['District'].value_counts().head(5)
        top_districts.plot.barh(ax=ax2, color='#1f77b4')
        ax2.set_title('Top Districts', pad=10)
        
        # Plot 3: Victim Demographics
        ax3 = fig.add_subplot(gs[1, 0])
        gender_cols = [c for c in ['Male Deceased', 'Female Deceased'] if c in df.columns]
        df[gender_cols].sum().plot.pie(ax=ax3, autopct='%1.1f%%')
        ax3.set_title('Victim Gender', pad=10)
        
        # Plot 4: Modus Operandi
        if 'Modus Operandi' in df.columns:
            ax4 = fig.add_subplot(gs[1, 1])
            modus = df['Modus Operandi'].value_counts().head(5)
            modus.plot.bar(ax=ax4, color='#2ca02c')
            ax4.set_title('Top Methods', pad=10)
            plt.setp(ax4.get_xticklabels(), rotation=45, ha='right')
        
        # Plot 5: Weapon Analysis (if available)
        if 'Weapon Used' in df.columns:
            ax5 = fig.add_subplot(gs[2, 0])
            weapons = df['Weapon Used'].value_counts().head(5)
            weapons.plot.bar(ax=ax5, color='#9467bd')
            ax5.set_title('Weapons Used', pad=10)
        
        # Add stats text
        stats_text = (
            f"Total Cases: {len(df)}\n"
            f"Time Period: {df['Year'].min()}-{df['Year'].max()}\n"
            f"Total Victims: {df['Total Victims'].sum()}\n"
            f"Districts: {len(df['District'].unique())}"
        )
        fig.text(0.1, 0.05, stats_text, fontsize=10, bbox=dict(facecolor='white', alpha=0.5))
        
        pdf.savefig(fig)
        plt.close()

    def create_prediction_page(self, pdf, df, crime_type):
        """Create prediction page for a crime type"""
        try:
            predictions = self.generate_predictions(df, crime_type)
            
            fig = plt.figure(figsize=(11, 8.5))
            plt.suptitle(f"{crime_type} Predictions", fontsize=16, y=0.98)
            
            gs = fig.add_gridspec(2, 2, hspace=0.4)
            
            # Plot 1: High-risk districts
            ax1 = fig.add_subplot(gs[0, :])
            predictions.sort_values().plot.barh(ax=ax1, color='#d62728')
            ax1.set_title('Predicted High-Risk Districts', pad=10)
            ax1.grid(True, alpha=0.3)
            
            # Plot 2: Actual vs Predicted trend
            ax2 = fig.add_subplot(gs[1, 0])
            top_district = predictions.index[0]
            last_year = df['Year'].max()
            actual_data = df[df['District'] == top_district].groupby('Year')['Total Victims'].sum()
            
            ax2.plot(actual_data.index, actual_data.values, marker='o', label='Actual', color='#1f77b4')
            ax2.plot([last_year, last_year + 1], 
                    [actual_data.iloc[-1], predictions.iloc[0]], 
                    '--o', color='#ff7f0e', label='Predicted')
            ax2.set_title(f'Trend for {top_district}', pad=10)
            ax2.legend()
            
            # Plot 3: Feature importance
            if hasattr(self, 'feature_importance'):
                ax3 = fig.add_subplot(gs[1, 1])
                self.feature_importance.plot.barh(ax=ax3, color='#17becf')
                ax3.set_title('Prediction Factors', pad=10)
            
            pdf.savefig(fig)
            plt.close()
            
        except Exception as e:
            print(f"Prediction failed for {crime_type}: {str(e)}")

    def generate_predictions(self, df, crime_type):
        """Generate predictions using Random Forest"""
        # Encode categorical data
        label_encoders = {}
        for col in ['District', 'Modus Operandi']:
            if col in df.columns:
                le = LabelEncoder()
                df[col+'_Encoded'] = le.fit_transform(df[col])
                label_encoders[col] = le
        
        # Prepare features
        features = ['Year']
        features.extend([c for c in ['District_Encoded', 'Modus Operandi_Encoded'] if c in df.columns])
        
        X = df[features]
        y = df['Total Victims']
        
        # Train model
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X, y)
        
        # Store feature importance
        self.feature_importance = pd.DataFrame({
            'Feature': X.columns,
            'Importance': model.feature_importances_
        }).sort_values('Importance')
        
        # Generate predictions
        last_year = df['Year'].max()
        future_data = []
        
        for district in df['District'].unique():
            data = [last_year + 1]
            if 'District_Encoded' in features:
                data.append(label_encoders['District'].transform([district])[0])
            if 'Modus Operandi_Encoded' in features:
                # Use most common modus operandi for prediction
                common_modus = df['Modus Operandi'].mode()[0]
                data.append(label_encoders['Modus Operandi'].transform([common_modus])[0])
            future_data.append(data)
        
        future_df = pd.DataFrame(future_data, columns=X.columns)
        future_df['Predicted'] = model.predict(future_df)
        
        # Decode districts
        if 'District_Encoded' in future_df.columns:
            future_df['District'] = label_encoders['District'].inverse_transform(future_df['District_Encoded'])
        
        return future_df.groupby('District')['Predicted'].sum().sort_values(ascending=False).head(10)

    def generate_overall_analysis(self, pdf):
        """Generate combined analysis of all crime types"""
        fig = plt.figure(figsize=(11, 8.5))
        plt.suptitle("Combined Crime Analysis", fontsize=16, y=0.98)
        
        gs = fig.add_gridspec(2, 2, hspace=0.4)
        
        # Plot 1: Crime type distribution
        ax1 = fig.add_subplot(gs[0, 0])
        self.all_data['Crime Type'].value_counts().plot.pie(
            ax=ax1, autopct='%1.1f%%', startangle=90)
        ax1.set_title('Crime Type Distribution', pad=10)
        
        # Plot 2: Yearly comparison
        ax2 = fig.add_subplot(gs[0, 1])
        yearly_comparison = self.all_data.groupby(['Year', 'Crime Type'])['Total Victims'].sum().unstack()
        yearly_comparison.plot(ax=ax2, marker='o')
        ax2.set_title('Yearly Comparison', pad=10)
        ax2.legend(bbox_to_anchor=(1.05, 1))
        
        # Plot 3: District comparison
        ax3 = fig.add_subplot(gs[1, 0])
        top_districts = self.all_data['District'].value_counts().head(5).index
        district_comparison = self.all_data[self.all_data['District'].isin(top_districts)]
        district_comparison = district_comparison.groupby(['District', 'Crime Type'])['Total Victims'].sum().unstack()
        district_comparison.plot.bar(ax=ax3, stacked=True)
        ax3.set_title('Top Districts Comparison', pad=10)
        plt.setp(ax3.get_xticklabels(), rotation=45, ha='right')
        
        # Plot 4: Victim gender comparison
        ax4 = fig.add_subplot(gs[1, 1])
        gender_cols = [c for c in ['Male Deceased', 'Female Deceased'] if c in self.all_data.columns]
        gender_comparison = self.all_data.groupby('Crime Type')[gender_cols].sum()
        gender_comparison.plot.bar(ax=ax4)
        ax4.set_title('Victim Gender Comparison', pad=10)
        
        pdf.savefig(fig)
        plt.close()

# Run the report generator
if __name__ == "__main__":
    reporter = CrimePDFReporter('2sampledata-murder-analysis.xlsx')  # Replace with your file path
    reporter.generate_report()