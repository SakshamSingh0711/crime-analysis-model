import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from matplotlib.backends.backend_pdf import PdfPages
import google.generativeai as genai
import warnings
from tabulate import tabulate
warnings.filterwarnings('ignore')

# Configuration
DEBUG = True
GEMINI_API_KEY =None #'AIzaSyCEn9DoPRUwu4eoOT7RR9-OHBjbtkssbMo' # Replace with your actual API key if needed

class EnhancedCrimeAnalyzer:
    def __init__(self, excel_path, gemini_api_key=None):
        self.excel_path = excel_path
        self.pdf_path = 'Enhanced_Crime_Report.pdf'
        self.crime_types = ['Murder', 'Contract Killing', 'Mob Lynching']
        self.all_data = pd.DataFrame()
        self.gemini_insights = {}
        
        if gemini_api_key:
            try:
                genai.configure(api_key=gemini_api_key)
                self.gemini = genai.GenerativeModel('gemini-pro')
                self._log("Gemini API initialized successfully")
            except Exception as e:
                self._log(f"Gemini initialization failed: {str(e)}", error=True)
                self.gemini = None
        else:
            self.gemini = None

    def _log(self, message, error=False):
        """Enhanced logging with timestamps"""
        timestamp = time.strftime("%H:%M:%S")
        if error:
            print(f"[ERROR {timestamp}] {message}")
        elif DEBUG:
            print(f"[DEBUG {timestamp}] {message}")

    def generate_report(self):
        """Main report generation method"""
        self._log("Starting report generation")
        
        try:
            with PdfPages(self.pdf_path) as pdf:
                # Process each crime type
                for crime_type in self.crime_types:
                    self._log(f"\nProcessing {crime_type}")
                    self.process_crime_type(pdf, crime_type)
                
                # Generate combined analysis
                if len(self.crime_types) > 1:
                    self._log("\nGenerating combined analysis")
                    self.generate_overall_analysis(pdf)
                
                # Final summary
                self._log("\nGenerating final summary")
                self.add_final_summary(pdf)
            
            print(f"\nReport successfully generated: {self.pdf_path}")
            
        except Exception as e:
            self._log(f"Report generation failed: {str(e)}", error=True)
            raise

    def process_crime_type(self, pdf, crime_type):
        """Process individual crime type"""
        try:
            # Data loading and cleaning
            df = self.load_and_clean_data(crime_type)
            if df.empty:
                return
                
            df['Crime Type'] = crime_type
            self.all_data = pd.concat([self.all_data, df])
            
            # Gemini analysis
            if self.gemini:
                self._log(f"Getting Gemini insights for {crime_type}")
                self.gemini_insights[crime_type] = self.get_gemini_insights(df, crime_type)
                self.add_gemini_page(pdf, crime_type)
            
            # Visualizations
            self.create_crime_page(pdf, df, crime_type)
            self.create_hotspot_map(pdf, df, crime_type)
            self.create_prediction_page(pdf, df, crime_type)
            
        except Exception as e:
            self._log(f"Error processing {crime_type}: {str(e)}", error=True)

    def load_and_clean_data(self, crime_type):
        """Load and clean crime data"""
        self._log(f"Loading {crime_type} data")
        try:
            df = pd.read_excel(self.excel_path, 
                             sheet_name=crime_type,
                             usecols=lambda x: 'Unnamed' not in x)
            
            # Essential cleaning
            text_cols = ['District', 'Modus Operandi', 'Weapon Used']
            for col in text_cols:
                if col in df.columns:
                    df[col] = df[col].str.title().str.strip()
            
            # Calculate victims
            gender_cols = [c for c in ['Male Deceased', 'Female Deceased', 'Transgender Deceased'] 
                         if c in df.columns]
            df['Total Victims'] = df[gender_cols].sum(axis=1)
            
            # Crime-specific cleaning
            if crime_type == 'Contract Killing' and 'Contract Value' in df.columns:
                df['Contract Value'] = pd.to_numeric(df['Contract Value'].replace('[\₹,]', '', regex=True))
            
            return df.dropna(subset=['Total Victims'])
            
        except Exception as e:
            self._log(f"Failed to load {crime_type}: {str(e)}", error=True)
            return pd.DataFrame()

    def get_gemini_insights(self, df, crime_type):
        """Get AI insights from Gemini"""
        context = f"""
        Crime Analysis Context:
        - Type: {crime_type}
        - Period: {df['Year'].min()} to {df['Year'].max()}
        - Total Cases: {len(df)}
        - Victims: {df['Total Victims'].sum()}
        - Top Districts: {df['District'].value_counts().head(3).index.tolist()}
        - Common Methods: {df['Modus Operandi'].value_counts().head(2).index.tolist() if 'Modus Operandi' in df.columns else 'N/A'}
        """
        
        prompt = f"""
        Provide concise, actionable insights about this crime pattern:
        {context}
        
        Focus on:
        1. Spatial patterns (geographic hotspots)
        2. Temporal trends (seasonality, year-over-year changes)
        3. Potential socioeconomic factors
        4. Recommendations for intervention
        
        Use bullet points with clear headings.
        """
        
        try:
            response = self.gemini.generate_content(prompt)
            return response.text
        except Exception as e:
            self._log(f"Gemini failed for {crime_type}: {str(e)}", error=True)
            return "AI Insights Unavailable (API Error)"

    def create_crime_page(self, pdf, df, crime_type):
        """Create analysis page for a crime type"""
        fig = plt.figure(figsize=(11, 8.5))
        plt.suptitle(f"{crime_type} Analysis", fontsize=16, y=0.98)
        
        # Grid layout
        gs = fig.add_gridspec(2, 2, hspace=0.4, wspace=0.3)
        
        # Plot 1: Yearly Trend
        ax1 = fig.add_subplot(gs[0, 0])
        yearly = df.groupby('Year')['Total Victims'].sum()
        yearly.plot(ax=ax1, marker='o', color='darkred')
        ax1.set_title('Yearly Trend', pad=10)
        
        # Plot 2: Victim Demographics
        ax2 = fig.add_subplot(gs[0, 1])
        gender_cols = [c for c in ['Male Deceased', 'Female Deceased'] if c in df.columns]
        df[gender_cols].sum().plot.pie(ax=ax2, autopct='%1.1f%%')
        ax2.set_title('Victim Gender', pad=10)
        
        # Plot 3: Modus Operandi
        if 'Modus Operandi' in df.columns:
            ax3 = fig.add_subplot(gs[1, 0])
            modus = df['Modus Operandi'].value_counts().head(5)
            modus.plot.bar(ax=ax3, color='#2ca02c')
            ax3.set_title('Top Methods', pad=10)
            plt.setp(ax3.get_xticklabels(), rotation=45, ha='right')
        
        # Plot 4: Weapon Analysis
        if 'Weapon Used' in df.columns:
            ax4 = fig.add_subplot(gs[1, 1])
            weapons = df['Weapon Used'].value_counts().head(5)
            weapons.plot.bar(ax=ax4, color='#9467bd')
            ax4.set_title('Weapons Used', pad=10)
        
        # Add stats
        stats_text = (
            f"Total Cases: {len(df)}\n"
            f"Total Victims: {df['Total Victims'].sum()}\n"
            f"Districts: {len(df['District'].unique())}"
        )
        fig.text(0.1, 0.05, stats_text, fontsize=10, bbox=dict(facecolor='white', alpha=0.5))
        
        pdf.savefig(fig)
        plt.close()

    def create_hotspot_map(self, pdf, df, crime_type):
        """Create district-wise hotspot map"""
        fig = plt.figure(figsize=(11, 8))
        plt.suptitle(f"{crime_type} Hotspot Map", fontsize=16)
        
        # Calculate crime density by district
        hotspot_data = df.groupby('District')['Total Victims'].sum().sort_values()
        
        # Create color gradient from green to red
        colors = plt.cm.RdYlGn_r(np.linspace(0, 1, len(hotspot_data)))
        
        # Plot
        ax = fig.add_subplot(111)
        bars = ax.barh(hotspot_data.index, hotspot_data.values, color=colors)
        
        # Add color bar legend
        sm = plt.cm.ScalarMappable(cmap='RdYlGn_r', 
                                 norm=plt.Normalize(vmin=hotspot_data.min(), 
                                                   vmax=hotspot_data.max()))
        plt.colorbar(sm, ax=ax, label='Crime Severity')
        
        ax.set_xlabel('Total Victims')
        ax.grid(True, alpha=0.3)
        
        pdf.savefig(fig)
        plt.close()

    def create_prediction_page(self, pdf, df, crime_type):
        """Create prediction page with 3 types of forecasts"""
        fig = plt.figure(figsize=(11, 8.5))
        plt.suptitle(f"{crime_type} Predictions", fontsize=16, y=0.98)
        
        gs = fig.add_gridspec(2, 2, hspace=0.4)
        
        # Prediction 1: Random Forest
        rf_pred = self.generate_rf_predictions(df)
        ax1 = fig.add_subplot(gs[0, 0])
        rf_pred.head(10).plot.barh(ax=ax1, color='#1f77b4')
        ax1.set_title('Random Forest Prediction', pad=10)
        ax1.grid(True, alpha=0.3)
        
        # Prediction 2: Year-over-Year Trend
        yoy_pred = self.generate_yoy_predictions(df)
        ax2 = fig.add_subplot(gs[0, 1])
        yoy_pred.head(10).plot.barh(ax=ax2, color='#ff7f0e')
        ax2.set_title('Trend-Based Prediction', pad=10)
        ax2.grid(True, alpha=0.3)
        
        # Prediction 3: District Growth Rate
        growth_pred = self.generate_growth_predictions(df)
        ax3 = fig.add_subplot(gs[1, :])
        growth_pred.head(10).plot.barh(ax=ax3, color='#2ca02c')
        ax3.set_title('Growth Rate Prediction', pad=10)
        ax3.grid(True, alpha=0.3)
        
        pdf.savefig(fig)
        plt.close()
        
        # Print prediction explanations
        print(f"\n=== {crime_type} PREDICTION METHODS ===")
        print("1. Random Forest: Machine learning model considering multiple factors")
        print("2. Trend-Based: Year-over-year percentage growth projection")
        print("3. Growth Rate: Absolute victim increase/decrease projection")

    def generate_rf_predictions(self, df):
        """Random Forest prediction"""
        le = LabelEncoder()
        df['District_Encoded'] = le.fit_transform(df['District'])
        
        model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        model.fit(df[['Year', 'District_Encoded']], df['Total Victims'])
        
        last_year = df['Year'].max()
        future_data = [[last_year + 1, code] for code in range(len(le.classes_))]
        future_df = pd.DataFrame(future_data, columns=['Year', 'District_Encoded'])
        future_df['Predicted'] = model.predict(future_df)
        future_df['District'] = le.inverse_transform(future_df['District_Encoded'])
        
        return future_df.groupby('District')['Predicted'].sum().sort_values(ascending=False)

    def generate_yoy_predictions(self, df):
        """Year-over-Year trend prediction"""
        last_year = df['Year'].max()
        yoy = df[df['Year'] >= last_year - 2].groupby(['District', 'Year'])['Total Victims'].sum().unstack()
        yoy['Growth'] = yoy.pct_change(axis=1).mean(axis=1)
        yoy['Predicted'] = yoy[last_year] * (1 + yoy['Growth'])
        return yoy['Predicted'].sort_values(ascending=False)

    def generate_growth_predictions(self, df):
        """District growth rate prediction"""
        growth = df.groupby(['District', 'Year'])['Total Victims'].sum().unstack()
        growth = growth.diff(axis=1).mean(axis=1)  # Absolute growth per year
        last_year = df['Year'].max()
        current = df[df['Year'] == last_year].groupby('District')['Total Victims'].sum()
        return (current + growth).sort_values(ascending=False)

    def generate_overall_analysis(self, pdf):
        """Generate combined analysis of all crime types"""
        # Overall hotspot map
        fig = plt.figure(figsize=(11, 8))
        plt.suptitle("Overall Crime Hotspot Map", fontsize=16)
        
        hotspot_data = self.all_data.groupby('District')['Total Victims'].sum().sort_values()
        colors = plt.cm.RdYlGn_r(np.linspace(0, 1, len(hotspot_data)))
        
        ax = fig.add_subplot(111)
        ax.barh(hotspot_data.index, hotspot_data.values, color=colors)
        
        sm = plt.cm.ScalarMappable(cmap='RdYlGn_r', 
                                 norm=plt.Normalize(vmin=hotspot_data.min(), 
                                                   vmax=hotspot_data.max()))
        plt.colorbar(sm, ax=ax, label='Total Crimes')
        ax.set_xlabel('Total Victims Across All Crime Types')
        ax.grid(True, alpha=0.3)
        
        pdf.savefig(fig)
        plt.close()
        
        # Crime type comparison
        fig = plt.figure(figsize=(11, 8))
        plt.suptitle("Crime Type Comparison", fontsize=16)
        
        gs = fig.add_gridspec(1, 2, width_ratios=[1, 2])
        
        # Pie chart
        ax1 = fig.add_subplot(gs[0])
        self.all_data['Crime Type'].value_counts().plot.pie(
            ax=ax1, autopct='%1.1f%%', startangle=90)
        ax1.set_title('Case Distribution')
        
        # Stacked bar chart
        ax2 = fig.add_subplot(gs[1])
        top_districts = self.all_data['District'].value_counts().head(5).index
        comparison = self.all_data[self.all_data['District'].isin(top_districts)]
        comparison = comparison.groupby(['District', 'Crime Type'])['Total Victims'].sum().unstack()
        comparison.plot.bar(ax=ax2, stacked=True)
        ax2.set_title('Top Districts by Crime Type')
        ax2.legend(bbox_to_anchor=(1.05, 1))
        plt.setp(ax2.get_xticklabels(), rotation=45, ha='right')
        
        pdf.savefig(fig)
        plt.close()

    def add_gemini_page(self, pdf, crime_type):
        """Add page with Gemini insights"""
        fig = plt.figure(figsize=(11, 8))
        plt.suptitle(f"AI Insights: {crime_type}", fontsize=16)
        
        plt.text(0.05, 0.5, self.gemini_insights[crime_type], 
                ha='left', va='center', wrap=True, fontsize=10)
        plt.axis('off')
        
        pdf.savefig(fig)
        plt.close()

    def add_final_summary(self, pdf):
        """Enhanced final summary with detailed tables"""
        fig = plt.figure(figsize=(11, 11))
        plt.suptitle("Comprehensive Crime Summary", fontsize=16, y=0.98)
        
        # Create summary text
        summary_text = ["=== CRIME SUMMARY REPORT ==="]
        
        # 1. Crime Type Summary
        crime_summary = []
        for crime_type in self.crime_types:
            df = self.all_data[self.all_data['Crime Type'] == crime_type]
            if not df.empty:
                crime_summary.append([
                    crime_type,
                    len(df),
                    df['Total Victims'].sum(),
                    ', '.join(df['District'].value_counts().head(3).index.tolist())
                ])
        
        summary_text.append("\n=== BY CRIME TYPE ===")
        summary_text.append(tabulate(crime_summary, 
                                   headers=["Crime Type", "Cases", "Total Victims", "Top Districts"],
                                   tablefmt="grid"))
        
        # 2. District-wise Summary (all districts)
        district_summary = []
        for district, data in self.all_data.groupby('District'):
            district_summary.append([
                district,
                len(data),
                data['Total Victims'].sum(),
                ', '.join(data['Crime Type'].value_counts().head(2).index.tolist())
            ])
        
        # Sort by total victims descending
        district_summary.sort(key=lambda x: x[2], reverse=True)
        
        summary_text.append("\n=== DISTRICT-WISE TOTALS ===")
        summary_text.append(tabulate(district_summary,
                                   headers=["District", "Total Cases", "Total Victims", "Most Common Crimes"],
                                   tablefmt="grid"))
        
        # 3. Overall Statistics
        summary_text.append("\n=== OVERALL STATISTICS ===")
        summary_text.append(f"Total Cases: {len(self.all_data)}")
        summary_text.append(f"Total Victims: {self.all_data['Total Victims'].sum()}")
        summary_text.append(f"Districts Affected: {len(self.all_data['District'].unique())}")
        summary_text.append(f"Time Period: {self.all_data['Year'].min()} to {self.all_data['Year'].max()}")
        
        # Add to page
        plt.text(0.05, 0.95, "\n".join(summary_text), 
                ha='left', va='top', fontsize=8, 
                family='monospace',
                bbox=dict(facecolor='white', alpha=0.9))
        plt.axis('off')
        
        pdf.savefig(fig)
        plt.close()

# Run the analyzer
if __name__ == "__main__":
    print("=== CRIME ANALYSIS STARTED ===")
    
    analyzer = EnhancedCrimeAnalyzer(
        excel_path='2sampledata-murder-analysis.xlsx',
        gemini_api_key=GEMINI_API_KEY
    )
    
    analyzer.generate_report()
    print("\n=== ANALYSIS COMPLETE ===")