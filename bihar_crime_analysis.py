import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import geopandas as gpd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from matplotlib.backends.backend_pdf import PdfPages
import warnings
from tabulate import tabulate
warnings.filterwarnings('ignore')

# Configuration
DEBUG = True
COMPARISON_MONTH = 'March'  # Month to compare
COMPARISON_YEARS = [2023, 2024, 2025]  # Years to compare
COMPARISON_PREV_MONTH = 'February'  # Previous month to compare

class EnhancedCrimeAnalyzer:
    def __init__(self, excel_path, geojson_path=None):
        self.excel_path = excel_path
        self.geojson_path = geojson_path
        self.pdf_path = 'Enhanced_Crime_Report.pdf'
        self.crime_types = [
            'Murder', 'Contract Killing', 'Mob Lynching',
            'Culpable Homicide', 'Attempt to Murder',
            'Property', 'Loot', 'Extortion',
            'Housebreaking', 'Snatching',
            'Normal Theft', 'Vehicle Theft', 'Stolen Property'
        ]
        self.all_data = pd.DataFrame()
        self.bihar_geojson = None
        self._load_geojson()
        self._log("Crime Analyzer initialized")

    def _load_geojson(self):
        """Load Bihar geojson data if available"""
        if self.geojson_path:
            try:
                self.bihar_geojson = gpd.read_file(self.geojson_path)
                self.bihar_geojson['district'] = self.bihar_geojson['district'].str.title()
                self._log("Successfully loaded Bihar GeoJSON data")
            except Exception as e:
                self._log(f"Failed to load GeoJSON: {str(e)}", error=True)
                self.bihar_geojson = None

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
                self._log("\nGenerating combined analysis")
                self.generate_overall_analysis(pdf)
                
                # Generate Bihar hotspot map
                if self.bihar_geojson is not None:
                    self._log("\nGenerating Bihar hotspot map")
                    self.create_bihar_hotspot_map(pdf)
                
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
                self._log(f"No data found for {crime_type}", error=True)
                return
                
            df['Crime Type'] = crime_type
            self.all_data = pd.concat([self.all_data, df])
            
            # Visualizations - each on separate page
            self.create_crime_page(pdf, df, crime_type)
            pdf.savefig(plt.gcf())
            plt.close()
            
            # Create Bihar district map for this crime type
            self.create_crime_bihar_map(pdf, df, crime_type)
            
            self.create_prediction_page(pdf, df, crime_type)
            pdf.savefig(plt.gcf())
            plt.close()
            
        except Exception as e:
            self._log(f"Error processing {crime_type}: {str(e)}", error=True)

    def create_crime_bihar_map(self, pdf, df, crime_type):
        """Create Bihar district-wise map for specific crime type"""
        if self.bihar_geojson is None:
            return
            
        try:
            # Calculate crime counts by district for this crime type
            crime_counts = df['District'].value_counts().reset_index()
            crime_counts.columns = ['district', 'crime_count']
            
            # Merge with geojson
            bihar = self.bihar_geojson.merge(crime_counts, on='district', how='left')
            bihar['crime_count'] = bihar['crime_count'].fillna(0)
            
            # Create plot
            fig, ax = plt.subplots(figsize=(11, 8))
            bihar.plot(column='crime_count', ax=ax, legend=True,
                     cmap='Reds', scheme='quantiles',
                     legend_kwds={'loc': 'upper right'})
            
            # Add district labels
            for idx, row in bihar.iterrows():
                ax.annotate(text=row['district'], xy=row['geometry'].centroid.coords[0],
                           ha='center', fontsize=6, color='black',
                           bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.7))
            
            plt.title(f'{crime_type} Hotspots in Bihar')
            plt.axis('off')
            
            pdf.savefig(fig)
            plt.close()
            
        except Exception as e:
            self._log(f"Failed to create Bihar map for {crime_type}: {str(e)}", error=True)
            # Create empty plot if geojson fails
            fig = plt.figure(figsize=(11, 8))
            plt.text(0.5, 0.5, f'{crime_type} Map Unavailable\n(GeoJSON processing failed)',
                    ha='center', va='center')
            plt.title(f'{crime_type} Hotspots in Bihar')
            plt.axis('off')
            pdf.savefig(fig)
            plt.close()

    def load_and_clean_data(self, crime_type):
        """Load and clean crime data with new requirements"""
        self._log(f"Loading {crime_type} data")
        try:
            # Check if sheet exists
            xl = pd.ExcelFile(self.excel_path)
            if crime_type not in xl.sheet_names:
                self._log(f"No sheet found for {crime_type}", error=True)
                return pd.DataFrame()
            
            df = pd.read_excel(self.excel_path, 
                              sheet_name=crime_type,
                              usecols=lambda x: 'Unnamed' not in x)
            
            # Common cleaning for all crime types
            df['District'] = df['District'].str.title().str.strip()
            if 'Case Number' in df.columns:
                df['Case Number'] = df['Case Number'].astype(str).str.strip()
            
            # Convert date fields if they exist
            if 'Year' not in df.columns:
                if 'Date' in df.columns:
                    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
                    df['Year'] = df['Date'].dt.year
                    df['Month'] = df['Date'].dt.month_name()
                else:
                    df['Year'] = pd.NA
                    df['Month'] = pd.NA
            
            # Convert Accused Arrested to numeric if it exists
            if 'Accused Arrested' in df.columns:
                if df['Accused Arrested'].dtype == object:
                    df['Accused Arrested'] = df['Accused Arrested'].replace({
                        'Yes': 1, 
                        'No': 0,
                        'yes': 1,
                        'no': 0
                    })
                df['Accused Arrested'] = pd.to_numeric(df['Accused Arrested'], errors='coerce').fillna(0)
            
            # Crime-specific processing
            if crime_type in ['Murder', 'Contract Killing', 'Mob Lynching', 'Culpable Homicide', 'Attempt to Murder']:
                # Safely calculate victims - handle missing columns
                gender_cols = []
                for col in ['Male Deceased', 'Female Deceased', 'Transgender Deceased']:
                    if col in df.columns:
                        # Convert to numeric and fill NA with 0
                        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
                        gender_cols.append(col)
                
                # Only calculate if we found any gender columns
                if gender_cols:
                    df['Total Victims'] = df[gender_cols].sum(axis=1)
                else:
                    df['Total Victims'] = 0  # Default to 0 if no victim data
                    
                # Clean other fields
                text_cols = ['Reason for Murder', 'Modus Operandi', 'Weapon Used']
                for col in text_cols:
                    if col in df.columns:
                        df[col] = df[col].str.title().str.strip()
                
                # Convert contract value if exists
                if crime_type == 'Contract Killing' and 'Contract Value' in df.columns:
                    df['Contract Value'] = pd.to_numeric(
                        df['Contract Value'].replace('[\₹,]', '', regex=True), errors='coerce')
            
            elif crime_type in ['Property', 'Loot', 'Extortion', 'Housebreaking', 'Snatching']:
                text_cols = ['Scene of Incident', 'Modus Operandi']
                if crime_type in ['Property', 'Loot']:
                    text_cols.append('Classification of ' + crime_type)
                for col in text_cols:
                    if col in df.columns:
                        df[col] = df[col].str.title().str.strip()
                
                # Clean numeric fields
                num_cols = ['Exposure', 'Recovery']
                for col in num_cols:
                    if col in df.columns:
                        df[col] = pd.to_numeric(df[col], errors='coerce')
            
            elif crime_type in ['Normal Theft', 'Vehicle Theft']:
                text_cols = ['Scene of Incident', 'Modus Operandi']
                if crime_type == 'Normal Theft':
                    text_cols.append('Type of Theft')
                else:
                    text_cols.append('Type of Vehicle Lost')
                for col in text_cols:
                    if col in df.columns:
                        df[col] = df[col].str.title().str.strip()
                
                # Clean numeric fields
                num_cols = ['Exposure', 'Recovery', 'Recovered Vehicle Value']
                for col in num_cols:
                    if col in df.columns:
                        df[col] = pd.to_numeric(df[col], errors='coerce')
            
            elif crime_type == 'Stolen Property':
                text_cols = ['Type of Property']
                for col in text_cols:
                    if col in df.columns:
                        df[col] = df[col].str.title().str.strip()
                
                # Clean numeric fields
                num_cols = ['Number of Cases', 'Value of Lost Property', 'Recovered Property Value']
                for col in num_cols:
                    if col in df.columns:
                        df[col] = pd.to_numeric(df[col], errors='coerce')
            
            return df.dropna(subset=['District', 'Year'])
            
        except Exception as e:
            self._log(f"Failed to load {crime_type}: {str(e)}", error=True)
            return pd.DataFrame()

    def create_crime_page(self, pdf, df, crime_type):
        """Create analysis page for a crime type"""
        fig = plt.figure(figsize=(11, 8.5))
        plt.suptitle(f"{crime_type} Analysis", fontsize=16, y=0.98)
        
        # Grid layout
        gs = fig.add_gridspec(2, 2, hspace=0.4, wspace=0.3)
        
        # Plot 1: Yearly Trend
        ax1 = fig.add_subplot(gs[0, 0])
        yearly = df.groupby('Year').size()
        yearly.plot(ax=ax1, marker='o', color='darkred')
        ax1.set_title('Yearly Cases', pad=10)
        
        # Plot 2: Monthly Comparison
        ax2 = fig.add_subplot(gs[0, 1])
        if 'Month' in df.columns:
            # Filter data for comparison
            compare_data = df[df['Month'].isin([COMPARISON_MONTH, COMPARISON_PREV_MONTH]) & 
                            df['Year'].isin(COMPARISON_YEARS)]
            
            if not compare_data.empty:
                # Create comparison plot
                compare_df = compare_data.groupby(['Year', 'Month']).size().unstack()
                compare_df.plot(kind='bar', ax=ax2, 
                              color={COMPARISON_MONTH: '#1f77b4', COMPARISON_PREV_MONTH: '#ff7f0e'})
                ax2.set_title(f'{COMPARISON_MONTH} Comparison', pad=10)
                plt.setp(ax2.get_xticklabels(), rotation=45, ha='right')
            else:
                ax2.text(0.5, 0.5, 'No Data for Comparison', ha='center', va='center')
        else:
            ax2.text(0.5, 0.5, 'No Month Data', ha='center', va='center')
        
        # Plot 3: Top Districts
        ax3 = fig.add_subplot(gs[1, 0])
        districts = df['District'].value_counts().head(10)
        districts.plot(ax=ax3, kind='barh', color='#2ca02c')
        ax3.set_title('Top Districts', pad=10)
        
        # Plot 4: Crime-specific visualization
        ax4 = fig.add_subplot(gs[1, 1])
        
        if crime_type in ['Murder', 'Contract Killing', 'Mob Lynching']:
            # Reason for Murder analysis
            if 'Reason for Murder' in df.columns:
                reasons = df['Reason for Murder'].value_counts().head(5)
                reasons.plot.bar(ax=ax4, color='#9467bd')
                ax4.set_title('Top Reasons', pad=10)
                plt.setp(ax4.get_xticklabels(), rotation=45, ha='right')
            else:
                ax4.text(0.5, 0.5, 'No Reason Data', ha='center', va='center')
        
        elif crime_type in ['Culpable Homicide', 'Attempt to Murder']:
            # Weapon analysis
            if 'Weapon Used' in df.columns:
                weapons = df['Weapon Used'].value_counts().head(5)
                weapons.plot.bar(ax=ax4, color='#d62728')
                ax4.set_title('Weapons Used', pad=10)
                plt.setp(ax4.get_xticklabels(), rotation=45, ha='right')
            else:
                ax4.text(0.5, 0.5, 'No Weapon Data', ha='center', va='center')
        
        elif crime_type in ['Property', 'Loot', 'Extortion', 'Housebreaking', 'Snatching']:
            # Modus Operandi analysis
            if 'Modus Operandi' in df.columns:
                modus = df['Modus Operandi'].value_counts().head(5)
                modus.plot.bar(ax=ax4, color='#8c564b')
                ax4.set_title('Methods Used', pad=10)
                plt.setp(ax4.get_xticklabels(), rotation=45, ha='right')
            else:
                ax4.text(0.5, 0.5, 'No Method Data', ha='center', va='center')
        
        elif crime_type in ['Normal Theft', 'Vehicle Theft']:
            # Type analysis
            type_col = 'Type of Theft' if crime_type == 'Normal Theft' else 'Type of Vehicle Lost'
            if type_col in df.columns:
                types = df[type_col].value_counts().head(5)
                types.plot.bar(ax=ax4, color='#e377c2')
                ax4.set_title('Types Breakdown', pad=10)
                plt.setp(ax4.get_xticklabels(), rotation=45, ha='right')
            else:
                ax4.text(0.5, 0.5, 'No Type Data', ha='center', va='center')
        
        elif crime_type == 'Stolen Property':
            # Property type analysis
            if 'Type of Property' in df.columns:
                props = df['Type of Property'].value_counts().head(5)
                props.plot.bar(ax=ax4, color='#7f7f7f')
                ax4.set_title('Property Types', pad=10)
                plt.setp(ax4.get_xticklabels(), rotation=45, ha='right')
            else:
                ax4.text(0.5, 0.5, 'No Property Data', ha='center', va='center')
        
        # Add stats
        stats_text = (
            f"Total Cases: {len(df)}\n"
            f"Districts: {len(df['District'].unique())}\n"
            f"Time Period: {df['Year'].min()} to {df['Year'].max()}"
        )
        
        if crime_type in ['Murder', 'Contract Killing', 'Mob Lynching', 'Culpable Homicide', 'Attempt to Murder']:
            if 'Total Victims' in df.columns:
                stats_text += f"\nTotal Victims: {df['Total Victims'].sum()}"
        
        if 'Accused Arrested' in df.columns:
            stats_text += f"\nAccused Arrested: {df['Accused Arrested'].sum()}"
        
        fig.text(0.1, 0.05, stats_text, fontsize=10, bbox=dict(facecolor='white', alpha=0.5))

    def create_hotspot_page(self, pdf, df, crime_type):
        """Create district-wise hotspot page for a crime type"""
        fig = plt.figure(figsize=(11, 8))
        plt.suptitle(f"{crime_type} Hotspot Map", fontsize=16)
        
        # Calculate crime density by district
        hotspot_data = df['District'].value_counts().sort_values()
        
        # Create color gradient from green to red
        colors = plt.cm.RdYlGn_r(np.linspace(0, 1, len(hotspot_data)))
        
        # Plot
        ax = fig.add_subplot(111)
        bars = ax.barh(hotspot_data.index, hotspot_data.values, color=colors)
        
        # Add color bar legend
        sm = plt.cm.ScalarMappable(cmap='RdYlGn_r', 
                                 norm=plt.Normalize(vmin=hotspot_data.min(), 
                                                   vmax=hotspot_data.max()))
        plt.colorbar(sm, ax=ax, label='Case Count')
        
        ax.set_xlabel('Number of Cases')
        ax.grid(True, alpha=0.3)

    def create_prediction_page(self, pdf, df, crime_type):
        """Create prediction page with 3 types of forecasts"""
        fig = plt.figure(figsize=(11, 8.5))
        plt.suptitle(f"{crime_type} Predictions", fontsize=16, y=0.98)
        
        gs = fig.add_gridspec(2, 2, hspace=0.4)
        
        # Prediction 1: Random Forest
        ax1 = fig.add_subplot(gs[0, 0])
        try:
            rf_pred = self.generate_rf_predictions(df, crime_type)
            if not rf_pred.empty:
                rf_pred.head(10).plot.barh(ax=ax1, color='#1f77b4')
                ax1.set_title('District Risk Prediction', pad=10)
            else:
                ax1.text(0.5, 0.5, 'No Prediction Data', ha='center', va='center')
        except Exception as e:
            ax1.text(0.5, 0.5, 'Prediction Failed', ha='center', va='center')
            self._log(f"RF prediction failed for {crime_type}: {str(e)}", error=True)
        ax1.grid(True, alpha=0.3)
        
        # Prediction 2: Year-over-Year Trend
        ax2 = fig.add_subplot(gs[0, 1])
        try:
            yoy_pred = self.generate_yoy_predictions(df)
            if not yoy_pred.empty:
                yoy_pred.head(10).plot.barh(ax=ax2, color='#ff7f0e')
                ax2.set_title('Trend-Based Prediction', pad=10)
            else:
                ax2.text(0.5, 0.5, 'No Prediction Data', ha='center', va='center')
        except Exception as e:
            ax2.text(0.5, 0.5, 'Prediction Failed', ha='center', va='center')
            self._log(f"YoY prediction failed for {crime_type}: {str(e)}", error=True)
        ax2.grid(True, alpha=0.3)
        
        # Prediction 3: Crime-specific prediction
        ax3 = fig.add_subplot(gs[1, :])
        try:
            if crime_type in ['Murder', 'Contract Killing', 'Mob Lynching', 'Culpable Homicide', 'Attempt to Murder']:
                victim_pred = self.generate_victim_predictions(df)
                if not victim_pred.empty:
                    victim_pred.head(10).plot.barh(ax=ax3, color='#2ca02c')
                    ax3.set_title('Predicted High-Victim Districts', pad=10)
                else:
                    ax3.text(0.5, 0.5, 'No Victim Data', ha='center', va='center')
            else:
                recovery_pred = self.generate_recovery_predictions(df)
                if not recovery_pred.empty:
                    recovery_pred.head(10).plot.barh(ax=ax3, color='#d62728')
                    ax3.set_title('Predicted Low-Recovery Districts', pad=10)
                else:
                    ax3.text(0.5, 0.5, 'No Recovery Data', ha='center', va='center')
        except Exception as e:
            ax3.text(0.5, 0.5, 'Prediction Failed', ha='center', va='center')
            self._log(f"Crime-specific prediction failed for {crime_type}: {str(e)}", error=True)
        ax3.grid(True, alpha=0.3)

    def generate_rf_predictions(self, df, crime_type):
        """Random Forest prediction for districts"""
        if df.empty or 'District' not in df.columns or 'Year' not in df.columns:
            return pd.Series(dtype=float)
            
        le = LabelEncoder()
        df['District_Encoded'] = le.fit_transform(df['District'])
        
        # Prepare target based on crime type
        if crime_type in ['Murder', 'Contract Killing', 'Mob Lynching', 'Culpable Homicide', 'Attempt to Murder']:
            target = 'Total Victims' if 'Total Victims' in df.columns else pd.Series([1]*len(df))
        else:
            target = df['Exposure'] if 'Exposure' in df.columns else pd.Series([1]*len(df))
        
        model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        model.fit(df[['Year', 'District_Encoded']], target)
        
        last_year = df['Year'].max()
        future_data = [[last_year + 1, code] for code in range(len(le.classes_))]
        future_df = pd.DataFrame(future_data, columns=['Year', 'District_Encoded'])
        future_df['Predicted'] = model.predict(future_df)
        future_df['District'] = le.inverse_transform(future_df['District_Encoded'])
        
        return future_df.groupby('District')['Predicted'].sum().sort_values(ascending=False)

    def generate_yoy_predictions(self, df):
        """Year-over-Year trend prediction"""
        if df.empty or 'District' not in df.columns or 'Year' not in df.columns:
            return pd.Series(dtype=float)
            
        last_year = df['Year'].max()
        yoy = df[df['Year'] >= last_year - 2].groupby(['District', 'Year']).size().unstack()
        
        if len(yoy.columns) < 2:  # Need at least 2 years for trend
            return pd.Series(dtype=float)
            
        yoy['Growth'] = yoy.pct_change(axis=1).mean(axis=1)
        yoy['Predicted'] = yoy[last_year] * (1 + yoy['Growth'])
        return yoy['Predicted'].sort_values(ascending=False)

    def generate_victim_predictions(self, df):
        """Victim count prediction for violent crimes"""
        if df.empty or 'Total Victims' not in df.columns:
            return pd.Series(dtype=float)
            
        last_year = df['Year'].max()
        victim_trend = df[df['Year'] >= last_year - 2].groupby(['District', 'Year'])['Total Victims'].sum().unstack()
        
        if len(victim_trend.columns) < 2:  # Need at least 2 years for trend
            return pd.Series(dtype=float)
            
        victim_trend['Growth'] = victim_trend.pct_change(axis=1).mean(axis=1)
        victim_trend['Predicted'] = victim_trend[last_year] * (1 + victim_trend['Growth'])
        return victim_trend['Predicted'].sort_values(ascending=False)

    def generate_recovery_predictions(self, df):
        """Recovery rate prediction for property crimes"""
        if df.empty or 'Recovery' not in df.columns or 'Exposure' not in df.columns:
            return pd.Series(dtype=float)
            
        last_year = df['Year'].max()
        recovery = df[df['Year'] >= last_year - 2].groupby(['District', 'Year']).apply(
            lambda x: x['Recovery'].sum() / x['Exposure'].sum()).unstack()
        
        if len(recovery.columns) < 2:  # Need at least 2 years for trend
            return pd.Series(dtype=float)
            
        recovery['Trend'] = recovery.pct_change(axis=1).mean(axis=1)
        recovery['Predicted'] = recovery[last_year] * (1 + recovery['Trend'])
        return recovery['Predicted'].sort_values(ascending=True)  # Sort ascending to show worst first

    def generate_overall_analysis(self, pdf):
        """Generate combined analysis of all crime types"""
        if self.all_data.empty:
            return
            
        # Crime type comparison
        fig = plt.figure(figsize=(11, 8))
        plt.suptitle("Overall Crime Analysis", fontsize=16)
        
        gs = fig.add_gridspec(1, 2, width_ratios=[1, 2])
        
        # Pie chart of case distribution
        ax1 = fig.add_subplot(gs[0])
        self.all_data['Crime Type'].value_counts().plot.pie(
            ax=ax1, autopct='%1.1f%%', startangle=90)
        ax1.set_title('Case Distribution')
        
        # Stacked bar chart of top districts
        ax2 = fig.add_subplot(gs[1])
        top_districts = self.all_data['District'].value_counts().head(5).index
        comparison = self.all_data[self.all_data['District'].isin(top_districts)]
        comparison = comparison.groupby(['District', 'Crime Type']).size().unstack()
        comparison.plot.bar(ax=ax2, stacked=True)
        ax2.set_title('Top Districts by Crime Type')
        ax2.legend(bbox_to_anchor=(1.05, 1))
        plt.setp(ax2.get_xticklabels(), rotation=45, ha='right')
        
        pdf.savefig(fig)
        plt.close()

    def create_bihar_hotspot_map(self, pdf):
        """Create Bihar district-wise hotspot map using GeoJSON"""
        if self.all_data.empty or self.bihar_geojson is None:
            return
            
        try:
            # Calculate crime counts by district
            crime_counts = self.all_data['District'].value_counts().reset_index()
            crime_counts.columns = ['district', 'crime_count']
            
            # Merge with geojson
            bihar = self.bihar_geojson.merge(crime_counts, on='district', how='left')
            bihar['crime_count'] = bihar['crime_count'].fillna(0)
            
            # Create plot
            fig, ax = plt.subplots(figsize=(11, 8))
            bihar.plot(column='crime_count', ax=ax, legend=True,
                     cmap='Reds', scheme='quantiles',
                     legend_kwds={'loc': 'upper right'})
            
            # Add district labels
            for idx, row in bihar.iterrows():
                ax.annotate(text=row['district'], xy=row['geometry'].centroid.coords[0],
                           ha='center', fontsize=6, color='black',
                           bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.7))
            
            plt.title('Bihar Crime Hotspot Map (All Crimes)')
            plt.axis('off')
            
            pdf.savefig(fig)
            plt.close()
            
        except Exception as e:
            self._log(f"Failed to create Bihar map: {str(e)}", error=True)
            # Create empty plot if geojson fails
            fig = plt.figure(figsize=(11, 8))
            plt.text(0.5, 0.5, 'Bihar Map Unavailable\n(GeoJSON processing failed)',
                    ha='center', va='center')
            plt.title('Bihar Crime Hotspot Map (All Crimes)')
            plt.axis('off')
            pdf.savefig(fig)
            plt.close()

    def add_final_summary(self, pdf):
        """Enhanced final summary with detailed tables split across pages"""
        if self.all_data.empty:
            return
            
        # Create summary text
        summary_parts = []
        summary_parts.append("=== CRIME SUMMARY REPORT ===")
        
        # 1. Crime Type Summary
        crime_summary = []
        for crime_type in self.crime_types:
            df = self.all_data[self.all_data['Crime Type'] == crime_type]
            if not df.empty:
                row = [
                    crime_type,
                    len(df),
                    ', '.join(df['District'].value_counts().head(3).index.tolist())
                ]
                
                # Add crime-specific metrics
                if crime_type in ['Murder', 'Contract Killing', 'Mob Lynching', 'Culpable Homicide', 'Attempt to Murder']:
                    if 'Total Victims' in df.columns:
                        row.append(df['Total Victims'].sum())
                    else:
                        row.append('N/A')
                
                if crime_type in ['Property', 'Loot', 'Extortion', 'Housebreaking', 'Snatching', 'Normal Theft', 'Vehicle Theft']:
                    if 'Exposure' in df.columns and 'Recovery' in df.columns:
                        recovery_rate = (df['Recovery'].sum() / df['Exposure'].sum()) * 100
                        row.append(f"{recovery_rate:.1f}%")
                    else:
                        row.append('N/A')
                
                if 'Accused Arrested' in df.columns:
                    row.append(df['Accused Arrested'].sum())
                else:
                    row.append('N/A')
                
                crime_summary.append(row)
        
        # Prepare headers
        headers = ["Crime Type", "Cases", "Top Districts"]
        headers.append("Total Victims")  # Added conditionally
        headers.append("Recovery Rate")  # Added conditionally
        headers.append("Accused Arrested")
        
        summary_parts.append("\n=== BY CRIME TYPE ===")
        summary_parts.append(tabulate(crime_summary, 
                                    headers=headers,
                                    tablefmt="grid"))
        
        # 2. District-wise Summary (split into chunks)
        district_summary = []
        for district, data in self.all_data.groupby('District'):
            row = [
                district,
                len(data),
                ', '.join(data['Crime Type'].value_counts().head(3).index.tolist())
            ]
            
            # Add district-specific metrics
            violent_crimes = data[data['Crime Type'].isin(['Murder', 'Contract Killing', 'Mob Lynching', 'Culpable Homicide', 'Attempt to Murder'])]
            if not violent_crimes.empty and 'Total Victims' in violent_crimes.columns:
                row.append(violent_crimes['Total Victims'].sum())
            else:
                row.append(0)
            
            property_crimes = data[data['Crime Type'].isin(['Property', 'Loot', 'Extortion', 'Housebreaking', 'Snatching', 'Normal Theft', 'Vehicle Theft'])]
            if not property_crimes.empty and 'Exposure' in property_crimes.columns and 'Recovery' in property_crimes.columns:
                recovery_rate = (property_crimes['Recovery'].sum() / property_crimes['Exposure'].sum()) * 100
                row.append(f"{recovery_rate:.1f}%")
            else:
                row.append('N/A')
            
            if 'Accused Arrested' in data.columns:
                row.append(data['Accused Arrested'].sum())
            else:
                row.append('N/A')
            
            district_summary.append(row)
        
        # Sort by total cases descending
        district_summary.sort(key=lambda x: x[1], reverse=True)
        
        # Split district summary into chunks
        chunk_size = 20  # Number of districts per page
        district_chunks = [district_summary[i:i + chunk_size] 
                          for i in range(0, len(district_summary), chunk_size)]
        
        # Add district summaries to parts
        headers = ["District", "Total Cases", "Most Common Crimes", 
                  "Violent Crime Victims", "Recovery Rate", "Accused Arrested"]
        
        for i, chunk in enumerate(district_chunks):
            summary_parts.append(f"\n=== DISTRICT-WISE SUMMARY (Part {i+1}) ===")
            summary_parts.append(tabulate(chunk, headers=headers, tablefmt="grid"))
        
        # 3. Overall Statistics
        summary_parts.append("\n=== OVERALL STATISTICS ===")
        summary_parts.append(f"Total Cases: {len(self.all_data)}")
        
        violent_crimes = self.all_data[self.all_data['Crime Type'].isin(['Murder', 'Contract Killing', 'Mob Lynching', 'Culpable Homicide', 'Attempt to Murder'])]
        if not violent_crimes.empty and 'Total Victims' in violent_crimes.columns:
            summary_parts.append(f"Total Violent Crime Victims: {violent_crimes['Total Victims'].sum()}")
        
        property_crimes = self.all_data[self.all_data['Crime Type'].isin(['Property', 'Loot', 'Extortion', 'Housebreaking', 'Snatching', 'Normal Theft', 'Vehicle Theft'])]
        if not property_crimes.empty and 'Exposure' in property_crimes.columns and 'Recovery' in property_crimes.columns:
            recovery_rate = (property_crimes['Recovery'].sum() / property_crimes['Exposure'].sum()) * 100
            summary_parts.append(f"Overall Recovery Rate: {recovery_rate:.1f}%")
        
        if 'Accused Arrested' in self.all_data.columns:
            summary_parts.append(f"Total Accused Arrested: {self.all_data['Accused Arrested'].sum()}")
        
        summary_parts.append(f"Districts Affected: {len(self.all_data['District'].unique())}")
        summary_parts.append(f"Time Period: {self.all_data['Year'].min()} to {self.all_data['Year'].max()}")
        
        # Split the summary into pages (each page ~50 lines)
        lines_per_page = 100
        current_page_lines = 0
        current_page_text = []
        
        for part in summary_parts:
            part_lines = part.count('\n') + 1
            if current_page_lines + part_lines > lines_per_page:
                # Save current page
                self._add_summary_page(pdf, "\n".join(current_page_text))
                current_page_text = [part]
                current_page_lines = part_lines
            else:
                current_page_text.append(part)
                current_page_lines += part_lines
        
        # Add the last page
        if current_page_text:
            self._add_summary_page(pdf, "\n".join(current_page_text))

    def _add_summary_page(self, pdf, text):
        """Helper to add a summary page with given text"""
        fig = plt.figure(figsize=(11, 11))
        plt.text(0.05, 0.95, text, 
                ha='left', va='top', fontsize=6, 
                family='monospace',
                bbox=dict(facecolor='white', alpha=0.9))
        plt.axis('off')
        pdf.savefig(fig)
        plt.close()

# Run the analyzer
if __name__ == "__main__":
    print("=== CRIME ANALYSIS STARTED ===")
    
    analyzer = EnhancedCrimeAnalyzer(
        excel_path='2_bihar_crime_data.xlsx',  # Update with your file path
        geojson_path='/Users/sakshamsingh/Downloads/bihar.geojson'  # Update with your GeoJSON path
    )
    
    analyzer.generate_report()
    print("\n=== ANALYSIS AND PREDICTION COMPLETE ===")