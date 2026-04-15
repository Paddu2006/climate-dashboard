# ============================================
# Climate Dashboard
# Author: Padma Shree
# Phase 4 - Capstone Project 1
# Features: Live API data, temperature trends,
#           ML predictions, visualizations
# ============================================

import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from sklearn.linear_model import LinearRegression
import warnings
warnings.filterwarnings("ignore")

# ============================================
# PART 1: FETCH REAL WEATHER DATA
# ============================================

def fetch_weather_data(city="Bangalore", days=30):
    """
    Fetch real weather data from Open-Meteo API
    Free API - no API key required!
    """
    # Coordinates for major Indian cities
    cities = {
        "Bangalore": {"lat": 12.9716, "lon": 77.5946},
        "Mumbai": {"lat": 19.0760, "lon": 72.8777},
        "Delhi": {"lat": 28.6139, "lon": 77.2090},
        "Chennai": {"lat": 13.0827, "lon": 80.2707},
        "Kolkata": {"lat": 22.5726, "lon": 88.3639},
        "Hyderabad": {"lat": 17.3850, "lon": 78.4867},
    }
    
    if city not in cities:
        city = "Bangalore"
    
    lat = cities[city]["lat"]
    lon = cities[city]["lon"]
    
    # Calculate date range
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days)
    
    # API URL
    url = f"https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date.strftime("%Y-%m-%d"),
        "end_date": end_date.strftime("%Y-%m-%d"),
        "daily": ["temperature_2m_max", "temperature_2m_min", 
                  "precipitation_sum", "rain_sum"],
        "timezone": "Asia/Kolkata"
    }
    
    print(f"   Fetching weather data for {city}...")
    
    try:
        response = requests.get(url, params=params)
        data = response.json()
        
        df = pd.DataFrame(data["daily"])
        df["date"] = pd.to_datetime(df["time"])
        df["temperature_avg"] = (df["temperature_2m_max"] + df["temperature_2m_min"]) / 2
        
        print(f"   Success! Retrieved {len(df)} days of data")
        return df, city
        
    except Exception as e:
        print(f"   API Error: {e}")
        print("   Generating sample data instead...")
        return generate_sample_data(city, days), city


def generate_sample_data(city, days=30):
    """Generate realistic sample data if API fails"""
    dates = pd.date_range(end=datetime.now(), periods=days, freq='D')
    
    # Seasonal patterns based on city
    if city in ["Delhi", "Kolkata"]:
        base_temp = 28
        amplitude = 8
    elif city in ["Mumbai", "Chennai"]:
        base_temp = 30
        amplitude = 5
    else:  # Bangalore
        base_temp = 24
        amplitude = 4
    
    np.random.seed(42)
    temperatures = base_temp + amplitude * np.sin(np.linspace(0, 2*np.pi, days)) + np.random.normal(0, 2, days)
    temperatures = np.clip(temperatures, 15, 40)
    
    df = pd.DataFrame({
        "date": dates,
        "temperature_2m_max": temperatures + 3,
        "temperature_2m_min": temperatures - 3,
        "temperature_avg": temperatures,
        "precipitation_sum": np.random.exponential(2, days),
    })
    
    return df

# ============================================
# PART 2: ML PREDICTION MODEL
# ============================================

def predict_future_temperature(df, days_ahead=365):
    """Predict future temperatures using Linear Regression"""
    
    # Prepare data
    df = df.copy()
    df["day_index"] = range(len(df))
    
    # Train model on historical data
    X = df[["day_index"]].values
    y = df["temperature_avg"].values
    
    model = LinearRegression()
    model.fit(X, y)
    
    # Predict future
    last_day = len(df)
    future_days = np.arange(last_day, last_day + days_ahead).reshape(-1, 1)
    predictions = model.predict(future_days)
    
    # Create future dates
    last_date = df["date"].max()
    future_dates = [last_date + timedelta(days=i+1) for i in range(days_ahead)]
    
    return future_dates, predictions, model

# ============================================
# PART 3: VISUALIZATION
# ============================================

def create_dashboard(df, city, future_dates, predictions):
    """Create beautiful climate dashboard"""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"🌍 Climate Dashboard — {city}", fontsize=16, fontweight="bold")
    
    # Chart 1: Temperature trend (last 30 days)
    ax1 = axes[0, 0]
    recent = df.tail(30)
    ax1.plot(recent["date"], recent["temperature_avg"], 
             'b-o', linewidth=2, markersize=4, label="Avg Temperature")
    ax1.fill_between(recent["date"], recent["temperature_2m_min"], 
                     recent["temperature_2m_max"], alpha=0.3, color="blue")
    ax1.set_title("Temperature Trend (Last 30 Days)", fontweight="bold")
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Temperature (°C)")
    ax1.tick_params(axis='x', rotation=45)
    ax1.legend()
    
    # Chart 2: Future prediction
    ax2 = axes[0, 1]
    # Plot last 90 days of history
    last_90 = df.tail(90)
    ax2.plot(last_90["date"], last_90["temperature_avg"], 
             'b-', linewidth=2, label="Historical")
    # Plot predictions
    ax2.plot(future_dates[:180], predictions[:180], 
             'r--', linewidth=2, label="Predicted")
    ax2.set_title(f"Temperature Forecast (Next 6 Months)", fontweight="bold")
    ax2.set_xlabel("Date")
    ax2.set_ylabel("Temperature (°C)")
    ax2.tick_params(axis='x', rotation=45)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Chart 3: Precipitation
    ax3 = axes[1, 0]
    last_60 = df.tail(60)
    colors = ['blue' if x > 5 else 'lightblue' for x in last_60["precipitation_sum"]]
    ax3.bar(last_60["date"], last_60["precipitation_sum"], color=colors, edgecolor='black')
    ax3.set_title("Precipitation (Last 60 Days)", fontweight="bold")
    ax3.set_xlabel("Date")
    ax3.set_ylabel("Precipitation (mm)")
    ax3.tick_params(axis='x', rotation=45)
    
    # Chart 4: Temperature distribution
    ax4 = axes[1, 1]
    ax4.hist(df["temperature_avg"], bins=20, color='orange', edgecolor='black', alpha=0.7)
    ax4.axvline(df["temperature_avg"].mean(), color='red', linestyle='--', 
                linewidth=2, label=f"Mean: {df['temperature_avg'].mean():.1f}°C")
    ax4.set_title("Temperature Distribution", fontweight="bold")
    ax4.set_xlabel("Temperature (°C)")
    ax4.set_ylabel("Frequency")
    ax4.legend()
    
    plt.tight_layout()
    filename = f"climate_dashboard_{city}.png"
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"   Dashboard saved: {filename}")
    return filename

# ============================================
# PART 4: STATISTICS REPORT
# ============================================

def generate_report(df, city, predictions):
    """Generate climate statistics report"""
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"climate_report_{city}_{timestamp}.txt"
    
    avg_temp = df["temperature_avg"].mean()
    max_temp = df["temperature_2m_max"].max()
    min_temp = df["temperature_2m_min"].min()
    total_rain = df["precipitation_sum"].sum()
    rainy_days = (df["precipitation_sum"] > 1).sum()
    
    future_avg = np.mean(predictions[:180])
    future_max = np.max(predictions[:180])
    future_min = np.min(predictions[:180])
    
    with open(filename, "w") as f:
        f.write("="*60 + "\n")
        f.write("CLIMATE DASHBOARD REPORT\n")
        f.write(f"Generated: {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}\n")
        f.write(f"City: {city}\n")
        f.write("="*60 + "\n\n")
        
        f.write("HISTORICAL DATA SUMMARY\n")
        f.write("-"*40 + "\n")
        f.write(f"Data period      : {df['date'].min().strftime('%d-%m-%Y')} to {df['date'].max().strftime('%d-%m-%Y')}\n")
        f.write(f"Total days       : {len(df)}\n")
        f.write(f"Average temp     : {avg_temp:.1f}°C\n")
        f.write(f"Highest temp     : {max_temp:.1f}°C\n")
        f.write(f"Lowest temp      : {min_temp:.1f}°C\n")
        f.write(f"Total rainfall   : {total_rain:.1f} mm\n")
        f.write(f"Rainy days       : {rainy_days}\n\n")
        
        f.write("FORECAST SUMMARY (Next 6 months)\n")
        f.write("-"*40 + "\n")
        f.write(f"Predicted avg    : {future_avg:.1f}°C\n")
        f.write(f"Predicted max    : {future_max:.1f}°C\n")
        f.write(f"Predicted min    : {future_min:.1f}°C\n\n")
        
        f.write("CLIMATE INSIGHTS\n")
        f.write("-"*40 + "\n")
        if avg_temp > 30:
            f.write("• This city has hot climate throughout the year\n")
        elif avg_temp > 25:
            f.write("• This city has warm climate\n")
        else:
            f.write("• This city has moderate/pleasant climate\n")
        
        if total_rain > 500:
            f.write("• High rainfall region — prepare for monsoon season\n")
        elif total_rain > 200:
            f.write("• Moderate rainfall region\n")
        else:
            f.write("• Low rainfall region — water conservation important\n")
        
        f.write("\n" + "="*60 + "\n")
        f.write("Report generated by Climate Dashboard\n")
        f.write("Author: Padma Shree | Phase 4 - Capstone Project 1\n")
        f.write("="*60 + "\n")
    
    print(f"   Report saved: {filename}")
    return filename

# ============================================
# PART 5: MAIN MENU
# ============================================

def show_menu():
    print("\n" + "="*50)
    print("  🌍 CLIMATE DASHBOARD")
    print("="*50)
    print("  1. View Bangalore climate")
    print("  2. View Mumbai climate")
    print("  3. View Delhi climate")
    print("  4. View Chennai climate")
    print("  5. View Kolkata climate")
    print("  6. View Hyderabad climate")
    print("  0. Exit")
    print("="*50)

# ============================================
# MAIN
# ============================================

if __name__ == "__main__":
    print("\n" + "="*50)
    print("    CLIMATE DASHBOARD")
    print("    Author: Padma Shree | Phase 4 - Capstone Project 1")
    print("="*50)
    
    cities = {
        "1": "Bangalore", "2": "Mumbai", "3": "Delhi",
        "4": "Chennai", "5": "Kolkata", "6": "Hyderabad"
    }
    
    while True:
        show_menu()
        choice = input("\nEnter choice (0-6): ").strip()
        
        if choice == "0":
            print("\n   Thank you for using Climate Dashboard! 🌍")
            break
        
        if choice in cities:
            city = cities[choice]
            print(f"\n   Loading data for {city}...")
            
            # Fetch data
            df, city_name = fetch_weather_data(city, days=180)
            
            # Train model and predict
            print("   Training prediction model...")
            future_dates, predictions, model = predict_future_temperature(df, days_ahead=365)
            
            # Create visualization
            print("   Generating dashboard...")
            dashboard_file = create_dashboard(df, city_name, future_dates, predictions)
            
            # Generate report
            print("   Generating climate report...")
            report_file = generate_report(df, city_name, predictions)
            
            print(f"\n   ✅ Complete! Check {dashboard_file} and {report_file}")
            
        else:
            print("   Invalid choice! Please enter 0-6")