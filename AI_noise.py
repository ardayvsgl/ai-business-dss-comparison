import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# 1. Sentetik İş Verisi Oluşturma (Retail Sales Data)
def generate_business_data(n_samples=1000):
    np.random.seed(42)
    price = np.random.uniform(10, 100, n_samples)
    promotion = np.random.choice([0, 1], n_samples, p=[0.7, 0.3])
    day_of_week = np.random.randint(0, 7, n_samples)
    
    # Gerçek satış formülü (AI bunu keşfetmeye çalışacak)
    # Satışlar fiyatla ters orantılı, promosyonla doğru orantılı ve hafta sonu artıyor
    sales = (200 - price * 1.5) + (promotion * 50) + (day_of_week * 5) + np.random.normal(0, 5, n_samples)
    
    return pd.DataFrame({'Price': price, 'Promotion': promotion, 'DayOfWeek': day_of_week, 'Sales': sales})

df = generate_business_data()

# 2. Veri Hazırlığı
X = df[['Price', 'Promotion', 'DayOfWeek']]
y = df['Sales']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Model Eğitimi
# Geleneksel Model (Baseline: Linear Regression)
traditional_model = LinearRegression()
traditional_model.fit(X_train, y_train)

# Yapay Zeka Modeli (AI-Augmented: Random Forest)
ai_model = RandomForestRegressor(n_estimators=100, random_state=42)
ai_model.fit(X_train, y_train)

# 4. Performans Değerlendirme
trad_pred = traditional_model.predict(X_test)
ai_pred = ai_model.predict(X_test)

print("--- EXPERIMENT RESULTS ---")
print(f"Traditional Model (MAE): {mean_absolute_error(y_test, trad_pred):.2f}")
print(f"AI-Augmented Model (MAE): {mean_absolute_error(y_test, ai_pred):.2f}")

# 5. ABLATION STUDY (Veriye Gürültü/Noise Ekleme Testi)
def run_ablation(X_test, noise_level=0.2):
    X_noisy = X_test.copy()
    # Fiyat verisine gürültü ekleyerek sistemin güvenilirliğini test ediyoruz (RQ3)
    noise = np.random.normal(0, X_test['Price'].std() * noise_level, X_test.shape[0])
    X_noisy['Price'] += noise
    
    trad_noisy_mae = mean_absolute_error(y_test, traditional_model.predict(X_noisy))
    ai_noisy_mae = mean_absolute_error(y_test, ai_model.predict(X_noisy))
    
    return trad_noisy_mae, ai_noisy_mae

noise_levels = [0.1, 0.3, 0.5, 0.7]  # Gürültü seviyeleri (10% - 100%)
print("\n--- ABLATION STUDY (Data Quality vs. Error) ---")
for level in noise_levels:
    t_mae, a_mae = run_ablation(X_test, level)
    print(f"Noise Level {level*100}% -> Trad MAE: {t_mae:.2f}, AI MAE: {a_mae:.2f}")