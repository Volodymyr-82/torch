from pipeline import pipeline, X_train, y_train, X_test, y_test, y_original_test
import numpy as np
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt

if __name__ == '__main__':
    # Навчання одним рядком!
    pipeline.fit(X_train, y_train)
    y_pred_log = pipeline.predict(X_test)

    # Повертаємо до реальних одиниць (скасовуємо логарифм)
    y_pred_final = np.exp(y_pred_log)
    y_test_final = np.exp(y_original_test)


    final_mae = mean_absolute_error(y_test_final, y_pred_final)
    print(f"Фінальна помилка через Pipeline: {final_mae:,.2f}")


    # Налаштовуємо стиль
    plt.figure(figsize=(10, 8))

    # Малюємо точки (Реальне vs Прогноз)
    plt.scatter(y_test_final,  y_pred_final, alpha=0.4, color='teal', label='Прогнози')

    # Малюємо ідеальну лінію (де прогноз = реальності)
    max_val = max(y_test_final.max(),  y_pred_final.max())
    min_val = min(y_test_final.min(),  y_pred_final.min())
    plt.plot([min_val, max_val], [min_val, max_val], color='red', linestyle='--', label='Ідеальна лінія')

    plt.xlabel('Реальний Volume (одиниці)')
    plt.ylabel('Прогнозований Volume (одиниці)')
    plt.title('Візуалізація якості моделі: Реальні значення vs Прогнози')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()
