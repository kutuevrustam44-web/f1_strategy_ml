# ML-модуль: предсказание времени круга (FastF1, сезон 2021)

## Запуск (3 шага)
```bash
pip install -r requirements.txt
python build_dataset.py   # скачивает 22 гонки 2021 -> data/laps_2021.csv (первый раз ~15-30 мин, дальше кэш)
python train.py           # обучение, метрики, графики -> models/, reports/
```

## Как это работает
- Датасет: чистые круги (зелёный флаг, без пит-входа, не 1-й круг).
- Цель: `Delta = LapTime - TrackRef`, где TrackRef — опорный темп трассы (быстрейшие 10% сухих кругов).
  Поэтому модель переносится на трассы из `TRACKS_DATABASE`: итог = `base_lap_time + Delta`.
- Признаки: компаунд, возраст шины, масса топлива (110 кг → 0), температура трассы/воздуха,
  влажность, дождь, отрыв до машины впереди, грязный воздух, out-lap, индекс силы машины.
- Модель: HistGradientBoostingRegressor с монотонными ограничениями
  (старше шина → не быстрее, больше топлива → не быстрее).
- Валидация: GroupKFold по гонкам (проверка на трассах, которых модель не видела).
- Бейзлайны: среднее по компаунду и линейная модель «износ + топливо» (формализация multi_analyses.py).

## Подключение к app.py
```python
from ml.predictor import LapTimePredictor
ML = LapTimePredictor()

# в TyrePhysics.compute_lap_time для сухих слик-кругов:
if ML.available and self.composition in SLICK_COMPOUNDS and self.weather == "Dry":
    return ML.predict(self.base_lap_time, self.composition, self.age,
                      lap, total_laps, self.track_temperature,
                      gap_ahead=0.8 if self.dirty_air else 10.0,
                      out_lap=self.PIT_OUT_LAP)
# иначе — прежняя физика (дождь, cliff, повреждения, SC)
```
Гибридный подход: ML — для темпа на сухом, физика — для редких событий (дождь, пробой, крыло).
