import pandas as pd
import os
import numpy as np


class PlaceDatabase:
    def __init__(self, csv_path=None):
        # Автоматическое определение пути
        if csv_path is None:
            current_dir = os.path.dirname(os.path.abspath(__file__))
            csv_path = os.path.join(current_dir, "landmarks.csv")

        self.csv_path = csv_path
        print(f"Ищу CSV файл: {os.path.abspath(csv_path)}")
        self.load_data()

    def load_data(self):
        """Загружает CSV с координатами"""
        if not os.path.exists(self.csv_path):
            print(f"Файл {self.csv_path} не найден!")
            self.df = pd.DataFrame(
                columns=["filename", "latitude", "longitude", "heading"]
            )
            return

        self.df = pd.read_csv(self.csv_path)
        print(f"Загружено {len(self.df)} мест из {self.csv_path}")

        # Фильтруем только валидные
        if "is_valid" in self.df.columns:
            self.df = self.df[self.df["is_valid"] == True]

        # Выводим пример данных для проверки
        if len(self.df) > 0:
            print(f"Пример данных:")
            for i in range(min(3, len(self.df))):
                row = self.df.iloc[i]
                print(
                    f"   - {row['filename']}: ({row['latitude']}, {row['longitude']})"
                )

    def get_place_info(self, filename):
        """Получает координаты по имени файла"""
        basename = os.path.basename(filename)
        row = self.df[self.df["filename"] == basename]

        if not row.empty:
            # ВАЖНО: конвертируем numpy типы в стандартные Python типы
            return {
                "filename": str(basename),  # str
                "latitude": float(row.iloc[0]["latitude"]),  # float
                "longitude": float(row.iloc[0]["longitude"]),  # float
                "name": str(
                    row.iloc[0].get("heading", basename.replace(".jpg", ""))
                ),  # str
            }
        return None

    def get_all_locations(self):
        """Все места для карты"""
        result = []
        for _, row in self.df.iterrows():
            result.append(
                {
                    "filename": str(row["filename"]),  # конвертируем в str
                    "latitude": float(row["latitude"]),  # конвертируем в float
                    "longitude": float(row["longitude"]),  # конвертируем в float
                    "heading": str(
                        row.get("heading", row["filename"])
                    ),  # конвертируем в str
                }
            )
        return result

    def save_search_result(self, query_image, matched_place, similarity):
        """Логирование результатов"""
        import csv
        from datetime import datetime

        log_file = os.path.join(os.path.dirname(__file__), "recognition_log.csv")
        exists = os.path.exists(log_file)

        with open(log_file, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not exists:
                writer.writerow(
                    ["timestamp", "query_image", "matched_place", "similarity"]
                )
            writer.writerow([datetime.now(), query_image, matched_place, similarity])


db = PlaceDatabase()
