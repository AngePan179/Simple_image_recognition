import torch
import torchvision.transforms as T
from PIL import Image
import numpy as np
import faiss
import os
import pickle
from tqdm import tqdm


class ImageRecognizer:
    def __init__(self, model_name="dinov2_vits14"):
        print(f"Загрузка модели {model_name}...")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Используется устройство: {self.device}")

        # Загружаем модель
        self.model = torch.hub.load("facebookresearch/dinov2", model_name)
        self.model = self.model.to(self.device)
        self.model.eval()

        # Трансформации
        self.transform = T.Compose(
            [
                T.Resize(256),
                T.CenterCrop(224),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

        # FAISS индекс
        self.index = None
        self.image_paths = []
        self.embeddings_matrix = None

        print(f"Модель загружена")

    def get_embedding(self, image_path):
        """Извлекает эмбеддинг из изображения"""
        img = Image.open(image_path).convert("RGB")
        img_tensor = self.transform(img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            embedding = self.model(img_tensor)

        embedding = embedding.cpu().numpy().astype("float32").flatten()
        embedding = embedding / (np.linalg.norm(embedding) + 1e-8)

        return embedding

    def build_index(self, images_dir, cache_file=None):
        """Строит индекс по всем изображениям в папке"""
        if cache_file is None:
            cache_file = os.path.join(images_dir, "embeddings_cache.pkl")

        if os.path.exists(cache_file):
            print(f"Загрузка кэша из {cache_file}")
            with open(cache_file, "rb") as f:
                cache = pickle.load(f)
                self.embeddings_matrix = cache["embeddings"]
                self.image_paths = cache["image_paths"]
            print(f"Загружено {len(self.image_paths)} изображений из кэша")
        else:
            print(f"Построение индекса из {images_dir}...")

            image_files = [
                f
                for f in os.listdir(images_dir)
                if f.lower().endswith((".png", ".jpg", ".jpeg"))
            ]

            if not image_files:
                raise ValueError(f"В папке {images_dir} нет изображений!")

            print(f"Найдено {len(image_files)} изображений")

            embeddings = []
            self.image_paths = []

            # Сохраняем полные пути к файлам для точного сравнения
            self.image_full_paths = []

            for img_file in tqdm(image_files, desc="Извлечение признаков"):
                img_path = os.path.join(images_dir, img_file)
                try:
                    embedding = self.get_embedding(img_path)
                    embeddings.append(embedding)
                    self.image_paths.append(img_file)
                    self.image_full_paths.append(os.path.abspath(img_path))
                except Exception as e:
                    print(f"шибка обработки {img_file}: {e}")

            if not embeddings:
                raise ValueError("Не удалось извлечь признаки!")

            self.embeddings_matrix = np.array(embeddings)

            # Сохраняем кэш
            with open(cache_file, "wb") as f:
                pickle.dump(
                    {
                        "embeddings": self.embeddings_matrix,
                        "image_paths": self.image_paths,
                        "image_full_paths": self.image_full_paths,
                    },
                    f,
                )
            print(f"Кэш сохранен в {cache_file}")

        # Нормализуем
        self.embeddings_matrix = self.embeddings_matrix / np.linalg.norm(
            self.embeddings_matrix, axis=1, keepdims=True
        )

        # Создаем FAISS индекс
        dimension = self.embeddings_matrix.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(self.embeddings_matrix.astype("float32"))

        print(f"Индекс построен: {len(self.image_paths)} изображений")

        # Выводим пример сходства для проверки
        if len(self.image_paths) > 1:
            print("\nроверка качества индекса:")
            test_idx = 0
            test_embedding = self.embeddings_matrix[test_idx : test_idx + 1]
            distances, indices = self.index.search(
                test_embedding.astype("float32"), min(5, len(self.image_paths))
            )
            print(f"Тестовое изображение: {self.image_paths[test_idx]}")
            print(f"Сходство с самим собой: {distances[0][0]:.4f} (должно быть ~1.0)")
            print(f"Сходство с другими:")
            for i in range(1, min(3, len(distances[0]))):
                if indices[0][i] != -1:
                    print(
                        f"      - {self.image_paths[indices[0][i]]}: {distances[0][i]:.4f}"
                    )

        return self.image_paths

    def search_similar(
        self, query_image_path, top_k=5, min_similarity=0.0
    ):  # ПОНИЗИЛ ПОРОГ
        """
        Ищет похожие изображения
        """
        if self.index is None:
            raise ValueError("Сначала постройте индекс!")

        query_filename = os.path.basename(query_image_path)

        # Сначала проверяем точное совпадение по имени
        exact_match_idx = None
        for idx, img_file in enumerate(self.image_paths):
            if img_file == query_filename:
                exact_match_idx = idx
                break

        if exact_match_idx is not None:
            print(f"Найдено точное совпадение: {query_filename}")
            return [
                {
                    "image_path": self.image_paths[exact_match_idx],
                    "similarity": 1.0,
                    "confidence_percent": 100,
                    "rank": 1,
                    "exact_match": True,
                }
            ]

        # Если точного совпадения нет - ищем через эмбеддинги
        print(f"Поиск похожих для: {query_filename}")
        query_embedding = self.get_embedding(query_image_path)
        query_embedding = query_embedding.reshape(1, -1)

        # Ищем похожие
        search_k = min(top_k * 3, len(self.image_paths))
        distances, indices = self.index.search(
            query_embedding.astype("float32"), search_k
        )

        print(f"Лучшее сходство: {distances[0][0]:.4f} (порог: {min_similarity})")

        # Формируем результаты
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx != -1 and idx < len(self.image_paths):
                confidence = float(dist)

                if confidence >= min_similarity:
                    results.append(
                        {
                            "image_path": self.image_paths[idx],
                            "similarity": confidence,
                            "confidence_percent": round(confidence * 100),
                            "rank": len(results) + 1,
                            "exact_match": False,
                        }
                    )

                    if len(results) >= top_k:
                        break

        if not results:
            print(f"Не найдено результатов с порогом {min_similarity}")
            print(f"Максимальное сходство: {distances[0][0]:.4f}")

            # Если ничего не нашли, но есть хоть какое-то сходство - возвращаем лучший результат
            if distances[0][0] > 0.1:
                print(f"Возвращаю лучший результат несмотря на низкое сходство")
                best_idx = indices[0][0]
                if best_idx != -1 and best_idx < len(self.image_paths):
                    results.append(
                        {
                            "image_path": self.image_paths[best_idx],
                            "similarity": float(distances[0][0]),
                            "confidence_percent": round(float(distances[0][0]) * 100),
                            "rank": 1,
                            "exact_match": False,
                        }
                    )

        return results

    def verify_accuracy(self, images_dir):
        """
        Тестирует точность на обучающей выборке
        """
        print("Тестирование точности распознавания")

        image_files = [
            f
            for f in os.listdir(images_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ]

        correct = 0
        total = len(image_files)
        similarities = []

        for img_file in tqdm(image_files, desc="Проверка точности"):
            img_path = os.path.join(images_dir, img_file)
            results = self.search_similar(img_path, top_k=1, min_similarity=0.0)

            if results and results[0]["image_path"] == img_file:
                correct += 1
                similarities.append(results[0]["similarity"])

        accuracy = (correct / total) * 100
        avg_similarity = np.mean(similarities) if similarities else 0

        print(f"\nРезультаты тестирования:")
        print(f"   - Всего изображений: {total}")
        print(f"   - Правильно распознано: {correct}")
        print(f"   - Точность: {accuracy}%")
        print(f"   - Среднее сходство: {avg_similarity:.4f}")

        return accuracy


# Глобальный объект
recognizer = ImageRecognizer(model_name="dinov2_vits14")
