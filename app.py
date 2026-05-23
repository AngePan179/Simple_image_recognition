from flask import Flask, render_template, request, jsonify, send_from_directory
from flask_cors import CORS
import os
from werkzeug.utils import secure_filename
from model import ImageRecognizer
from database import db
from datetime import datetime
import json

app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app.config["UPLOAD_FOLDER"] = os.path.join(BASE_DIR, "static", "uploads")
app.config["LANDMARKS_FOLDER"] = os.path.join(BASE_DIR, "static", "landmarks")
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
app.config["ALLOWED_EXTENSIONS"] = {"png", "jpg", "jpeg"}

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
os.makedirs(app.config["LANDMARKS_FOLDER"], exist_ok=True)

current_location = None
current_recognizer = None
current_model_name = None


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in app.config["ALLOWED_EXTENSIONS"]
    )


def get_or_create_recognizer(model_name="dinov2_vits14"):
    """Создает или возвращает существующий распознаватель с нужной моделью"""
    global current_recognizer, current_model_name

    if current_recognizer is None or current_model_name != model_name:
        print(f"Загрузка модели: {model_name}")
        current_recognizer = ImageRecognizer(model_name=model_name)
        current_model_name = model_name

    return current_recognizer


@app.route("/")
def index():
    """Главная страница с картой"""
    all_locations = db.get_all_locations()
    return render_template("index.html", locations=json.dumps(all_locations))


@app.route("/upload", methods=["POST"])
def upload_file():
    """Обработка загрузки изображения и поиск координат"""
    global current_location

    if "file" not in request.files:
        return jsonify({"error": "Нет файла"}), 400

    file = request.files["file"]

    # Получаем выбранную модель из формы
    model_name = request.form.get("model", "dinov2_vits14")

    if file.filename == "":
        return jsonify({"error": "Файл не выбран"}), 400

    if file and allowed_file(file.filename):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = secure_filename(f"{timestamp}_{file.filename}")
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(filepath)

        try:
            # Получаем или создаем распознаватель с нужной моделью
            recognizer = get_or_create_recognizer(model_name)

            # Ищем похожие изображения
            results = recognizer.search_similar(filepath, top_k=5, min_similarity=0.3)

            enhanced_results = []
            best_match = None
            best_score = 0

            for result in results:
                place_info = db.get_place_info(result["image_path"])

                if place_info:
                    result.update(place_info)
                    enhanced_results.append(result)

                    if result["similarity"] > best_score:
                        best_score = result["similarity"]
                        best_match = result

            if (
                best_match
                and best_match.get("latitude")
                and best_match.get("longitude")
            ):
                current_location = {
                    "latitude": best_match["latitude"],
                    "longitude": best_match["longitude"],
                    "name": best_match.get("name", "Место"),
                    "similarity": best_match["similarity"],
                }

                db.save_search_result(
                    filename, best_match["filename"], best_match["similarity"]
                )
            else:
                current_location = None

            upload_url = f"/static/uploads/{filename}"

            return jsonify(
                {
                    "success": True,
                    "query_image": upload_url,
                    "results": enhanced_results,
                    "best_location": current_location,
                    "confidence": best_score if best_match else 0,
                    "model_used": model_name,
                }
            )

        except Exception as e:
            return jsonify({"error": str(e)}), 500

    return jsonify({"error": "Неподдерживаемый формат файла"}), 400


@app.route("/init", methods=["POST"])
def init_system():
    """Инициализация системы с указанной моделью"""
    try:
        data = request.get_json() or {}
        model_name = data.get("model", "dinov2_vits14")

        landmarks_dir = app.config["LANDMARKS_FOLDER"]

        if not os.path.exists(landmarks_dir) or len(os.listdir(landmarks_dir)) == 0:
            return (
                jsonify(
                    {
                        "success": False,
                        "error": f"Папка {landmarks_dir} пуста. Добавьте фотографии!",
                    }
                ),
                400,
            )

        # Загружаем или создаем распознаватель
        recognizer = get_or_create_recognizer(model_name)

        # ✅ ВАЖНО: используем РАЗНЫЙ кэш для каждой модели!
        cache_file = os.path.join(landmarks_dir, f"embeddings_cache_{model_name}.pkl")

        # Передаем путь к кэшу в build_index
        image_files = recognizer.build_index(landmarks_dir, cache_file=cache_file)

        # Проверяем, загрузился ли кэш или создался новый
        cache_loaded = os.path.exists(cache_file)

        return jsonify(
            {
                "success": True,
                "message": f"Система инициализирована! Модель: {model_name}, проиндексировано {len(image_files)} изображений",
                "images": image_files,
                "index_size": len(image_files),
                "model_name": model_name,
                "cache_loaded": cache_loaded,  # ← показываем, использовали ли кэш
                "cache_file": cache_file,  # ← для отладки
            }
        )

    except Exception as e:
        import traceback

        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/status")
def status():
    """Проверка статуса системы"""
    all_locations = db.get_all_locations()
    status = {
        "initialized": current_recognizer is not None
        and current_recognizer.index is not None,
        "model_loaded": current_recognizer is not None
        and current_recognizer.model is not None,
        "current_model": current_model_name or "не загружена",
        "index_size": (
            len(current_recognizer.image_paths)
            if current_recognizer and current_recognizer.image_paths
            else 0
        ),
        "landmarks_count": len(all_locations),
    }
    return jsonify(status)


@app.route("/get_location")
def get_location():
    """Возвращает текущие координаты для отображения на карте"""
    global current_location
    return jsonify(current_location or {"error": "Нет данных"})


@app.route("/static/<path:filename>")
def serve_static(filename):
    """Отдача статических файлов"""
    return send_from_directory("static", filename)


@app.route("/landmarks_data")
def landmarks_data():
    """Возвращает все данные для карты"""
    locations = db.get_all_locations()

    features = []
    for loc in locations:
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [loc["longitude"], loc["latitude"]],
                },
                "properties": {
                    "name": loc.get("name", loc.get("heading", "Место")),
                    "filename": loc["filename"],
                    "type": "place",
                },
            }
        )

    return jsonify({"type": "FeatureCollection", "features": features})


if __name__ == "__main__":
    print("📍 Система распознавания мест Севастополя")
    print(f"База данных: {len(db.get_all_locations())} мест")
    print(f"Папка с фото: {app.config['LANDMARKS_FOLDER']}")
    print(f"Папка загрузок: {app.config['UPLOAD_FOLDER']}")
    print("Откройте http://localhost:5000")

    app.run(debug=True, host="0.0.0.0", port=5000)
