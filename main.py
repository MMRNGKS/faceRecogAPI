import os
import sys
from io import BytesIO
from urllib.parse import urlparse

import face_recognition
import firebase_admin
import requests
from firebase_admin import auth, credentials, firestore
from flask import Flask, jsonify, request
from PIL import Image, UnidentifiedImageError

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ANTI_SPOOF_DIR = os.path.join(BASE_DIR, "Silent-Face-Anti-Spoofing")
# Make the anti-spoofing package importable without relying on IDE path settings
# (otherwise `import test` resolves to Python's built-in `test` package).
sys.path.insert(0, ANTI_SPOOF_DIR)
from test import test  # noqa: E402

app = Flask(__name__)
# Reject request bodies larger than 10 MB before they are read.
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# The service account key is read from a path outside the repo (see .gitignore).
cred_path = os.environ.get("FIREBASE_CREDENTIALS", os.path.join(BASE_DIR, "serviceAccountKey.json"))
firebase_admin.initialize_app(credentials.Certificate(cred_path))
db = firestore.client()

# Set the tolerance level for face comparison
tolerance = 0.6

MODEL_DIR = os.path.join(ANTI_SPOOF_DIR, "resources", "anti_spoof_models")
MAX_IMAGE_PIXELS = 25_000_000  # e.g. 5000x5000; larger images are rejected
DOWNLOAD_TIMEOUT = 10  # seconds
# Stored face images may only be fetched from Firebase / Google Cloud Storage.
ALLOWED_IMAGE_HOSTS = ("firebasestorage.googleapis.com", "storage.googleapis.com")
ALLOWED_IMAGE_HOST_SUFFIXES = (".firebasestorage.app",)


class ImageError(Exception):
    pass


def check_image(data):
    """Raise ImageError unless `data` is a decodable image of reasonable size."""
    try:
        with Image.open(BytesIO(data)) as img:
            width, height = img.size
            img.verify()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, SyntaxError, ValueError):
        raise ImageError("Invalid image file")
    if width * height > MAX_IMAGE_PIXELS:
        raise ImageError("Image is too large")


def is_allowed_image_url(url):
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    return parsed.scheme == "https" and (
        host in ALLOWED_IMAGE_HOSTS or host.endswith(ALLOWED_IMAGE_HOST_SUFFIXES)
    )


def download_image(url):
    """Download a stored face image, refusing non-allowlisted hosts and oversized files."""
    if not isinstance(url, str) or not is_allowed_image_url(url):
        raise ImageError("Stored face image URL is not allowed")
    limit = app.config["MAX_CONTENT_LENGTH"]
    # Redirects are disabled so an allowed URL cannot bounce to an internal address.
    with requests.get(url, timeout=DOWNLOAD_TIMEOUT, stream=True, allow_redirects=False) as response:
        response.raise_for_status()
        data = BytesIO()
        for chunk in response.iter_content(64 * 1024):
            data.write(chunk)
            if data.tell() > limit:
                raise ImageError("Stored face image is too large")
    content = data.getvalue()
    check_image(content)
    return content


def get_authenticated_uid():
    """Return the Firebase Auth uid from the `Authorization: Bearer <ID token>` header, or None."""
    header = request.headers.get("Authorization", "")
    if not header.startswith("Bearer "):
        return None
    try:
        return auth.verify_id_token(header[len("Bearer "):])["uid"]
    except (ValueError, auth.InvalidIdTokenError, auth.ExpiredIdTokenError,
            auth.RevokedIdTokenError, auth.CertificateFetchError, auth.UserDisabledError):
        return None


@app.errorhandler(413)
def too_large(_error):
    return jsonify({"error": "Upload is too large"}), 413


@app.errorhandler(500)
def internal_error(_error):
    # Never send stack traces or internal details to the client.
    return jsonify({"error": "Internal server error"}), 500


@app.route('/')
def home():
    return 'Hello, this is your Flask app!'


@app.route('/compare_faces', methods=['POST'])
def compare_faces():
    uid = get_authenticated_uid()
    if uid is None:
        return jsonify({"error": "Authentication required"}), 401

    # Users can only verify their own account. The Users document ID must be the Firebase Auth uid.
    user_id = request.form.get('id', uid)
    if user_id != uid:
        return jsonify({"error": "Forbidden"}), 403

    # Receive image data from the React Native app
    image_file = request.files.get('file')
    if image_file is None:
        return jsonify({"error": "No image file provided"}), 400
    image_bytes = image_file.read()
    try:
        check_image(image_bytes)
    except ImageError as e:
        return jsonify({"error": str(e)}), 400

    # Load the stored face for this account
    account = db.collection('Users').document(user_id).get()
    if not account.exists:
        return jsonify({"error": "User not found"}), 404
    account_name = account.get('name')
    account_image_url = account.get('face')

    try:
        account_image_bytes = download_image(account_image_url)
    except (ImageError, requests.RequestException):
        app.logger.exception("Could not load stored face image for user %s", user_id)
        return jsonify({"error": "Could not load the stored face image"}), 502

    account_encodings = face_recognition.face_encodings(
        face_recognition.load_image_file(BytesIO(account_image_bytes)))
    if not account_encodings:
        app.logger.error("No face found in stored image for user %s", user_id)
        return jsonify({"error": "No face found in the stored face image"}), 422

    unknown_encodings = face_recognition.face_encodings(
        face_recognition.load_image_file(BytesIO(image_bytes)))
    if not unknown_encodings:
        return jsonify({"error": "No face found. Please try again"}), 400

    try:
        label = test(BytesIO(image_bytes), model_dir=MODEL_DIR, device_id=0)
    except ValueError:
        return jsonify({"error": "Invalid image file"}), 400

    if label != 1:
        return jsonify({"error": "Are you Spoofing? Please try again"})

    # See how far apart the test image is from the stored face
    distance = face_recognition.face_distance(account_encodings[:1], unknown_encodings[0])[0]
    if distance < tolerance:
        return jsonify({"identified_name": account_name})
    return jsonify({"error": "Unrecognized face. Please try again"})


if __name__ == '__main__':
    # Debug mode is off unless explicitly enabled; never enable it on a reachable host.
    # For production, run under a WSGI server (e.g. `waitress-serve main:app`) instead.
    app.run(
        debug=os.environ.get("FLASK_DEBUG") == "1",
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "5000")),
    )
