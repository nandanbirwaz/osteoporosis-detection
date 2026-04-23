import os
from flask import Flask, render_template, request, flash, redirect, url_for, session
from functools import wraps
from werkzeug.utils import secure_filename
from predict_logic import process_and_predict

app = Flask(__name__)
app.secret_key = "super_secret_key"  # needed for flashing messages

# Configure upload and output folders
UPLOAD_FOLDER = os.path.join('static', 'uploads')
OUTPUT_FOLDER = os.path.join('static', 'outputs')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['OUTPUT_FOLDER'] = OUTPUT_FOLDER

# Ensure directories exist (in case command line creation failed or running on anew system)
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs('templates', exist_ok=True)

@app.after_request
def add_header(response):
    """
    Prevent the browser from caching secure pages so the 
    user is correctly prompted for login when going 'back'.
    """
    response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    return response

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Predefined doctor credentials
DOCTOR_USERNAME = "doctor"
DOCTOR_PASSWORD = "password"

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not session.get('logged_in'):
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        if username == DOCTOR_USERNAME and password == DOCTOR_PASSWORD:
            session['logged_in'] = True
            return redirect(url_for('index'))
        else:
            flash('Invalid username or password')
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('logged_in', None)
    return redirect(url_for('login'))

@app.route('/', methods=['GET'])
@login_required
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
@login_required
def predict():
    if 'file' not in request.files:
        flash('No file part')
        return redirect(url_for('index'))
    file = request.files['file']
    if file.filename == '':
        flash('No selected file')
        return redirect(url_for('index'))
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)

        # Run prediction
        try:
            results = process_and_predict(file_path, app.config['OUTPUT_FOLDER'])
            if "error" in results:
                flash(results["error"])
                return redirect(url_for('index'))
            
            # Add original image path for the template
            results['original_filename'] = filename
            return render_template('index.html', results=results)
        except Exception as e:
            flash(f"Error during prediction: {e}")
            return redirect(url_for('index'))
    
    flash('Allowed image types are -> png, jpg, jpeg')
    return redirect(url_for('index'))

if __name__ == "__main__":
    app.run(debug=True)
