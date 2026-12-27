from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
import os
import joblib
import numpy as np
import pandas as pd
import sqlite3
import random
from datetime import datetime, timedelta
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image as keras_image
from tensorflow.keras.models import load_model
import tensorflow as tf
from functools import wraps

# -------------------------
# Configuration
# -------------------------
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
SECRET_KEY = 'replace_with_a_secure_random_key'   
DB_NAME = os.path.join(BASE_DIR, "predictions.db")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.secret_key = SECRET_KEY
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# -------------------------
# Create SQLite DB if not exists (history kept + extended history + feedback)
# -------------------------
with sqlite3.connect(DB_NAME) as conn:
    conn.execute("""
    CREATE TABLE IF NOT EXISTS history(
        crop TEXT,
        stress_class TEXT,
        confidence REAL,
        drought TEXT,
        input_image TEXT,
        output_image TEXT,
        date TEXT
    )
    """)
   
    conn.execute("""
    CREATE TABLE IF NOT EXISTS history_ext(
        user_email TEXT,
        crop TEXT,
        stress_class TEXT,
        confidence REAL,
        drought TEXT,
        input_image TEXT,
        output_image TEXT,
        irrigation_suggestion TEXT,
        soil_card TEXT,
        drought_severity INTEGER,
        water_saving TEXT,
        date TEXT
    )
    """)
   
    conn.execute("""
    CREATE TABLE IF NOT EXISTS feedback(
        user_email TEXT,
        image TEXT,
        predicted_class TEXT,
        is_correct TEXT,
        note TEXT,
        date TEXT
    )
    """)


users = {}

def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user_email' not in session:
            flash("Please log in to access this page.", "warning")
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated

# -------------------------
# Load encoders & models
# -------------------------

le_dict = joblib.load(os.path.join(BASE_DIR, '..', 'label_encoders.pkl'))
rf_model = joblib.load(os.path.join(BASE_DIR, '..', 'rf_model.pkl'))
stress_models = {
    'maize':     load_model(os.path.join(BASE_DIR, '..', 'models', 'maize_model.keras')),
    'cotton':    load_model(os.path.join(BASE_DIR, '..', 'models', 'cotton_model.keras')),
    'rice':      load_model(os.path.join(BASE_DIR, '..', 'models', 'rice_model.keras')),
    'sugarcane': load_model(os.path.join(BASE_DIR, '..', 'models', 'sugarcane_model.keras')),
    'wheat':     load_model(os.path.join(BASE_DIR, '..', 'models', 'wheat_model.keras')),
}


labels = {
    'maize': ['Blight','Common_Rust','Gray_Leaf_Spot','Healthy'],
    'cotton': ['bacterial_blight','curl_virus','fussarium_wilt','healthy'],
    'rice': ['Bacterialblight','Blast','Brownspot','Tungro'],
    'sugarcane': ['Healthy','Mosaic','RedRot','Rust','Yellow'],
    'wheat': ['BrownRust','Healthy','Mildew','Septoria','YellowRust'],
}

stress_recs = {
    # Maize
    'Blight': 'Apply appropriate fungicide and remove infected leaves.',
    'Common_Rust': 'Use resistant maize varieties and ensure good air circulation.',
    'Gray_Leaf_Spot': 'Reduce leaf wetness duration, rotate crops, and remove infected debris.',
    'Healthy': 'Plant is healthy. Maintain optimal irrigation and routine monitoring.',

    # Cotton
    'bacterial_blight': 'Use copper-based bactericide, sanitize tools, and remove infected plants.',
    'curl_virus': 'Remove infected plants, control vector insects, and monitor fields regularly.',
    'fussarium_wilt': 'Use resistant rootstocks and apply soil solarization where needed.',
    'healthy': 'Plant is healthy. Maintain optimal irrigation and routine monitoring.',

    # Rice
    'Bacterialblight': 'Apply seed treatment, avoid excessive nitrogen, and manage water carefully.',
    'Blast': 'Ensure proper water management and apply appropriate fungicides if needed.',
    'Brownspot': 'Reduce leaf wetness and adjust nitrogen levels.',
    'Tungro': 'Remove infected plants and control vector insects.',

    # Sugarcane
    'Healthy': 'Plant is healthy. Maintain optimal irrigation and routine monitoring.',
    'Mosaic': 'Control aphid vectors and remove infected plants.',
    'RedRot': 'Maintain balanced fertilization and practice field sanitation.',
    'Rust': 'Apply sulfur-based sprays and maintain proper nutrition.',
    'Yellow': 'Monitor leaf color, adjust nitrogen, and ensure balanced fertilization.',

    # Wheat
    'BrownRust': 'Use resistant wheat varieties and apply fungicides if infection spreads.',
    'Healthy': 'Plant is healthy. Maintain optimal irrigation and routine monitoring.',
    'Mildew': 'Apply fungicides and improve air circulation in the field.',
    'Septoria': 'Practice crop rotation, remove infected debris, and apply fungicides.',
    'YellowRust': 'Plant resistant varieties and apply preventive fungicides.'
}


recommendations = {
    # ---------------- Maize ----------------
    "Blight": {
        "pesticide": "Mancozeb 75% WP, Copper Oxychloride, Propiconazole 25% EC, Azoxystrobin 250 SC, Tebuconazole 250 EC",
        "fertilizer": "Balanced NPK 20:20:20, Urea, DAP, Micronutrients (Zn, Fe), Organic compost"
    },
    "Common_Rust": {
        "pesticide": "Propiconazole 25% EC, Tebuconazole 250 EC, Triadimefon 25% EC, Hexaconazole 5% EC, Azoxystrobin 250 SC",
        "fertilizer": "Potassium-rich fertilizer, Balanced NPK 19:19:19, Urea, Compost, Micronutrients (Mn, Zn)"
    },
    "Gray_Leaf_Spot": {
        "pesticide": "Azoxystrobin 250 SC, Pyraclostrobin 20% WG, Propiconazole 25% EC, Tebuconazole 250 EC, Triazole mix",
        "fertilizer": "Nitrogen & Phosphorus balanced fertilizer, Urea, DAP, Compost, Micronutrients (Zn, B)"
    },
    "Healthy": {
        "pesticide": "Preventive sprays if needed: Neem oil, Biofungicides, Copper hydroxide, Bacillus subtilis, Sulphur 80% WP",
        "fertilizer": "Balanced NPK, Urea, Compost, Micronutrients (Zn, Fe), Foliar micronutrient spray"
    },

    # ---------------- Cotton ----------------
    "bacterial_blight": {
        "pesticide": "Copper Oxychloride, Bordeaux mixture, Streptomycin 20% WP, Kasugamycin, Bacillus subtilis",
        "fertilizer": "Balanced NPK, Urea, Potash, Organic manure, Micronutrients (Zn, Fe)"
    },
    "curl_virus": {
        "pesticide": "Control vectors: Imidacloprid 17.8 SL, Thiamethoxam 25 WG, Acephate 75 SP, Neem oil, Spinosad 45 SC",
        "fertilizer": "Balanced NPK, Potash-rich fertilizer, Micronutrients (Mg, Zn), Organic compost, Foliar nutrients"
    },
    "fussarium_wilt": {
        "pesticide": "Trichoderma bio-control, Carbendazim 50 WP, Thiophanate-methyl 70 WP, Copper fungicide, Bacillus subtilis",
        "fertilizer": "Compost, Neem cake, Balanced NPK, Urea, Micronutrients (B, Zn)"
    },
    "healthy": {
        "pesticide": "Preventive sprays if needed: Neem oil, Copper hydroxide, Bacillus subtilis, Sulphur, Azadirachtin",
        "fertilizer": "Balanced NPK, Compost, Foliar micronutrients, Urea, Organic amendments"
    },

    # ---------------- Rice ----------------
    "Bacterialblight": {
        "pesticide": "Copper Oxychloride, Streptomycin 20% WP, Kasugamycin, Copper hydroxide, Bacillus subtilis",
        "fertilizer": "Balanced NPK, Urea, DAP, Zinc sulfate, Compost"
    },
    "Blast": {
        "pesticide": "Tricyclazole 75 WP, Propiconazole 25% EC, Azoxystrobin 250 SC, Carbendazim 50 WP, Tebuconazole 250 EC",
        "fertilizer": "Balanced NPK, Urea, Micronutrients (Zn, B), Compost, DAP"
    },
    "Brownspot": {
        "pesticide": "Mancozeb 75% WP, Propiconazole 25% EC, Hexaconazole 5% EC, Tricyclazole 75 WP, Azoxystrobin 250 SC",
        "fertilizer": "Balanced NPK, Urea, Potash, Micronutrients (Zn, Fe), Compost"
    },
    "Tungro": {
        "pesticide": "Control vectors: Imidacloprid 17.8 SL, Thiamethoxam 25 WG, Acephate 75 SP, Neem oil, Spinosad 45 SC",
        "fertilizer": "Balanced NPK, Urea, DAP, Potash, Organic compost"
    },

    # ---------------- Sugarcane ----------------
    "Healthy": {
        "pesticide": "Preventive sprays: Neem oil, Sulphur 80% WP, Bacillus subtilis, Copper hydroxide, Azadirachtin",
        "fertilizer": "Balanced NPK, Urea, Compost, Foliar micronutrients, Potash"
    },
    "Mosaic": {
        "pesticide": "Control vectors: Imidacloprid 17.8 SL, Thiamethoxam 25 WG, Acephate 75 SP, Neem oil, Spinosad 45 SC",
        "fertilizer": "Balanced NPK, Urea, Potash, Micronutrients (Zn, B), Organic compost"
    },
    "RedRot": {
        "pesticide": "Carbendazim 50 WP, Trichoderma bio-control, Propiconazole 25% EC, Tebuconazole 250 EC, Azoxystrobin 250 SC",
        "fertilizer": "Balanced NPK, Urea, Potash, Micronutrients (Zn, Fe), Organic compost"
    },
    "Rust": {
        "pesticide": "Sulphur 80% WP, Propiconazole 25% EC, Tebuconazole 250 EC, Azoxystrobin 250 SC, Hexaconazole 5% EC",
        "fertilizer": "Balanced NPK, Urea, Potash, Micronutrients (Zn, Mn), Compost"
    },
    "Yellow": {
        "pesticide": "Preventive sprays: Neem oil, Sulphur 80% WP, Copper hydroxide, Bacillus subtilis, Azadirachtin",
        "fertilizer": "Balanced NPK, Urea, Potash, Micronutrients (Zn, Fe), Compost"
    },

    # ---------------- Wheat ----------------
    "BrownRust": {
        "pesticide": "Propiconazole 25% EC, Tebuconazole 250 EC, Triadimefon 25% EC, Hexaconazole 5% EC, Azoxystrobin 250 SC",
        "fertilizer": "Balanced NPK, Urea, Potash, DAP, Micronutrients (Zn, Fe)"
    },
    "Healthy": {
        "pesticide": "Preventive sprays: Neem oil, Bacillus subtilis, Sulphur 80% WP, Copper hydroxide, Azadirachtin",
        "fertilizer": "Balanced NPK, Urea, Compost, Foliar micronutrients, Potash"
    },
    "Mildew": {
        "pesticide": "Sulphur 80% WP, Propiconazole 25% EC, Tebuconazole 250 EC, Azoxystrobin 250 SC, Hexaconazole 5% EC",
        "fertilizer": "Balanced NPK, Urea, Compost, Micronutrients (Zn, Mn), Foliar spray"
    },
    "Septoria": {
        "pesticide": "Carbendazim 50 WP, Mancozeb 75% WP, Propiconazole 25% EC, Tebuconazole 250 EC, Azoxystrobin 250 SC",
        "fertilizer": "Balanced NPK, Urea, DAP, Compost, Micronutrients (Zn, B)"
    },
    "YellowRust": {
        "pesticide": "Propiconazole 25% EC, Tebuconazole 250 EC, Triadimefon 25% EC, Hexaconazole 5% EC, Azoxystrobin 250 SC",
        "fertilizer": "Balanced NPK, Urea, Potash, Micronutrients (Zn, Fe), Compost"
    }
}


alt_solutions = {
    # ---------------- Maize ----------------
    "Blight": [
        "Remove infected leaves and crop residues to reduce pathogen spread.",
        "Rotate crops annually to reduce soil-borne pathogens.",
        "Apply biofungicides or chemical fungicides as recommended.",
        "Ensure proper spacing for air circulation and sunlight penetration.",
        "Maintain soil health with organic compost."
    ],
    "Common_Rust": [
        "Use rust-resistant maize varieties.",
        "Avoid planting maize continuously in the same field.",
        "Apply preventive fungicide sprays during high humidity.",
        "Ensure proper plant spacing to improve airflow.",
        "Regularly monitor and remove infected plants."
    ],
    "Gray_Leaf_Spot": [
        "Avoid overhead irrigation; use drip or furrow irrigation.",
        "Rotate crops to reduce pathogen buildup.",
        "Apply fungicides at early signs of infection.",
        "Maintain field sanitation by removing debris.",
        "Enhance plant nutrition with balanced fertilizers."
    ],
    "Healthy": [
        "Continue routine monitoring for early signs of stress.",
        "Maintain proper irrigation and fertilization.",
        "Use preventive measures: mulching, proper spacing, pest monitoring.",
        "Keep soil healthy with organic amendments."
    ],

    # ---------------- Cotton ----------------
    "bacterial_blight": [
        "Apply copper-based bactericides and sanitize tools.",
        "Avoid working in wet fields to prevent spread.",
        "Plant resistant varieties if available.",
        "Rotate cotton with non-host crops.",
        "Remove and destroy infected plants."
    ],
    "curl_virus": [
        "Control whitefly vectors with insecticides or neem-based sprays.",
        "Remove infected plants promptly.",
        "Use virus-resistant cotton varieties.",
        "Maintain field sanitation and proper plant spacing.",
        "Monitor crops regularly for early detection."
    ],
    "fussarium_wilt": [
        "Use Trichoderma-based bio-control agents.",
        "Rotate crops to reduce soil-borne pathogens.",
        "Apply organic amendments like compost and neem cake.",
        "Avoid waterlogging and maintain proper drainage.",
        "Plant resistant cotton varieties."
    ],
    "healthy": [
        "Continue good cultural practices: crop rotation, balanced fertilization.",
        "Preventive pest and disease monitoring.",
        "Maintain proper irrigation and soil health."
    ],

    # ---------------- Rice ----------------
    "Bacterialblight": [
        "Use resistant rice varieties.",
        "Apply copper bactericides or streptomycin as recommended.",
        "Ensure field sanitation and remove infected plants.",
        "Avoid excessive nitrogen application.",
        "Monitor water management to avoid water stress."
    ],
    "Blast": [
        "Apply fungicides like tricyclazole at early infection stages.",
        "Use blast-resistant rice varieties.",
        "Maintain proper plant spacing and airflow.",
        "Remove and burn infected crop residues.",
        "Avoid excessive nitrogen fertilization."
    ],
    "Brownspot": [
        "Apply recommended fungicides when symptoms appear.",
        "Maintain balanced NPK fertilization.",
        "Ensure proper irrigation and avoid drought stress.",
        "Remove infected crop residues.",
        "Rotate crops to reduce pathogen buildup."
    ],
    "Tungro": [
        "Control vector insects (leafhoppers) using insecticides.",
        "Use tungro-resistant rice varieties.",
        "Remove infected plants and prevent field spread.",
        "Ensure proper plant nutrition to reduce vulnerability.",
        "Maintain water levels to reduce stress."
    ],

    # ---------------- Sugarcane ----------------
    "Mosaic": [
        "Control aphid vectors with insecticides or neem-based sprays.",
        "Plant resistant sugarcane varieties.",
        "Remove infected plants to prevent spread.",
        "Practice crop rotation where feasible.",
        "Maintain soil health with organic amendments."
    ],
    "RedRot": [
        "Apply recommended fungicides.",
        "Use disease-free planting material.",
        "Rotate crops to reduce pathogen load.",
        "Remove infected canes and sanitize equipment.",
        "Maintain soil organic matter and balanced nutrition."
    ],
    "Rust": [
        "Use rust-resistant sugarcane varieties.",
        "Apply preventive fungicide sprays.",
        "Maintain proper irrigation and nutrient management.",
        "Remove infected leaves or canes promptly.",
        "Ensure good air circulation in plantations."
    ],
    "Yellow": [
        "Apply preventive fungicide sprays.",
        "Use resistant varieties if available.",
        "Maintain good field hygiene and remove infected plants.",
        "Monitor regularly for early detection.",
        "Enhance soil health and balanced fertilization."
    ],
    "Healthy": [
        "Maintain routine care: irrigation, fertilization, and monitoring.",
        "Apply preventive measures against pests and diseases.",
        "Keep soil fertile and avoid overwatering or stress."
    ],

    # ---------------- Wheat ----------------
    "BrownRust": [
        "Use rust-resistant wheat varieties.",
        "Apply recommended fungicides preventively.",
        "Maintain proper nitrogen and potassium levels.",
        "Monitor regularly for early infection.",
        "Remove or destroy infected plants to reduce spread."
    ],
    "Mildew": [
        "Apply fungicides like sulphur or triazole derivatives.",
        "Use resistant wheat varieties.",
        "Ensure proper spacing and avoid excessive humidity.",
        "Monitor fields regularly.",
        "Improve soil drainage if necessary."
    ],
    "Septoria": [
        "Apply recommended fungicides (Carbendazim, Mancozeb).",
        "Rotate crops and remove crop residues.",
        "Ensure good field sanitation and airflow.",
        "Maintain proper fertilization.",
        "Use resistant wheat varieties."
    ],
    "YellowRust": [
        "Plant yellow rust-resistant varieties.",
        "Apply preventive fungicides.",
        "Remove infected plants or residues.",
        "Maintain proper nitrogen and potassium balance.",
        "Regular field monitoring and early detection."
    ],
    "Healthy": [
        "Maintain proper irrigation and fertilization.",
        "Use preventive pest and disease monitoring.",
        "Keep soil healthy and rotate crops."
    ],

    # ---------------- Drought Levels ----------------
    "Severe Drought": [
        "Apply drip or micro-irrigation for efficient water use.",
        "Use drought-tolerant crop varieties.",
        "Mulch heavily to retain soil moisture.",
        "Reduce evaporation by irrigating at night.",
        "Stagger planting to optimize water usage."
    ],
    "Moderate Drought": [
        "Increase irrigation frequency slightly.",
        "Apply organic mulches to conserve moisture.",
        "Use soil moisture sensors to schedule irrigation.",
        "Monitor plant stress and adjust fertilizer application.",
        "Prioritize water for high-value crops or stages."
    ],
    "No Drought": [
        "Continue regular irrigation and monitoring.",
        "Maintain soil health and nutrient levels.",
        "Use mulches to prevent sudden moisture loss.",
        "Monitor for pests and diseases to avoid secondary stress.",
        "Plan crop rotation for long-term resilience."
    ]
}

drought_recs = {
    "No Drought": [
        "Soil moisture is sufficient; continue regular irrigation.",
        "Monitor crop growth and nutrient status.",
        "Maintain routine field hygiene and pest/disease control.",
        "Use mulches to prevent sudden moisture loss."
    ],
    "Moderate Drought": [
        "Increase irrigation frequency slightly, focusing on high-value crops.",
        "Apply organic mulches to conserve soil moisture.",
        "Use soil moisture sensors to schedule irrigation efficiently.",
        "Monitor plant stress indicators (leaf wilting, yellowing).",
        "Adjust fertilization carefully; avoid over-application."
    ],
    "Severe Drought": [
        "Implement drip or micro-irrigation for efficient water use.",
        "Use drought-tolerant crop varieties or stress-resilient hybrids.",
        "Apply heavy mulch to reduce evaporation and retain moisture.",
        "Irrigate during cooler hours (early morning or late evening) to reduce water loss.",
        "Prioritize water to critical growth stages or high-value crops.",
        "Consider staggering planting dates to optimize water availability."
    ]
}


precautions = {
    "stress": [
        "Maintain proper crop rotation to prevent pathogen buildup.",
        "Use certified, disease-free seeds and healthy seedlings.",
        "Regularly scout for pests and diseases; take early action.",
        "Avoid working in fields when foliage is wet to reduce infection risk.",
        "Sanitize tools and equipment to prevent spread of pathogens."
    ],
    "drought": [
        "Monitor soil moisture daily and adjust irrigation accordingly.",
        "Use mulching to reduce soil evaporation and conserve water.",
        "Avoid over-fertilization; excess fertilizer can increase plant stress.",
        "Apply irrigation at cooler times of the day to reduce water loss.",
        "Prioritize irrigation for young plants or high-value crops during water scarcity."
    ]
}


# -------------------------
# Utility functions
# -------------------------
def estimate_solution_cost(stress_class):
    costs = {
        "Blight": 20, "Common_Rust": 15, "Gray_Leaf_Spot": 18, "Rust": 12,
        "fussarium_wilt": 22
    }
    return costs.get(stress_class, 10)  # USD or local unit

def estimate_profit_saving(drought_level):
    saving = {"Severe Drought": 50, "Moderate Drought": 20, "No Drought": 0}
    return saving.get(drought_level, 0)

def alternative_crops_roi(crop):
    roi_dict = {
        "maize": ["Sorghum", "Millet"],
        "cotton": ["Soybean", "Sunflower"],
        "rice": ["Wheat", "Barley"]
    }
    return roi_dict.get(crop, [])

def soil_test_fertilizer(soil_card):
    # Use NPK % or OM %
    if soil_card['organic_matter_pct'] < 2.0:
        return "Add compost + balanced NPK"
    return "Maintain standard fertilization"

def preventive_measures():
    return [
        "Use mulching to conserve soil moisture",
        "Install drip irrigation",
        "Use pest nets and resistant seeds"
    ]

def allowed_file(fname):
    return '.' in fname and fname.rsplit('.',1)[1].lower() in ALLOWED_EXTENSIONS

def generate_drought_trend(crop_name):
    days = [datetime.now() - timedelta(days=i) for i in range(30)]
    severity = [random.randint(20, 90) for _ in range(30)]
    days.reverse(); severity.reverse()

    plt.figure(figsize=(8, 3))
    plt.plot(days, severity, marker='o')
    plt.title(f"Drought Severity Trend - {crop_name.capitalize()}")
    plt.xlabel("Date")
    plt.ylabel("Severity (%)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    path = os.path.join(app.config['UPLOAD_FOLDER'], f"drought_trend_{crop_name}.png")
    plt.savefig(path)
    plt.close()
    return f"uploads/drought_trend_{crop_name}.png"

def estimate_yield_loss(stress_class, confidence):
    try:
        confidence = float(confidence)
    except Exception:
        return "N/A"
    if stress_class in ["Blight","Common_Rust","Gray_Leaf_Spot","Rust",'bacterial_blight','curl_virus','fussarium_wilt','healthy'
                        'Bacterialblight','Blast','Brownspot','Tungro','Healthy','Mosaic','RedRot','Rust','Yellow','BrownRust','Healthy','Mildew','Septoria','YellowRust']:
        min_loss, max_loss = 10, 40
        percent = min_loss + (confidence/100.0)*(max_loss-min_loss)
        return f"{percent:.1f}"
    return "0"

# -------- irrigation & soil heuristics --------
def compute_irrigation_suggestion(crop, moi, temp, humidity, drought_level):
    base_l_per_m2 = {
        'maize': 6, 'cotton': 5, 'rice': 10, 'sugarcane': 8, 'wheat': 4
    }
    base = base_l_per_m2.get(crop, 5)
    factor = 1.0
    if drought_level == 'Severe Drought':
        factor *= 1.6
    elif drought_level == 'Moderate Drought':
        factor *= 1.25
    moi_factor = max(0.4, 1.0 - (moi/100.0))
    temp_factor = 1.0 + max(0, (temp - 25) * 0.02)
    hum_factor = 1.0 - min(0.3, humidity/200.0)
    liters = base * factor * moi_factor * temp_factor * hum_factor
    liters = max(0.5, round(liters, 2))
    frequency = "once today"
    if drought_level == 'Severe Drought':
        frequency = "twice/day (use drip or frequent small doses)"
    elif drought_level == 'Moderate Drought':
        frequency = "once/day"
    return f"Approx {liters} L/m² — {frequency}. (Heuristic)"

def compute_soil_card(soil_type, moi):
    soil_type = str(soil_type).lower()
    if 'sandy' in soil_type:
        pH = 6.2
        om = 1.0
        amend = "Add compost and organic matter; use mulch to retain moisture."
    elif 'clay' in soil_type:
        pH = 6.8
        om = 2.5
        amend = "Improve drainage, add gypsum if pH high, add organic matter."
    else:
        pH = 6.5
        om = 3.0
        amend = "Maintain organic mulches and balanced NPK."

    if moi < 30:
        amm = amend + " Soil moisture low — apply mulch and consider more organic matter."
    else:
        amm = amend

    return {
        "pH_estimate": round(pH, 1),
        "organic_matter_pct": round(om, 1),
        "recommendation": amm
    }

def water_saving_advice(moi, drought_level):
    tips = []
    if drought_level == 'Severe Drought':
        tips.append("Switch to drip irrigation and schedule irrigation at night to reduce evaporation.")
        tips.append("Use organic mulch and prioritize high-value plants.")
    elif drought_level == 'Moderate Drought':
        tips.append("Apply mulch and avoid overhead watering during midday.")
        tips.append("Use soil moisture sensors and water only when below threshold.")
    else:
        tips.append("Maintain scheduled irrigation, monitor moisture, and use mulches when possible.")
    if moi > 60:
        tips.append("Current MOI high — skip irrigation for a day or reduce volume.")
    elif moi < 30:
        tips.append("MOI low — prioritize irrigation to seedlings and high-value areas.")
    return tips

# --------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------

@app.route('/')
def landing():
    return render_template('landing.html')


@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        name = request.form.get('name','').strip()
        email = request.form.get('email','').strip().lower()
        password = request.form.get('password','')
        if not name or not email or not password:
            flash("Please fill out all fields.", "danger")
            return redirect(url_for('signup'))
        if email in users:
            flash("Email already registered.", "danger")
            return redirect(url_for('signup'))
        users[email] = {'name': name, 'password': password}
        flash("Registration successful! Please log in.", "success")
        return redirect(url_for('login'))
    return render_template('signup.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email','').strip().lower()
        password = request.form.get('password','')
        user = users.get(email)
        if user and user['password'] == password:
            session['user_email'] = email
            flash(f"Welcome back, {user['name']}!", "success")
            return redirect(url_for('dashboard'))
        flash("Invalid credentials.", "danger")
        return redirect(url_for('login'))
    return render_template('login.html')


@app.route('/logout')
def logout():
    session.pop('user_email', None)
    flash("You have been logged out.", "info")
    return redirect(url_for('landing'))


@app.route('/dashboard')
@login_required
def dashboard():
    # If you have a dashboard page, render it; otherwise redirect to index
    return redirect(url_for('index'))


@app.route('/index', methods=['GET','POST'])
@login_required
def index():
    if request.method == 'POST':
        file = request.files.get('image')
        crop = request.form.get('crop','').strip().lower()
        soil = request.form.get('soil','').strip().title()
        stage = request.form.get('stage','').strip().capitalize()
        try:
            moi  = int(request.form.get('moi', 0))
            temp = float(request.form.get('temp', 0.0))
            hum  = float(request.form.get('humidity', 0.0))
        except Exception:
            flash("Invalid numeric inputs.", "danger")
            return redirect(url_for('index'))

        if not file or not allowed_file(file.filename) or crop not in stress_models:
            flash("Please upload a valid image and select a supported crop.", "warning")
            return redirect(url_for('index'))

    
        # --------------------------------------------------
        # HANDLE "OTHER" CROP (FIXED & CORRECT PLACE)
        # --------------------------------------------------
        if crop == "other":
            flash(
                "Sorry! This system currently supports only Maize, Cotton, Rice, Sugarcane, and Wheat.",
                "warning"
            )
            return redirect(url_for('index'))

        # --------------------------------------------------
        # Validate image and supported crops
        # --------------------------------------------------
        if not file or not allowed_file(file.filename) or crop not in stress_models:
            flash("Please upload a valid image and select a supported crop Sorry! This system currently supports only Maize, Cotton, Rice, Sugarcane, and Wheat.", "warning")
            return redirect(url_for('index'))

        # --------------------------------------------------
        # Save uploaded file
        # --------------------------------------------------
        original_filename = file.filename
        unique_suffix = datetime.now().strftime("%Y%m%d%H%M%S")
        fn = f"{unique_suffix}_{original_filename}"
        raw_path = os.path.join(app.config['UPLOAD_FOLDER'], fn)
        file.save(raw_path)

        # --------------------------------------------------
        # Model inference
        # --------------------------------------------------
        img224 = keras_image.load_img(raw_path, target_size=(224,224))
        arr = keras_image.img_to_array(img224) / 255.0
        preds = stress_models[crop].predict(np.expand_dims(arr,0))
        idx = int(np.argmax(preds))
        stress_class = labels[crop][idx]
        stress_conf  = float(preds[0][idx]) * 100.0

        # --------------------------------------------------
        # LOW CONFIDENCE / UNKNOWN LEAF
        # --------------------------------------------------
        UNKNOWN_CONF_THRESHOLD = 50.0
        if stress_conf < UNKNOWN_CONF_THRESHOLD:
            flash(
                f"Sorry! We could not confidently recognize this {crop.capitalize()} leaf. "
                "Please try another leaf or check supported crops.",
                "warning"
            )
            return redirect(url_for('index'))


        # ---------- Drought model ----------
        df = pd.DataFrame([{
            'crop ID': crop.capitalize(),
            'soil_type': soil,
            'Seedling Stage': stage,
            'MOI': moi,
            'temp': temp,
            'humidity': hum
        }])
        for col in ['crop ID','soil_type','Seedling Stage']:
            df[col] = le_dict[col].transform(df[col].astype(str))
        dr = rf_model.predict(df)[0]
        drought = le_dict['drought_level'].inverse_transform([dr])[0]

        # ---------- Image processing / annotation ----------
        disp_size = (300,300)
        img_disp = Image.open(raw_path).convert('RGB').resize(disp_size)
        resized_name = f"resized_{fn}"
        resized_path = os.path.join(app.config['UPLOAD_FOLDER'], resized_name)
        img_disp.save(resized_path)

        annotated = img_disp.copy()
        draw = ImageDraw.Draw(annotated)
        w,h = annotated.size
        pad = 10
        box = [pad,pad,w-pad,h-pad]
        draw.rectangle(box, outline='red', width=4)
        try:
            font = ImageFont.truetype('arial.ttf', 16)
        except:
            font = ImageFont.load_default()

        top_txt = f"{stress_class.upper()} DETECTED"
        bot_txt = f"Stress Level: {stress_conf:.1f}%"
        tb = draw.textbbox((0,0), top_txt, font=font)
        bb = draw.textbbox((0,0), bot_txt, font=font)
        t_w, t_h = tb[2]-tb[0], tb[3]-tb[1]
        b_w, b_h = bb[2]-bb[0], bb[3]-bb[1]

        y0 = max(box[1]-t_h-2*pad, 0)
        draw.rectangle([box[0],y0,box[0]+t_w+2*pad,y0+t_h+2*pad], fill='red')
        draw.text((box[0]+pad,y0+pad), top_txt, font=font, fill='white')

        y1 = min(box[3], h-b_h-2*pad)
        draw.rectangle([box[0],y1,box[0]+b_w+2*pad,y1+b_h+2*pad], fill='white')
        draw.text((box[0]+pad,y1+pad), bot_txt, font=font, fill='black')

        annotated_name = f"annotated_{fn}"
        annotated_path = os.path.join(app.config['UPLOAD_FOLDER'], annotated_name)
        annotated.save(annotated_path)

        # ---------- Save history ----------
        irrigation = compute_irrigation_suggestion(crop, moi, temp, hum, drought)
        soil_card = compute_soil_card(soil, moi)
        drought_sev_val = 2 if "severe" in drought.lower() else 1 if "moderate" in drought.lower() else 0
        water_saving_tips = water_saving_advice(moi, drought)

        with sqlite3.connect(DB_NAME) as conn:
            conn.execute(
                "INSERT INTO history_ext (user_email, crop, stress_class, confidence, drought, input_image, "
                "output_image, irrigation_suggestion, soil_card, drought_severity, water_saving, date) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    session.get('user_email'), crop, stress_class, float(stress_conf), drought,
                    f"uploads/{resized_name}", f"uploads/{annotated_name}",
                    irrigation, str(soil_card), drought_sev_val, "; ".join(water_saving_tips),
                    datetime.now().isoformat()
                )
            )

        drought_trend = generate_drought_trend(crop)

        # ---------- FIXED recommendation lookup ----------
        # normalize to avoid case/underscore mismatches
        norm_key = stress_class.strip().replace(" ", "_")
        recommendation = next(
            (v for k, v in stress_recs.items() if k.lower() == norm_key.lower()),
            "No specific recommendation available."
        )

        result = {
            'input_image':  f"uploads/{resized_name}",
            'output_image': f"uploads/{annotated_name}",
            'crop': crop,
            'stress_class': stress_class,
            'stress_conf': f"{stress_conf:.1f}",
            'drought': drought,
            'drought_trend': drought_trend,
            'recommendation': stress_recs.get(stress_class,''),
            'alternative_solutions': alt_solutions.get(stress_class, []),
            'drought_alternatives': alt_solutions.get(drought, []),
            'precaution': "<br>".join(precautions['stress'] + precautions['drought']),
            'yield_loss': estimate_yield_loss(stress_class, stress_conf),
            'pesticide': recommendations.get(stress_class,{}).get("pesticide","General fungicide recommended"),
            'fertilizer': recommendations.get(stress_class,{}).get("fertilizer","Balanced NPK recommended"),
            'irrigation_suggestion': irrigation,
            'soil_card': soil_card,
            'water_saving': water_saving_tips
        }

        return render_template('result.html', result=result)

    # GET request: show upload form
    return render_template('index.html')



@app.route('/history')
@login_required
def history():
    with sqlite3.connect(DB_NAME) as conn:
        rows = conn.execute("""
            SELECT user_email, crop, stress_class, confidence, drought,
                   input_image, output_image, irrigation_suggestion,
                   soil_card, drought_severity, water_saving, date
            FROM history_ext ORDER BY date DESC
        """).fetchall()
    return render_template('history.html', rows=rows)


@app.route("/feedback")
def feedback():
    return render_template("feedback.html")


@app.route("/submit_feedback", methods=["POST"])
def submit_feedback():
    name = request.form["name"]
    email = request.form["email"]
    message = request.form["message"]
    print(f"Feedback received from {name} ({email}): {message}")
    return f"<h2>Thank you for your feedback, {name}!</h2><a href='/'>Go Back</a>"


@app.route('/get_disease_info/<disease>')
def get_disease_info(disease):
    if disease in recommendations:
        return jsonify(recommendations[disease])
    return jsonify({"error": "No info found"}), 404


@app.route('/soil_card', methods=['POST'])
@login_required
def soil_card_api():
    soil_type = request.json.get('soil', '')
    moi = int(request.json.get('moi', 0))
    return jsonify(compute_soil_card(soil_type, moi))


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/contact")
def contact():
    return render_template("contact.html")
@app.route('/history_alt')
@login_required
def history_alt():
    return render_template("history.html")



@app.route("/submit_contact", methods=["POST"])
def submit_contact():
    name = request.form["name"]
    email = request.form["email"]
    message = request.form["message"]
    with open("contact_messages.txt", "a") as f:
        f.write(f"Name: {name}, Email: {email}, Message: {message}\n")
    return f"<h2>Thank you for reaching out, {name}!</h2><a href='/'>Go Back</a>"


# --------------------------------------------------------------------
# Run app
# --------------------------------------------------------------------
if __name__ == '__main__':
    app.run(debug=True)
    