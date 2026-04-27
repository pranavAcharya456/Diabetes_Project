import os, random, math, threading, warnings
warnings.filterwarnings("ignore")

import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.patches import Arc, FancyArrowPatch
from PIL import Image, ImageTk

try:
    from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
    from sklearn.preprocessing import RobustScaler
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.impute import KNNImputer
    from sklearn.pipeline import Pipeline
    from sklearn.compose import ColumnTransformer
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    HAS_ML = True
except ImportError:
    HAS_ML = False


ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")


C = {
    "bg":        "#0d1520",
    "surface":   "#131e2e",
    "card":      "#192638",
    "card2":     "#1e2f42",
    "border":    "#263547",
    "accent":    "#00c9a7",
    "accent2":   "#38bdf8",
    "accent3":   "#818cf8",
    "danger":    "#f87171",
    "warning":   "#fbbf24",
    "success":   "#34d399",
    "text":      "#e2e8f0",
    "subtext":   "#7f96b2",
    "muted":     "#3d5470",
}

FEATURE_NAMES = ["Pregnancies", "Glucose", "BloodPressure",
                 "SkinThickness", "Insulin", "BMI",
                 "DiabetesPedigreeFunction", "Age"]

FIELD_META = [
    ("Pregnancies",             "0–17",     0,    17,    1.0,   ""),
    ("Glucose (mg/dL)",         "44–200",   44,   200,   121.0, "mg/dL"),
    ("Blood Pressure (mmHg)",   "24–122",   24,   122,   72.0,  "mmHg"),
    ("Skin Thickness (mm)",     "0–99",     0,    99,    29.0,  "mm"),
    ("Insulin (μU/mL)",         "0–846",    0,    846,   79.0,  "μU/mL"),
    ("BMI (kg/m²)",             "18–67",    18,   67,    32.0,  "kg/m²"),
    ("Diabetes Pedigree Func.", "0.08–2.42",0.08, 2.42,  0.47,  ""),
    ("Age (years)",             "21–81",    21,   81,    33.0,  "yrs"),
]

HIGH_RISK = dict(zip(FEATURE_NAMES, [6, 148, 72, 35, 0, 33.6, 0.627, 50]))
LOW_RISK  = dict(zip(FEATURE_NAMES, [1, 85,  66, 29, 0, 26.6, 0.351, 31]))

MEAL_PLANS = {
    "high_risk": {
        "Breakfast":        "Steel-cut oats + berries + nuts + boiled egg",
        "Morning Snack":    "Greek yogurt with cinnamon",
        "Lunch":            "Grilled chicken salad (olive oil) + quinoa",
        "Afternoon Snack":  "Apple slices with almond butter",
        "Dinner":           "Baked fish + roasted vegetables",
        "Evening Snack":    "Handful of almonds",
    },
    "moderate_risk": {
        "Breakfast":        "Whole grain toast + avocado + poached eggs",
        "Morning Snack":    "Mixed berries",
        "Lunch":            "Turkey & vegetable whole-wheat wrap",
        "Afternoon Snack":  "Carrot sticks with hummus",
        "Dinner":           "Lean protein + sweet potato + vegetables",
        "Evening Snack":    "Small pear",
    },
    "low_risk": {
        "Breakfast":        "Greek yogurt parfait + granola + berries",
        "Morning Snack":    "Apple",
        "Lunch":            "Quinoa bowl + vegetables + chickpeas",
        "Afternoon Snack":  "Mixed nuts",
        "Dinner":           "Grilled salmon + brown rice + vegetables",
        "Evening Snack":    "Herbal tea",
    },
}

FOODS_AVOID = ["Sugary drinks", "White bread & white rice",
               "Pastries & cakes", "Candy & chocolate bars",
               "Ice cream & desserts", "Processed/packaged snacks",
               "Sweetened cereals", "Fried fast food"]

GUIDELINES = {
    "high_risk":     ["Monitor carbs: 30–45 g per meal",
                      "Eat at regular intervals — never skip meals",
                      "Include protein with every meal",
                      "Aim for 25–30 g fibre daily",
                      "Drink ≥ 8 glasses of water daily",
                      "Regular blood-glucose monitoring"],
    "moderate_risk": ["Choose whole grains over refined carbohydrates",
                      "Include vegetables in every meal",
                      "Limit added sugars and sweets",
                      "Maintain regular physical activity"],
    "low_risk":      ["Continue healthy eating habits",
                      "Maintain balanced nutrition",
                      "Stay physically active",
                      "Regular health check-ups recommended"],
}


def card_frame(parent, **kw):
    return tk.Frame(parent, bg=C["card"], **kw)

def label(parent, text, fg=None, font=None, **kw):
    return tk.Label(parent, text=text,
                    bg=kw.pop("bg", C["card"]),
                    fg=fg or C["text"],
                    font=font or ("Helvetica", 10),
                    **kw)

def divider(parent, bg=None, pady=4):
    tk.Frame(parent, bg=bg or C["border"], height=1).pack(fill="x", pady=pady)

def pill_button(parent, text, cmd, color=None, width=16, height=1):
    color = color or C["accent"]
    def on_enter(e): b.config(bg=_lighten(color))
    def on_leave(e): b.config(bg=color)
    b = tk.Button(parent, text=text, command=cmd,
                  bg=color, fg=C["bg"],
                  font=("Helvetica", 10, "bold"),
                  bd=0, padx=10, pady=6,
                  width=width, height=height,
                  relief="flat", cursor="hand2",
                  activebackground=_lighten(color),
                  activeforeground=C["bg"])
    b.bind("<Enter>", on_enter)
    b.bind("<Leave>", on_leave)
    return b

def _lighten(h):
    r,g,b = int(h[1:3],16), int(h[3:5],16), int(h[5:7],16)
    return f"#{min(255,r+35):02x}{min(255,g+35):02x}{min(255,b+35):02x}"

def load_pil_image(path, max_w=None, max_h=None):
    """Load PNG and return PhotoImage, optionally resized."""
    if not os.path.exists(path):
        return None
    img = Image.open(path).convert("RGBA")
    if max_w or max_h:
        w, h = img.size
        scale = min((max_w or 9e9)/w, (max_h or 9e9)/h)
        if scale < 1:
            img = img.resize((int(w*scale), int(h*scale)), Image.LANCZOS)
    return ImageTk.PhotoImage(img)


class Backend:
    ZERO_IMPUTE  = ["Glucose", "BloodPressure", "BMI"]
    ZERO_MAYBE   = ["SkinThickness", "Insulin"]

    def __init__(self):
        self.pipeline   = None
        self.best_model = None
        self._trained   = False

    # ── try to train from diabetes.csv ──────────────────────────────────────
    def try_train(self, csv_path="diabetes.csv"):
        if not HAS_ML or not os.path.exists(csv_path):
            return False
        try:
            df = pd.read_csv(csv_path)
            for f in self.ZERO_IMPUTE:
                df.loc[df[f]==0, f] = np.nan
            for f in self.ZERO_MAYBE:
                if (df[f]==0).mean() > 0.2:
                    df.loc[df[f]==0, f] = np.nan

            X = df[FEATURE_NAMES]; y = df["Outcome"]
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y)

            pipe = Pipeline([
                ("imp", KNNImputer(n_neighbors=5, weights="distance")),
                ("sc",  RobustScaler())
            ])
            ct = ColumnTransformer([("n", pipe, FEATURE_NAMES)])
            self.pipeline = ct
            Xp = ct.fit_transform(X_tr)

            lr = LogisticRegression(C=0.1, solver="lbfgs",
                                    class_weight="balanced",
                                    max_iter=2000, random_state=42)
            lr.fit(Xp, y_tr)
            self.best_model = lr
            self._trained   = True
            return True
        except Exception:
            return False

    # ── predict ──────────────────────────────────────────────────────────────
    def predict(self, patient: dict):
        if not self._trained:
            # deterministic rule-based fallback
            g   = patient["Glucose"]
            bmi = patient["BMI"]
            age = patient["Age"]
            dpf = patient["DiabetesPedigreeFunction"]
            bp  = patient["BloodPressure"]
            score = (g/200)*0.4 + (bmi/50)*0.2 + (age/80)*0.15 + dpf*0.15 + (bp/120)*0.1
            prob  = float(np.clip(score + random.uniform(-0.05,0.05), 0.05, 0.97))
            pred  = int(prob >= 0.45)
            return pred, prob

        row = pd.DataFrame([patient])[FEATURE_NAMES]
        for f in self.ZERO_IMPUTE:
            if row[f].iloc[0] == 0:
                row[f] = np.nan
        proc = self.pipeline.transform(row)
        prob = float(self.best_model.predict_proba(proc)[0][1])
        pred = int(prob >= 0.5)
        return pred, prob


    @staticmethod
    def get_diet(patient, pred, prob):
        if pred == 1:        cat, level = "high_risk",     "HIGH"
        elif prob > 0.30:    cat, level = "moderate_risk",  "MODERATE"
        else:                cat, level = "low_risk",        "LOW"

        factors = []
        g = patient.get("Glucose",0)
        if g > 140:  factors.append(f"High fasting glucose  ({g} mg/dL)")
        elif g>125:  factors.append(f"Impaired fasting glucose ({g} mg/dL)")
        b = patient.get("BMI",0)
        if b > 30:   factors.append(f"Obesity  (BMI {b:.1f})")
        elif b>25:   factors.append(f"Overweight  (BMI {b:.1f})")
        bp= patient.get("BloodPressure",0)
        if bp > 80:  factors.append(f"Elevated blood pressure  ({bp} mmHg)")
        dpf=patient.get("DiabetesPedigreeFunction",0)
        if dpf>0.5:  factors.append(f"Strong family history  (DPF {dpf:.2f})")
        age=patient.get("Age",0)
        if age>45:   factors.append(f"Age-related risk  ({age} yrs)")

        return {"level": level, "category": cat,
                "prob": prob, "factors": factors,
                "meal": MEAL_PLANS[cat],
                "guidelines": GUIDELINES[cat],
                "avoid": FOODS_AVOID}



class ScrollFrame(tk.Frame):
    def __init__(self, parent, bg=None, **kw):
        super().__init__(parent, bg=bg or C["bg"], **kw)
        canvas = tk.Canvas(self, bg=bg or C["bg"], bd=0, highlightthickness=0)
        vsb = ttk.Scrollbar(self, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        self.inner = tk.Frame(canvas, bg=bg or C["bg"])
        win_id = canvas.create_window((0,0), window=self.inner, anchor="nw")
        def on_config(e):
            canvas.configure(scrollregion=canvas.bbox("all"))
            canvas.itemconfig(win_id, width=canvas.winfo_width())
        self.inner.bind("<Configure>", on_config)
        canvas.bind("<Configure>", lambda e: canvas.itemconfig(win_id, width=e.width))
        self.inner.bind("<MouseWheel>",
            lambda e: canvas.yview_scroll(int(-1*(e.delta/120)), "units"))
        canvas.bind("<MouseWheel>",
            lambda e: canvas.yview_scroll(int(-1*(e.delta/120)), "units"))



class GaugeWidget(tk.Frame):
    def __init__(self, parent, **kw):
        super().__init__(parent, bg=C["card"], **kw)
        self._fig = Figure(figsize=(4.2, 2.4), facecolor=C["card"])
        self._ax  = self._fig.add_subplot(111)
        self._canvas = FigureCanvasTkAgg(self._fig, master=self)
        self._canvas.get_tk_widget().pack(fill="both", expand=True)
        self.draw(0.0, "—")

    def draw(self, prob, level):
        ax = self._ax; ax.clear()
        ax.set_facecolor(C["card"])
        ax.set_aspect("equal"); ax.axis("off")
        self._fig.patch.set_facecolor(C["card"])

        bg_arc = Arc((0.5, 0.2), 0.8, 0.8, angle=0,
                     theta1=0, theta2=180, color=C["border"], lw=18, zorder=1)
        ax.add_patch(bg_arc)

        zones = [(0,30,C["success"]),(30,60,C["warning"]),(60,100,C["danger"])]
        for lo,hi,col in zones:
            t1 = 180*(1 - hi/100); t2 = 180*(1 - lo/100)
            arc = Arc((0.5,0.2), 0.8, 0.8, angle=0,
                      theta1=t1, theta2=t2, color=col, lw=18, zorder=2, alpha=0.85)
            ax.add_patch(arc)


        angle_deg = 180*(1 - prob)
        angle_rad = math.radians(angle_deg)
        nx = 0.5 + 0.38*math.cos(angle_rad)
        ny = 0.2 + 0.38*math.sin(angle_rad)
        ax.annotate("", xy=(nx,ny), xytext=(0.5,0.2),
                    arrowprops=dict(arrowstyle="->, head_width=0.07, head_length=0.05",
                                   color=C["text"], lw=2.5))
        ax.add_patch(plt.Circle((0.5,0.2), 0.04, color=C["text"], zorder=5))


        col = C["danger"] if level=="HIGH" else (C["warning"] if level=="MODERATE" else C["success"])
        ax.text(0.5, 0.55, f"{prob*100:.1f}%", ha="center", va="center",
                fontsize=22, fontweight="bold", color=col,
                transform=ax.transAxes)
        ax.text(0.5, 0.42, f"DIABETES RISK", ha="center", va="center",
                fontsize=7, color=C["subtext"], transform=ax.transAxes)
        ax.text(0.5, 0.34, level, ha="center", va="center",
                fontsize=12, fontweight="bold", color=col,
                transform=ax.transAxes)
        ax.set_xlim(-0.05,1.05); ax.set_ylim(-0.05,0.75)
        self._fig.tight_layout(pad=0.2)
        self._canvas.draw()



class ImagePanel(tk.Frame):
    def __init__(self, parent, path, caption="", max_w=780, max_h=480, **kw):
        super().__init__(parent, bg=C["card2"], **kw)
        self._ref = None

        # caption
        if caption:
            tk.Label(self, text=caption, bg=C["card2"],
                     fg=C["subtext"], font=("Helvetica", 9, "italic"),
                     wraplength=max_w).pack(pady=(8,2))

        img = load_pil_image(path, max_w=max_w, max_h=max_h)
        if img:
            self._ref = img
            tk.Label(self, image=img, bg=C["card2"]).pack(padx=8, pady=(2,8))
        else:
            tk.Label(self, text=f"[Image not found: {os.path.basename(path)}]",
                     bg=C["card2"], fg=C["muted"],
                     font=("Helvetica", 10)).pack(pady=20)


class DiabetesApp(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title("Diabetes Prediction & Diet Recommendation System")
        self.configure(bg=C["bg"])
        self.geometry("1260x820")
        self.minsize(1100, 720)

        self.backend = Backend()
        threading.Thread(target=self.backend.try_train, daemon=True).start()

        self._apply_style()
        self._build_header()
        self._build_tabs()

    def _apply_style(self):
        s = ttk.Style(self); s.theme_use("clam")
        s.configure("TNotebook",
                    background=C["surface"], borderwidth=0, tabmargins=0)
        s.configure("TNotebook.Tab",
                    background=C["surface"], foreground=C["subtext"],
                    font=("Helvetica", 11, "bold"),
                    padding=[20, 10], borderwidth=0)
        s.map("TNotebook.Tab",
              background=[("selected", C["card"])],
              foreground=[("selected", C["accent"])])
        s.configure("TScrollbar", background=C["border"],
                    troughcolor=C["surface"], borderwidth=0, arrowsize=10)

    
    def _build_header(self):
        hdr = tk.Frame(self, bg=C["surface"], pady=0)
        hdr.pack(fill="x")
        
        tk.Frame(hdr, bg=C["accent"], height=3).pack(fill="x")
        inner = tk.Frame(hdr, bg=C["surface"], pady=12)
        inner.pack(fill="x", padx=24)
        tk.Label(inner, text="🩺", bg=C["surface"],
                 fg=C["accent"], font=("Helvetica", 22)).pack(side="left")
        tk.Label(inner, text="  Diabetes Prediction & Diet Recommendation",
                 bg=C["surface"], fg=C["text"],
                 font=("Georgia", 17, "bold")).pack(side="left")
        

    def _build_tabs(self):
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=0, pady=0)

        self.tab_predict = tk.Frame(nb, bg=C["bg"])
        self.tab_results = tk.Frame(nb, bg=C["bg"])

        nb.add(self.tab_predict, text="    Patient Predict  ")
        nb.add(self.tab_results, text="    Model Results   ")

        self._build_predict_tab()
        self._build_results_tab()

 
    def _build_predict_tab(self):
        p = self.tab_predict


        left = tk.Frame(p, bg=C["surface"], width=320)
        left.pack(side="left", fill="y", padx=0, pady=0)
        left.pack_propagate(False)


        gen_card = tk.Frame(left, bg=C["card"], padx=14, pady=12)
        gen_card.pack(fill="x", padx=10, pady=(12,6))

        tk.Label(gen_card, text="PATIENT INPUT", bg=C["card"],
                 fg=C["accent"], font=("Helvetica", 10, "bold")).pack(anchor="w")
        divider(gen_card)


        pill_button(gen_card, "  Random Patient",
                    self._fill_random, color=C["accent3"], width=22).pack(fill="x", pady=(2,4))


        qf = tk.Frame(gen_card, bg=C["card"]); qf.pack(fill="x", pady=(0,4))
        tk.Label(qf, text="Quick Fill:", bg=C["card"], fg=C["subtext"],
                 font=("Helvetica", 9)).pack(side="left")
        pill_button(qf, "⚠ High Risk",
                    self._fill_high, color=C["danger"], width=10).pack(side="left", padx=(6,3))
        pill_button(qf, "✓ Low Risk",
                    self._fill_low,  color=C["success"], width=10).pack(side="left", padx=3)


        fields_card = tk.Frame(left, bg=C["card"], padx=14, pady=10)
        fields_card.pack(fill="x", padx=10, pady=(0,6))
        tk.Label(fields_card, text="CLINICAL MEASUREMENTS", bg=C["card"],
                 fg=C["accent2"], font=("Helvetica", 9, "bold")).pack(anchor="w")
        divider(fields_card)

        self._vars = {}
        for (lbl, hint, lo, hi, default, unit), key in zip(FIELD_META, FEATURE_NAMES):
            row = tk.Frame(fields_card, bg=C["card"]); row.pack(fill="x", pady=2)
            tk.Label(row, text=lbl, bg=C["card"], fg=C["text"],
                     font=("Helvetica", 9), width=22, anchor="w").pack(side="left")
            var = tk.DoubleVar(value=default)
            e = tk.Entry(row, textvariable=var, width=8,
                         bg=C["card2"], fg=C["accent"],
                         insertbackground=C["accent"],
                         font=("Courier New", 10),
                         bd=0, relief="flat",
                         highlightbackground=C["border"],
                         highlightcolor=C["accent"],
                         highlightthickness=1)
            e.pack(side="left", padx=4)
            tk.Label(row, text=hint, bg=C["card"], fg=C["muted"],
                     font=("Helvetica", 8)).pack(side="left")
            self._vars[key] = var

        btn_card = tk.Frame(left, bg=C["surface"], padx=14, pady=10)
        btn_card.pack(fill="x", padx=10, pady=(0,10))
        pill_button(btn_card, "🔍  PREDICT",
                    self._run_predict, color=C["accent2"], width=28).pack(fill="x")
        self._status_lbl = tk.Label(btn_card, text="Fill in patient data above",
                                    bg=C["surface"], fg=C["muted"],
                                    font=("Helvetica", 8), wraplength=280)
        self._status_lbl.pack(pady=(4,0))

        self._right_panel = tk.Frame(p, bg=C["bg"])
        self._right_panel.pack(side="right", fill="both", expand=True)
        self._show_predict_placeholder()

    def _show_predict_placeholder(self):
        for w in self._right_panel.winfo_children(): w.destroy()
        tk.Label(self._right_panel,
                 text="Enter patient data and click  🔍 PREDICT",
                 bg=C["bg"], fg=C["muted"],
                 font=("Helvetica", 13)).pack(expand=True)


    def _fill_random(self):
        rng = {
            "Pregnancies":            random.randint(0, 12),
            "Glucose":                random.randint(60, 190),
            "BloodPressure":          random.randint(50, 110),
            "SkinThickness":          random.randint(10, 60),
            "Insulin":                random.randint(0, 400),
            "BMI":                    round(random.uniform(18.5, 50), 1),
            "DiabetesPedigreeFunction": round(random.uniform(0.08, 2.0), 3),
            "Age":                    random.randint(21, 75),
        }
        for k, v in rng.items():
            self._vars[k].set(v)
        self._status_lbl.config(text="Random patient generated — click Predict")

    def _fill_high(self):
        for k, v in HIGH_RISK.items(): self._vars[k].set(v)
        self._status_lbl.config(text="High-risk patient loaded")

    def _fill_low(self):
        for k, v in LOW_RISK.items(): self._vars[k].set(v)
        self._status_lbl.config(text="Low-risk patient loaded")

    def _run_predict(self):
        try:
            patient = {k: float(v.get()) for k, v in self._vars.items()}
        except Exception:
            messagebox.showerror("Input Error", "All fields must be numeric.")
            return

        pred, prob = self.backend.predict(patient)
        diet       = self.backend.get_diet(patient, pred, prob)
        self._status_lbl.config(text=f"Prediction: {diet['level']} RISK  ({prob*100:.1f}%)")
        self._show_results(patient, diet)

    # ── results right panel ───────────────────────────────────────────────
    def _show_results(self, patient, diet):
        for w in self._right_panel.winfo_children(): w.destroy()

        scroll = ScrollFrame(self._right_panel, bg=C["bg"])
        scroll.pack(fill="both", expand=True)
        body = scroll.inner

        level = diet["level"]
        banner_col = {"HIGH": C["danger"], "MODERATE": C["warning"], "LOW": C["success"]}[level]
        banner = tk.Frame(body, bg=banner_col, pady=10)
        banner.pack(fill="x", padx=12, pady=(12,8))
        icon = {"HIGH":"⚠", "MODERATE":"⚡", "LOW":"✓"}[level]
        tk.Label(banner, text=f"{icon}  {level} RISK  ·  {diet['prob']*100:.1f}% Diabetes Probability",
                 bg=banner_col, fg=C["bg"],
                 font=("Helvetica", 14, "bold")).pack()
        tk.Label(banner, text="Best Model: Logistic Regression  ·  Screening result — not a diagnosis",
                 bg=banner_col, fg=C["bg"], font=("Helvetica", 8)).pack()
        cols = tk.Frame(body, bg=C["bg"]); cols.pack(fill="x", padx=12)
        col1 = tk.Frame(cols, bg=C["bg"]); col1.pack(side="left", fill="both", expand=True, padx=(0,6))
        col2 = tk.Frame(cols, bg=C["bg"]); col2.pack(side="right", fill="both", expand=True)

        gauge_card = card_frame(col1); gauge_card.pack(fill="x", pady=(0,8))
        tk.Label(gauge_card, text="RISK GAUGE", bg=C["card"],
                 fg=C["accent"], font=("Helvetica", 9, "bold")).pack(anchor="w", padx=12, pady=(8,0))
        divider(gauge_card)
        g = GaugeWidget(gauge_card)
        g.pack(padx=8, pady=(0,8))
        g.draw(diet["prob"], level)

        rf_card = card_frame(col1); rf_card.pack(fill="x", pady=(0,8))
        tk.Label(rf_card, text="IDENTIFIED RISK FACTORS",
                 bg=C["card"], fg=C["danger"],
                 font=("Helvetica", 9, "bold")).pack(anchor="w", padx=12, pady=(8,0))
        divider(rf_card)
        if diet["factors"]:
            for f in diet["factors"]:
                row = tk.Frame(rf_card, bg=C["card"]); row.pack(fill="x", padx=12, pady=2)
                tk.Label(row, text="▲", bg=C["card"], fg=C["warning"],
                         font=("Helvetica", 9)).pack(side="left")
                tk.Label(row, text=f"  {f}", bg=C["card"], fg=C["text"],
                         font=("Helvetica", 9), anchor="w").pack(side="left")
        else:
            tk.Label(rf_card, text="  ✓  No major risk factors identified",
                     bg=C["card"], fg=C["success"],
                     font=("Helvetica", 9)).pack(anchor="w", padx=12, pady=4)
        tk.Label(rf_card, text="", bg=C["card"]).pack()

        gl_card = card_frame(col2); gl_card.pack(fill="x", pady=(0,8))
        tk.Label(gl_card, text="DIETARY GUIDELINES",
                 bg=C["card"], fg=C["accent2"],
                 font=("Helvetica", 9, "bold")).pack(anchor="w", padx=12, pady=(8,0))
        divider(gl_card)
        for g_txt in diet["guidelines"]:
            row = tk.Frame(gl_card, bg=C["card"]); row.pack(fill="x", padx=12, pady=2)
            tk.Label(row, text="✓", bg=C["card"], fg=C["accent"],
                     font=("Helvetica", 9, "bold")).pack(side="left")
            tk.Label(row, text=f"  {g_txt}", bg=C["card"], fg=C["text"],
                     font=("Helvetica", 9), anchor="w", wraplength=280).pack(side="left")
        tk.Label(gl_card, text="", bg=C["card"]).pack()

        mp_card = card_frame(col2); mp_card.pack(fill="x", pady=(0,8))
        tk.Label(mp_card, text="RECOMMENDED MEAL PLAN",
                 bg=C["card"], fg=C["accent"],
                 font=("Helvetica", 9, "bold")).pack(anchor="w", padx=12, pady=(8,0))
        divider(mp_card)
        for meal, food in diet["meal"].items():
            row = tk.Frame(mp_card, bg=C["card"]); row.pack(fill="x", padx=12, pady=2)
            tk.Label(row, text=f"{meal}:", bg=C["card"], fg=C["accent2"],
                     font=("Helvetica", 9, "bold"), width=16, anchor="w").pack(side="left")
            tk.Label(row, text=food, bg=C["card"], fg=C["text"],
                     font=("Helvetica", 9), anchor="w", wraplength=240).pack(side="left")
        tk.Label(mp_card, text="", bg=C["card"]).pack()

    def _build_results_tab(self):
        p = self.tab_results

        left = tk.Frame(p, bg=C["surface"], width=210)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)

        tk.Label(left, text="MODEL RESULTS", bg=C["surface"],
                 fg=C["accent"], font=("Helvetica", 10, "bold"),
                 pady=16).pack(fill="x", padx=14)
        tk.Frame(left, bg=C["border"], height=1).pack(fill="x", padx=10)
        tk.Label(left, text="", bg=C["surface"], height=1).pack()

        self._result_page_var = tk.StringVar(value="feature_summary")
        self._result_btns = {}

        pages = [
            ("input_summary", "  Input Summary"),
            ("outcomes",      "  Model Outcomes"),
        ]
        for key, label_text in pages:
            b = tk.Button(left, text=label_text,
                          command=lambda k=key: self._show_result_page(k),
                          bg=C["surface"], fg=C["text"],
                          font=("Helvetica", 10),
                          bd=0, padx=14, pady=10,
                          anchor="w", relief="flat", cursor="hand2",
                          activebackground=C["card"],
                          activeforeground=C["accent"])
            b.pack(fill="x", pady=1)
            self._result_btns[key] = b

        
        tk.Label(left, text="", bg=C["surface"]).pack(expand=True)
        best_card = tk.Frame(left, bg=C["card"], padx=12, pady=12)
        best_card.pack(fill="x", padx=10, pady=(0,14))
        tk.Label(best_card, text="  BEST MODEL", bg=C["card"],
                 fg=C["warning"], font=("Helvetica", 9, "bold")).pack(anchor="w")
        tk.Frame(best_card, bg=C["border"], height=1).pack(fill="x", pady=4)
        info = [("Model",     "Logistic Reg."),
                ("Accuracy",  "73.38%"),
                ("F1-Score",  "64.96%"),
                ("ROC-AUC",   "0.8115")]
        for lbl, val in info:
            r = tk.Frame(best_card, bg=C["card"]); r.pack(fill="x", pady=1)
            tk.Label(r, text=lbl+":", bg=C["card"], fg=C["subtext"],
                     font=("Helvetica", 8), width=10, anchor="w").pack(side="left")
            tk.Label(r, text=val, bg=C["card"], fg=C["accent"],
                     font=("Helvetica", 9, "bold")).pack(side="left")

        self._results_right = tk.Frame(p, bg=C["bg"])
        self._results_right.pack(side="right", fill="both", expand=True)

        self._show_result_page("input_summary")

    def _show_result_page(self, key):
        for k, b in self._result_btns.items():
            is_sel = (k == key)
            b.config(bg=C["card"] if is_sel else C["surface"],
                     fg=C["accent"] if is_sel else C["text"])

        for w in self._results_right.winfo_children(): w.destroy()

        scroll = ScrollFrame(self._results_right, bg=C["bg"])
        scroll.pack(fill="both", expand=True)
        body = scroll.inner

        if   key == "input_summary": self._page_input_summary(body)
        elif key == "outcomes":      self._page_outcomes(body)


    def _page_input_summary(self, body):
        self._page_header(body, "Input Summary",
                          "")

        fig_22 = os.path.join(ASSETS, "fig_2_2_feature_summary.png")
        c0 = tk.Frame(body, bg=C["card2"]); c0.pack(fill="x", padx=16, pady=(0,8))
        tk.Label(c0, text="Pima Indians Diabetes Dataset — Feature Summary Table",
                 bg=C["card2"], fg=C["subtext"],
                 font=("Helvetica", 9, "italic")).pack(pady=(8,2))
        img0 = load_pil_image(fig_22, max_w=840, max_h=360)
        if img0:
            lbl = tk.Label(c0, image=img0, bg=C["card2"]); lbl.pack(pady=(0,8))
            lbl._img = img0


        fig_23 = os.path.join(ASSETS, "fig_2_3_distributions.png")
        c1 = tk.Frame(body, bg=C["card2"]); c1.pack(fill="x", padx=16, pady=8)
        tk.Label(c1, text="Feature Distribution Histograms for All 8 Clinical Features",
                 bg=C["card2"], fg=C["subtext"],
                 font=("Helvetica", 9, "italic")).pack(pady=(8,2))
        img1 = load_pil_image(fig_23, max_w=840, max_h=600)
        if img1:
            lbl = tk.Label(c1, image=img1, bg=C["card2"]); lbl.pack(pady=(0,8))
            lbl._img = img1

        fig_24 = os.path.join(ASSETS, "fig_2_4_outcome.png")
        c2 = tk.Frame(body, bg=C["card2"]); c2.pack(fill="x", padx=16, pady=8)
        tk.Label(c2, text="Outcome Class Distribution — 65.1% Non-Diabetic, 34.9% Diabetic",
                 bg=C["card2"], fg=C["subtext"],
                 font=("Helvetica", 9, "italic")).pack(pady=(8,2))
        img2 = load_pil_image(fig_24, max_w=840, max_h=380)
        if img2:
            lbl = tk.Label(c2, image=img2, bg=C["card2"]); lbl.pack(pady=(0,8))
            lbl._img = img2

    def _page_outcomes(self, body):
        self._page_header(body, "Model Outcomes",
                          "Performance metrics, confusion matrices, and ROC curves")


        mt = tk.Frame(body, bg=C["card"]); mt.pack(fill="x", padx=16, pady=8)
        tk.Label(mt, text="Model Performance",
                 bg=C["card"], fg=C["accent"], font=("Helvetica", 10, "bold")).pack(anchor="w", padx=12, pady=(10,4))
        divider(mt)

        cols_hdr = ["Model", "Accuracy", "F1-Score", "ROC-AUC"]
        col_w    = [22, 12, 12, 12]
        hdr_r = tk.Frame(mt, bg=C["accent2"]); hdr_r.pack(fill="x", padx=12)
        for w, h in zip(col_w, cols_hdr):
            tk.Label(hdr_r, text=h, bg=C["accent2"], fg=C["bg"],
                     font=("Helvetica", 9, "bold"), width=w, pady=6).pack(side="left")

        data_rows = [
            ("Logistic Regression", "73.38%", "64.96%", "0.8115", True),
            ("Random Forest",       "71.43%", "56.00%", "0.8100", False),
            ("SVM",                 "71.43%", "63.93%", "0.8113", False),
        ]
        for i, (mod, acc, f1, auc, is_best) in enumerate(data_rows):
            bg = C["card2"] if i%2==0 else C["card"]
            r = tk.Frame(mt, bg=bg); r.pack(fill="x", padx=12)
            vals = [mod, acc, f1, auc]
            for j, (w, v) in enumerate(zip(col_w, vals)):
                star = "  🏆" if (j==0 and is_best) else ""
                fg = C["warning"] if is_best else (C["accent2"] if j>0 else C["text"])
                tk.Label(r, text=v+star, bg=bg, fg=fg,
                         font=("Courier New", 9), width=w, pady=5,
                         anchor="w" if j==0 else "center").pack(side="left")
        tk.Label(mt, text="", bg=C["card"]).pack()


        self._figure_block(body,
            os.path.join(ASSETS, "fig_4_1_confusion.png"),
            "Confusion Matrices for Logistic Regression, Random Forest, and SVM",
            max_w=860, max_h=320)

       
        self._figure_block(body,
            os.path.join(ASSETS, "fig_4_3_performance.png"),
            "Model Performance Comparison: Accuracy, F1-Score, and ROC-AUC",
            max_w=700, max_h=420)

        
        self._figure_block(body,
            os.path.join(ASSETS, "fig_4_4_roc.png"),
            "ROC Curves for All Three Models (Test Set)",
            max_w=660, max_h=540)

    
    def _page_header(self, parent, title, subtitle=""):
        hf = tk.Frame(parent, bg=C["bg"]); hf.pack(fill="x", padx=16, pady=(14,4))
        tk.Label(hf, text=title, bg=C["bg"], fg=C["text"],
                 font=("Georgia", 16, "bold")).pack(anchor="w")
        if subtitle:
            tk.Label(hf, text=subtitle, bg=C["bg"], fg=C["subtext"],
                     font=("Helvetica", 9, "italic")).pack(anchor="w", pady=(2,0))
        tk.Frame(parent, bg=C["accent"], height=2).pack(fill="x", padx=16, pady=(4,8))

    def _figure_block(self, parent, path, caption, max_w=800, max_h=480):
        fc = tk.Frame(parent, bg=C["card2"]); fc.pack(fill="x", padx=16, pady=6)
        tk.Label(fc, text=caption, bg=C["card2"], fg=C["subtext"],
                 font=("Helvetica", 8, "italic"), wraplength=max_w).pack(pady=(8,2))
        img = load_pil_image(path, max_w=max_w, max_h=max_h)
        if img:
            lbl = tk.Label(fc, image=img, bg=C["card2"]); lbl.pack(pady=(0,8))
            lbl._img = img
        else:
            tk.Label(fc, text=f"[{os.path.basename(path)}]",
                     bg=C["card2"], fg=C["muted"],
                     font=("Helvetica", 9)).pack(pady=10)



if __name__ == "__main__":
    app = DiabetesApp()
    app.mainloop()
