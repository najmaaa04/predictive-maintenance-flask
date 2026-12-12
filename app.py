import pandas as pd
from flask import Flask, render_template, request

import predictor as p

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB uploads
BADGE = {"Low": "success", "Medium": "warning", "High": "danger"}


@app.context_processor
def common():
    return {"meta": p.META, "badge": BADGE, "fields": p.SENSORS, "limits": p.LIMITS}


@app.route("/")
def dashboard():
    return render_template("index.html")


@app.route("/predict", methods=["GET", "POST"])
def predict():
    result, errors, warnings = None, [], []
    if request.method == "POST":
        row = {c: request.form.get(c, "") for c in p.RAW_FEATURES}
        valid, errors = p.validate(pd.DataFrame([row]))
        errors = [e.split(": ", 1)[1] for e in errors]
        if not errors:
            result = p.predict(valid).iloc[0]
            warnings = p.range_warnings(result)
    return render_template("predict.html", result=result, errors=errors,
                           warnings=warnings, form=request.form)


@app.route("/batch", methods=["GET", "POST"])
def batch():
    context = {"rows": None, "errors": []}
    if request.method == "POST":
        file = request.files.get("file")
        try:
            if not file or not file.filename.lower().endswith(".csv"):
                raise ValueError("Choose a file that ends in .csv.")
            data = pd.read_csv(file, encoding="utf-8-sig")
            data.columns = data.columns.str.strip()
            if data.empty:
                raise ValueError("The file has no data rows.")
            valid, errors = p.validate(data)
            context["errors"] = errors[:20]
            context["skipped"] = len(errors)
            if not valid.empty:
                results = p.predict(valid).sort_values("Probability", ascending=False)
                if "Product ID" in data.columns:
                    results.insert(0, "Product ID", data.loc[results.index, "Product ID"])
                context["total"] = len(results)
                context["counts"] = results["Risk"].value_counts().to_dict()
                context["rows"] = results.head(500).to_dict(orient="records")
        except (ValueError, UnicodeDecodeError, pd.errors.ParserError) as error:
            context["errors"] = [f"Could not process the file. {error}"]
    return render_template("batch.html", **context)


@app.errorhandler(413)
def too_large(_):
    return render_template("batch.html", rows=None, errors=["File is larger than 5 MB."]), 413


if __name__ == "__main__":
    app.run()
