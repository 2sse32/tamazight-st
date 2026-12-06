"""Pages HTML."""
from flask import Blueprint, current_app, render_template

pages_bp = Blueprint("pages", __name__)


def _ctx():
    reg = current_app.config["REGISTRY"]
    return dict(models=reg.describe(), default_model=reg.default_model, device=reg.device, demo_mode=reg.smoke)


@pages_bp.get("/")
def index():
    return render_template("index.html", active="index", **_ctx())


@pages_bp.get("/transcribe")
def transcribe_page():
    return render_template("transcribe.html", active="transcribe", **_ctx())


@pages_bp.get("/compare")
def compare_page():
    return render_template("compare.html", active="compare", **_ctx())
