"""Single-administrator authentication routes."""

import secrets

from flask import Blueprint, current_app, flash, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash

auth_bp = Blueprint("auth", __name__)


@auth_bp.route("/login", methods=("GET", "POST"))
def login():
    """Authenticate the configured administrator using a Werkzeug password hash."""
    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""
        expected_username = str(current_app.config["ADMIN_USERNAME"])
        try:
            password_matches = check_password_hash(
                current_app.config["ADMIN_PASSWORD_HASH"], password
            )
        except ValueError:
            current_app.logger.exception("Configured administrator password hash is invalid.")
            password_matches = False

        username_matches = secrets.compare_digest(
            username.encode("utf-8"), expected_username.encode("utf-8")
        )
        if username_matches and password_matches:
            session.clear()
            session.permanent = True
            session["admin_authenticated"] = True
            session["admin_username"] = expected_username
            session["csrf_token"] = secrets.token_urlsafe(32)
            return redirect(url_for("pages.home"))

        flash("The username or password was not accepted.", "danger")

    return render_template("auth/login.html")


@auth_bp.route("/logout", methods=("POST",))
def logout():
    """End the administrator session."""
    session.clear()
    flash("You have been signed out.", "info")
    return redirect(url_for("auth.login"))
