"""Standalone server for the Slow transients tab (blueprint ``slowtrans`` from slowtrans_pages.py) on port 5779,
until the blueprint is registered in dsa_monitor (app.py). Renders the SAME templates (templates/slowtrans*.html
extending templates/base.html), so the page looks identical in both.

    DSART_SLOWTRANS_CONFIG=<checkout>/configs/slowtrans.yaml PYTHONPATH=<checkout>/src \\
        /home/ubuntu/anaconda3/envs/dsart_h23/bin/python slowtrans_app.py [--port 5779] [--host 0.0.0.0]

The other dashboard tabs in the shared nav bar do not exist here: their paths redirect to dsa_monitor on the same
host (port 5778, ``DSA_MONITOR_PORT``).
"""
from __future__ import annotations

import argparse
import logging
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from flask import Flask, redirect, request  # noqa: E402

import slowtrans_pages  # noqa: E402


def create_app() -> Flask:
    app = Flask(__name__, template_folder=os.path.join(HERE, "templates"),
                static_folder=os.path.join(HERE, "static"))
    app.jinja_env.auto_reload = False
    app.register_blueprint(slowtrans_pages.bp)

    @app.template_global()
    def static_v(filename: str) -> str:            # same helper as dsa_monitor's app.py (base.html may use it)
        try:
            v = int(os.stat(os.path.join(HERE, "static", filename)).st_mtime)
        except OSError:
            v = 0
        return f"/static/{filename}?v={v}"

    @app.route("/")
    def root():
        return redirect("/slowtrans")

    @app.errorhandler(404)
    def not_found(e):
        # nav-bar tabs of the full dashboard -> dsa_monitor on this host
        p = request.path
        if request.method == "GET" and not p.startswith(("/slowtrans", "/static")):
            host = (request.host or "localhost").split(":")[0]
            port = os.environ.get("DSA_MONITOR_PORT", "5778")
            return redirect(f"http://{host}:{port}{p}", code=302)
        return e

    return app


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=None, help="default: h23.web_port of the config (5779)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    c = slowtrans_pages.cfg()
    port = a.port or int(c["h23"].get("web_port", 5779))
    logging.info("slowtrans web: config %s, db %s, port %d", c["_path"], c["h23"]["db"], port)
    app = create_app()
    app.run(host=a.host, port=port, threaded=True, use_reloader=False, debug=False)


if __name__ == "__main__":
    main()
