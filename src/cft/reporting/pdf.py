"""Optional offline PDF export of the standard HTML and its print stylesheet."""
from pathlib import Path
from importlib.util import find_spec
import os
import subprocess
import sys

_DLL_HANDLES = []


def export_pdf(html_path, destination=None):
    source = Path(html_path).resolve()
    destination = Path(destination).resolve() if destination else source.with_suffix(".pdf")
    if find_spec("weasyprint") is None:
        raise ImportError("PDF export requires clinical-fairness-toolkit[pdf] and platform font/graphics libraries")
    gtk = Path(r"C:\Program Files\GTK3-Runtime Win64")
    if os.name == "nt" and gtk.exists() and os.environ.get("CFT_PDF_WORKER") != "1":
        # Isolate the Windows renderer before Python startup: otherwise conda's
        # preloaded native libraries can conflict with GTK and terminate the UI.
        env = os.environ.copy()
        windows = Path(env.get("WINDIR", "C:/Windows"))
        env.update(CFT_PDF_WORKER="1", FONTCONFIG_FILE=str(gtk / "etc/fonts/fonts.conf"),
                   FONTCONFIG_PATH=str(gtk / "etc/fonts"), XDG_CACHE_HOME=str(destination.parent / ".font-cache"),
                   PATH=os.pathsep.join(map(str, [gtk / "bin", Path(sys.executable).parent / "Library/bin", windows / "System32", windows])))
        result = subprocess.run([sys.executable, str(Path(__file__).resolve()), str(source), str(destination)],
                                env=env, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError("PDF renderer failed: " + (result.stderr or result.stdout or str(result.returncode))[-2000:])
        return destination
    if os.name == "nt" and gtk.exists():
        _DLL_HANDLES.append(os.add_dll_directory(str(gtk / "bin")))
    try:
        from weasyprint import HTML
        try:
            from weasyprint.urls import URLFetcher
        except ImportError:
            from weasyprint import default_url_fetcher
    except (ImportError, OSError) as exc:
        raise ImportError("PDF export requires clinical-fairness-toolkit[pdf] and platform font/graphics libraries") from exc
    if 'URLFetcher' in locals():
        embedded_only=URLFetcher(allowed_protocols={'data'},allow_redirects=False)
    else:
        def embedded_only(url, *args, **kwargs):
            if not url.startswith("data:"):
                raise ValueError("Standard PDF reports allow embedded resources only")
            return default_url_fetcher(url, *args, **kwargs)
    text = source.read_text(encoding="utf-8")
    HTML(string=text, url_fetcher=embedded_only).write_pdf(str(destination))
    return destination


if __name__ == "__main__":
    export_pdf(sys.argv[1], sys.argv[2])
