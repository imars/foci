# src/skills/dependency_skill.py
"""DependencySkill — scan generated Python code for imports, detect missing
packages, and auto-install them via pip.  Also provides environment
introspection so agents know what's already available.

Follows the singleton pattern used by FileSkill and GitSkill.
"""
import ast
import importlib.metadata
import importlib.util
import subprocess
import sys
from typing import Dict, List, Optional

# Maps import names to pip package names where they differ.
# Packages where the import name matches pip (e.g. requests, flask, reportlab)
# don't need an entry — the skill falls back to using the import name.
IMPORT_TO_PACKAGE: Dict[str, str] = {
    "cv2": "opencv-python",
    "PIL": "Pillow",
    "yaml": "PyYAML",
    "bs4": "beautifulsoup4",
    "sklearn": "scikit-learn",
    "attr": "attrs",
    "dotenv": "python-dotenv",
    "gi": "PyGObject",
    "serial": "pyserial",
    "usb": "pyusb",
    "wx": "wxPython",
    "Crypto": "pycryptodome",
    "dateutil": "python-dateutil",
    "jwt": "PyJWT",
    "magic": "python-magic",
    "duckduckgo_search": "duckduckgo-search",
}

# Stdlib module names — use sys.stdlib_module_names (3.10+) with fallback
try:
    _STDLIB: set = sys.stdlib_module_names  # type: ignore[attr-defined]
except AttributeError:
    _STDLIB = {
        "abc", "argparse", "ast", "asyncio", "base64", "bisect", "calendar",
        "cmath", "codecs", "collections", "colorsys", "concurrent", "configparser",
        "contextlib", "copy", "csv", "ctypes", "curses", "dataclasses", "datetime",
        "decimal", "difflib", "dis", "email", "enum", "errno", "faulthandler",
        "filecmp", "fileinput", "fnmatch", "fractions", "ftplib", "functools",
        "gc", "getpass", "gettext", "glob", "gzip", "hashlib", "heapq", "hmac",
        "html", "http", "idlelib", "imaplib", "importlib", "inspect", "io",
        "ipaddress", "itertools", "json", "keyword", "linecache", "locale",
        "logging", "lzma", "mailbox", "math", "mimetypes", "mmap", "multiprocessing",
        "netrc", "numbers", "operator", "os", "pathlib", "pdb", "pickle", "pkgutil",
        "platform", "plistlib", "poplib", "posixpath", "pprint", "profile",
        "pstats", "py_compile", "queue", "quopri", "random", "re", "readline",
        "reprlib", "resource", "rlcompleter", "runpy", "sched", "secrets",
        "select", "selectors", "shelve", "shlex", "shutil", "signal", "site",
        "smtplib", "sndhdr", "socket", "socketserver", "sqlite3", "ssl",
        "stat", "statistics", "string", "stringprep", "struct", "subprocess",
        "sunau", "symtable", "sys", "sysconfig", "syslog", "tabnanny",
        "tarfile", "tempfile", "termios", "test", "textwrap", "threading",
        "time", "timeit", "tkinter", "token", "tokenize", "tomllib", "trace",
        "traceback", "tracemalloc", "tty", "turtle", "turtledemo", "types",
        "typing", "unicodedata", "unittest", "urllib", "uuid", "venv",
        "warnings", "wave", "weakref", "webbrowser", "winreg", "winsound",
        "wsgiref", "xdrlib", "xml", "xmlrpc", "zipapp", "zipfile", "zipimport",
        "zlib", "_thread", "__future__", "builtins",
    }


PACKAGE_CATEGORIES: Dict[str, List[str]] = {
    "pdf": ["fpdf2", "pdfplumber", "reportlab", "pdfkit", "pypdf2", "pypdf",
            "weasyprint", "borb", "pdfminer.six", "pikepdf"],
    "data": ["pandas", "numpy", "scipy", "polars", "pyarrow", "openpyxl",
             "xlsxwriter", "tabulate"],
    "charts": ["matplotlib", "plotly", "seaborn", "altair", "bokeh"],
    "web": ["requests", "httpx", "aiohttp", "flask", "fastapi", "django",
            "beautifulsoup4", "scrapy", "selenium"],
    "image": ["pillow", "opencv-python", "scikit-image", "imageio"],
    "latex": ["pylatex", "sympy"],
    "llm": ["langchain", "langchain-core", "langchain-community", "openai",
            "anthropic", "ollama", "chromadb", "tiktoken", "transformers"],
}


class DependencySkill:
    """Scan Python source for imports, detect missing packages, install them.
    Also provides environment introspection via list_installed()."""

    # Modules that are project-local or known non-pip — never try to install.
    LOCAL_MODULES: set = {
        "src", "config", "out", "tests", "data",
        "vector_context_tool", "vector_context", "foci",
    }

    def __init__(self):
        self._installed_cache: Optional[Dict[str, List[str]]] = None
        print("📦 [DependencySkill] Initialized — auto-install + env introspection")

    def scan_imports(self, code: str) -> List[str]:
        """Parse Python source and return top-level module names (deduplicated)."""
        modules: set = set()
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    modules.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    modules.add(node.module.split(".")[0])
        return sorted(modules)

    def check_missing(self, modules: List[str]) -> List[str]:
        """Return modules that are not installed and not part of stdlib."""
        missing = []
        for mod in modules:
            if mod in _STDLIB:
                continue
            if mod in self.LOCAL_MODULES:
                continue
            if importlib.util.find_spec(mod) is None:
                missing.append(mod)
        return missing

    def install(self, packages: List[str]) -> Dict[str, bool]:
        """Attempt pip install for each package. Returns {package: success}."""
        results: Dict[str, bool] = {}
        for mod_name in packages:
            pip_name = IMPORT_TO_PACKAGE.get(mod_name, mod_name)
            try:
                proc = subprocess.run(
                    [sys.executable, "-m", "pip", "install", pip_name],
                    capture_output=True, text=True, timeout=120,
                )
                success = proc.returncode == 0
                if success:
                    print(f"  📦 Installed {pip_name}")
                else:
                    print(f"  ❌ Failed to install {pip_name}: {proc.stderr.strip()[:200]}")
                results[mod_name] = success
            except Exception as e:
                print(f"  ❌ Exception installing {pip_name}: {e}")
                results[mod_name] = False
        return results

    def list_installed(self) -> Dict[str, List[str]]:
        """Return installed third-party packages grouped by category.

        Uses importlib.metadata for accuracy. Results are cached for the
        session since the package set rarely changes mid-run.
        """
        if self._installed_cache is not None:
            return self._installed_cache

        all_packages = {
            dist.metadata["Name"].lower()
            for dist in importlib.metadata.distributions()
            if dist.metadata.get("Name")
        }

        categorized: Dict[str, List[str]] = {}
        seen: set = set()
        for category, known in PACKAGE_CATEGORIES.items():
            matched = sorted(p for p in known if p.lower() in all_packages)
            if matched:
                categorized[category] = matched
                seen.update(p.lower() for p in matched)
        categorized["_all"] = sorted(all_packages - seen)
        self._installed_cache = categorized
        return categorized

    def format_installed(self, include_other: bool = False) -> str:
        """Human-readable summary of installed packages by category."""
        cats = self.list_installed()
        lines = []
        for cat, pkgs in cats.items():
            if cat == "_all" and not include_other:
                continue
            label = cat.replace("_all", "other")
            lines.append(f"  {label}: {', '.join(pkgs)}")
        return "Available Python packages (pre-installed):\n" + "\n".join(lines)

    def resolve_and_install(self, code: str) -> Dict[str, list]:
        """Scan code, check missing, install. Returns summary dict."""
        modules = self.scan_imports(code)
        missing = self.check_missing(modules)
        if not missing:
            return {"installed": [], "failed": [], "skipped": []}

        print(f"📦 [DependencySkill] Missing packages detected: {missing}")
        results = self.install(missing)
        installed = [m for m, ok in results.items() if ok]
        failed = [m for m, ok in results.items() if not ok]
        return {"installed": installed, "failed": failed, "skipped": []}


# Singleton
_dep_skill_instance = None

def get_dependency_skill() -> DependencySkill:
    global _dep_skill_instance
    if _dep_skill_instance is None:
        _dep_skill_instance = DependencySkill()
    return _dep_skill_instance
