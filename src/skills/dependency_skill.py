# src/skills/dependency_skill.py
"""DependencySkill — scan generated Python code for imports, detect missing
packages, and auto-install them via pip.

Follows the singleton pattern used by FileSkill and GitSkill.
"""
import ast
import importlib.util
import subprocess
import sys
from typing import Dict, List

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


class DependencySkill:
    """Scan Python source for imports, detect missing packages, install them."""

    # Modules that are project-local or known non-pip — never try to install.
    LOCAL_MODULES: set = {
        "src", "config", "out", "tests", "data",
        "vector_context_tool", "vector_context", "foci",
    }

    def __init__(self):
        print("📦 [DependencySkill] Initialized — auto-install for missing packages")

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
