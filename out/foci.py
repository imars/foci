import git
from pathlib import Path

repo = git.Repo(Path.cwd())

modified_files = ['data/memory.json', 'data/vector_memory/chroma.sqlite3']

for file_path in modified_files:
    path = Path(file_path)
    if path.exists() and repo.index.status(path) == 'M':
        repo.index.add([path])

repo.index.commit('Update modified files')