import json
import os

class SimpleMemory:
    def __init__(self, path='data/memory.json'):
        self.path = path
        if not os.path.exists(path):
            with open(path, 'w') as f: json.dump({}, f)

    def store(self, key, data):
        with open(self.path, 'r+') as f:
            mem = json.load(f)
            mem[str(key)] = data
            f.seek(0)
            json.dump(mem, f)

    def retrieve(self, key):
        with open(self.path, 'r') as f:
            mem = json.load(f)
            return mem.get(str(key))
