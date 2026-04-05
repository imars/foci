import os
import subprocess

def git_status():
    result = subprocess.run(['git', 'status', '--porcelain'], capture_output=True, text=True)
    return result.stdout

def main():
    current_git_status = git_status()
    print(current_git_status)

if __name__ == "__main__":
    main()