#!/usr/bin/env python3
"""
Task Description Prompt
A simple CLI tool that collects a detailed task or problem description from the user.
"""

def main():
    print("Please describe your task or problem in detail.")
    print("(Press Ctrl+D on Unix or Ctrl+Z on Windows when finished)")
    print("-" * 50)
    
    lines = []
    try:
        while True:
            try:
                line = input()
                lines.append(line)
            except EOFError:
                break
    except KeyboardInterrupt:
        print("\nInput cancelled.")
        return
    
    description = "\n".join(lines).strip()
    
    if description:
        print("\n" + "=" * 50)
        print("TASK DESCRIPTION:")
        print("=" * 50)
        print(description)
        print("=" * 50)
    else:
        print("No description provided.")

if __name__ == "__main__":
    main()