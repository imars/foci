import tkinter as tk
from tkinter import ttk

class Agent:
    def __init__(self, name):
        self.name = name
        self.status = "running"
        self.tasks = []
        self.logs = []

def create_agent_window():
    root = tk.Tk()
    root.title("Foci Dashboard")
    root.geometry("800x600")

    agent_frame = ttk.Frame(root)
    agent_frame.pack(pady=10)

    agents = [Agent("Agent1"), Agent("Agent2")]
    agent_list = []

    for i, agent in enumerate(agents):
        agent_frame2 = ttk.Frame(agent_frame)
        agent_frame2.pack(pady=5)

        status_label = ttk.Label(agent_frame2, text=f"{agent.name} - {agent.status}")
        status_label.pack(side="left")

        tasks_listbox = tk.Listbox(agent_frame2, width=50)
        tasks_listbox.pack(side="right", fill="both", expand=True)
        tasks_listbox.bind("<Double-Button-1>", lambda event, a=agent: add_task(a))

        logs_listbox = tk.Listbox(agent_frame2, width=50)
        logs_listbox.pack(side="right", fill="both", expand=True)
        logs_listbox.bind("<Double-Button-1>", lambda event, a=agent: add_log(a))

        agent_list.append((agent_frame2, status_label, tasks_listbox, logs_listbox))

    add_agent_button = ttk.Button(root, text="Add Agent", command=lambda: add_agent())
    add_agent_button.pack(pady=10)

    root.mainloop()

def add_agent():
    new_agent = Agent("Agent3")
    agents.append(new_agent)

def add_task(agent):
    task = "New Task"
    agent.tasks.append(task)
    agent.tasks.sort()
    agent.tasks_listbox.insert(tk.END, task)

def add_log(agent):
    log = "Log Entry"
    agent.logs.append(log)
    agent.logs.sort()
    agent.logs_listbox.insert(tk.END, log)

if __name__ == "__main__":
    agents = [Agent("Agent1"), Agent("Agent2")]
    create_agent_window()