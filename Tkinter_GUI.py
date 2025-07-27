import tkinter as tk
import tkinter.simpledialog as simpledialog
import os
import json
import uuid
import time
from datetime import datetime

def conv_time(timestamp):
    dt = datetime.fromtimestamp(float(timestamp))
    dt_formatted = dt.strftime('%Y-%m-%d %H:%M:%S')
    return dt_formatted


def create_window():
    WIN = tk.Tk()
    WIN.title("ERRAI AI Chatbot")
    WIN.configure(bg="#212121")
    WIN.geometry("500x700")
    return WIN


def clear_window(WIN):
    for widget in WIN.winfo_children():
        widget.destroy()  # Remove all widgets from the window
    header_canvas = tk.Canvas(WIN, width=400, height=60, bg="#212121", highlightthickness=0)
    header = tk.Label(header_canvas, text="ERRAI AI", anchor=tk.W, bg="#212121", fg="#FFFFFF", font=("Roboto", 24), padx=30, pady=5)
    header_canvas.create_window(15, 20, window=header, anchor="w")
    drawln = header_canvas.create_line(0, 45, 1500, 45, fill="#303030", width=5)
    header_canvas.pack(fill=tk.X, padx=10, pady=10)


def new_chat(WIN):
    chat_name = simpledialog.askstring("New Chat", "Enter chat name:")
    if chat_name:
        fileid = (uuid.uuid4().hex)[:16] # Generate a unique ID for the chat
        created = time.time()
        last_accessed = created
        log = {
            "speaker": "metadata",
            "fileid": fileid,
            "name": chat_name,
            "created": created,
            "last_accessed": last_accessed
        }
        log_path = os.path.join('chat_logs', f'{fileid}.jsonl')
        with open(log_path, 'w') as file:
            file.write(json.dumps(log) + '\n')
        display_chat(WIN, fileid)  # Display the new chat window
        
    


def rename_log(WIN, log_id):
    log_id = log_id+'.jsonl' if not log_id.endswith('.json') else log_id
    log_path = os.path.join('chat_logs', log_id)
    with open(log_path, 'r') as file:
        log = json.loads(file.readline())
        new_name = simpledialog.askstring("Rename Log", "Enter new log name:", initialvalue=log['name'])
        if new_name:
            log['name'] = new_name
            with open(log_path, 'w') as file:
                file.writelines(json.dumps(log))
            log_menu(WIN)


def delete_log(WIN, log_id):
    log_id = log_id+'.jsonl' if not log_id.endswith('.jsonl') else log_id
    log_path = os.path.join('chat_logs', log_id)
    if os.path.exists(log_path):
        os.remove(log_path)
    else:
        print(f"Log file {log_id} does not exist.")
    log_menu(WIN)


def log_menu(WIN):
    clear_window(WIN)
    try:
        log_path = os.path.join('chat_logs')
    except FileNotFoundError:
        os.makedirs('chat_logs')
    chat_log_list = []
    for item in os.listdir(log_path):
        if item == ".DS_Store":
            continue
        with open(os.path.join(log_path, item), 'r') as log:
            log = json.loads(log.readline())
            if log['speaker'] == 'metadata':
                file_name = log['fileid']
                log_name = log['name']
                log_created = log['created']
                log_last_accessed = log['last_accessed']
                chat_log_list.append([log_name, log_created, log_last_accessed])
    log_canvas = tk.Canvas(WIN, width=400, height=50, bg="#212121", highlightthickness=0)
    log_canvas.pack(fill=tk.X, padx=10, pady=10)
    for log in chat_log_list:
        log_name, log_created, log_last_accessed = log
        log_button = tk.Frame(log_canvas, bg="#303030", highlightthickness=2)

        log_text = tk.Frame(log_button, bg="#303030")
        log_button_label = tk.Label(log_text, text=f"{log_name}", bg="#303030", fg="#FFFFFF", font=("Roboto", 16), justify=tk.LEFT, wraplength=300)
        log_button_metadata = tk.Label(log_text, text=f"Created: {conv_time(log_created)} - Last accessed: {conv_time(log_last_accessed)}", bg="#303030", fg="#FFFFFF", font=("Roboto", 8), justify=tk.LEFT, wraplength=300)
        log_text.bind("<Button-1>", lambda e, name=log_name: display_chat(WIN, name))
        for widget in log_text.winfo_children():
            widget.bind("<Button-1>", lambda e, name=file_name: display_chat(WIN, name))

        lb_inner_buttons = tk.Frame(log_button, bg="#303030", highlightthickness=0)
        rename_button = tk.Button(lb_inner_buttons, text="Rename", command=lambda name=file_name: rename_log(WIN, name), bg="#202020", fg="#5F5F5F", font=("Roboto", 10))
        delete_button = tk.Button(lb_inner_buttons, text="Delete", command=lambda name=file_name: delete_log(WIN, name), bg="#202020", fg="#5F5F5F", font=("Roboto", 10))
        rename_button.pack(padx=5, pady=5)
        delete_button.pack(padx=5, pady=5)

        lb_inner_buttons.pack(side=tk.RIGHT, padx=5, pady=5)
        log_button_label.pack(pady=5, padx=10, anchor=tk.W)
        log_button_metadata.pack(pady=5, padx=10, anchor=tk.W)
        log_text.pack(pady=5, fill=tk.X, padx=10, anchor=tk.W)
        log_button.pack(pady=5, fill=tk.X, padx=10)
    
    new_log_button = tk.Frame(log_canvas, bg="#303030", highlightthickness=2)
    new_log_button_label = tk.Label(new_log_button, text="+ Start a New Chat", bg="#303030", fg="#FFFFFF", font=("Roboto", 16), justify=tk.LEFT, wraplength=300)
    new_log_button_label.pack(pady=5, fill=tk.X, padx=10)
    new_log_button_label.bind("<Button-1>", lambda e: new_chat(WIN))
    new_log_button.pack(pady=5, fill=tk.X, padx=10)

def display_chat(WIN, log_name):
    clear_window(WIN)
    try:
        log_path = os.path.join('chat_logs', f'{log_name}.jsonl')
        with open(log_path, 'r') as file:
            chat_data = [json.loads(line) for line in file.readlines()]
    except FileNotFoundError:
        print(f"Log file {log_name} does not exist.")
        #give user a message and return to log menu
        log_menu(WIN)
    chat_canvas = tk.Canvas(WIN, width=400, height=400, bg="#212121", highlightthickness=0)
    chat_canvas.pack(fill=tk.BOTH, expand=True, padx=10, pady=0)
    input_canvas = tk.Canvas(WIN, width=400, height=50, bg="#212121", highlightthickness=2)
    input_canvas.pack(fill=tk.X, padx=10, pady=30)
    header_canvas = WIN.winfo_children()[0]  #Get the header canvas from window

    back_button = tk.Label(header_canvas, text="X", bg="#3F3F3F", fg="#AFAFAF", font=("Roboto", 12), padx=10, pady=5)
    back_button.bind("<Button-1>", lambda e: log_menu(WIN))  # Bind the click event to log_menu
    back_button.pack(side=tk.RIGHT, padx=10, pady=10)

def main():
    WIN = create_window()
    log_menu(WIN)
    WIN.mainloop()

if __name__ == "__main__":
    main()