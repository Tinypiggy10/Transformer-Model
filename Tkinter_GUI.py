import tkinter as tk
import tkinter.simpledialog as simpledialog
from transformer import Transformer
import generate
import os
import json
import uuid
import time
import re
import threading
import platform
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
    print("Clearing window")
    for widget in WIN.winfo_children():
        widget.destroy()  # Remove all widgets from the window
    header_canvas = tk.Canvas(WIN, width=400, height=60, bg="#212121", highlightthickness=0)
    header = tk.Label(header_canvas, text="ERRAI AI", anchor=tk.W, bg="#212121", fg="#FFFFFF", font=("Roboto", 24), padx=30, pady=5)
    header_canvas.create_window(15, 20, window=header, anchor="w")
    drawln = header_canvas.create_line(0, 45, 1500, 45, fill="#303030", width=5)
    header_canvas.pack(fill=tk.X, padx=10, pady=10)


def initiate_model():
    model = Transformer(vocab_size=50257, d_model=256, max_len=2048, num_heads=8, num_layers=8)
    try:
        model = generate.load_model(model)
    except Exception as e:
        print("An error occured loading the model:", e)
        model = None
    try:
        tokenizer = generate.load_tokenizer()
    except Exception as e:
        print("An error occured loading the tokenizer:", e)
        tokenizer = None
    return model, tokenizer


def new_chat(WIN, model, tokenizer):
    chat_name = simpledialog.askstring("New Chat", "Enter chat name:")
    if chat_name:
        fileid = (uuid.uuid4().hex)[:16] # Generate a unique ID for the chat
        created = time.time()
        log = {
            "speaker": "metadata",
            "fileid": fileid,
            "name": chat_name,
            "created": created,
        }
        log_path = os.path.join('chat_logs', f'{fileid}.jsonl')
        with open(log_path, 'w') as file:
            file.write(json.dumps(log) + '\n')
        display_chat(WIN, fileid, model, tokenizer)  # Display the new chat window


def rename_log(WIN, log_id, model, tokenizer):
    log_id = log_id+'.jsonl' if not log_id.endswith('.json') else log_id
    print(f"Renaming log: {log_id}")
    log_path = os.path.join('chat_logs', log_id)
    with open(log_path, 'r') as file:
        lines = file.readlines()
        header = json.loads(lines[0])
        new_name = simpledialog.askstring("Rename Log", "Enter new log name:", initialvalue=header['name'])
        if new_name:
            header['name'] = new_name
            lines[0] = json.dumps(header) + "\n"
            with open(log_path, 'w') as file:
                file.writelines(lines)
            log_menu(WIN, model, tokenizer)


def delete_log(WIN, log_id, model, tokenizer):
    log_id = log_id+'.jsonl' if not log_id.endswith('.jsonl') else log_id
    log_path = os.path.join('chat_logs', log_id)
    if os.path.exists(log_path):
        os.remove(log_path)
    else:
        print(f"Log file {log_id} does not exist.")
    log_menu(WIN, model, tokenizer)


def log_menu(WIN, model, tokenizer):
    clear_window(WIN)
    print("Displaying log menu")
    log_path = 'chat_logs'
    if os.path.exists(log_path):
        log_path = os.path.join('chat_logs')
        print(f"Chat log storage found: {log_path}")
    else:
        print("Chat logs not found, generating new folder...")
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
                chat_log_list.append([file_name, log_name, log_created])

    header_canvas = WIN.winfo_children()[0]  #Get the header canvas from window
    back_button = tk.Label(header_canvas, text="↻", bg="#3F3F3F", fg="#AFAFAF", font=("Roboto", 12), padx=10, pady=5)
    back_button.bind("<Button-1>", lambda e: log_menu(WIN, model, tokenizer))  # Bind the click event to log_menu
    back_button.pack(side=tk.RIGHT, padx=10, pady=10)

    log_frame = tk.Frame(WIN, bg="#212121", highlightthickness=0)
    log_canvas = tk.Canvas(log_frame, width=700,height=900, bg="#212121", highlightthickness=0)
    log_sub_frame = tk.Frame(log_canvas, bg="#212121", highlightthickness=0)
    log_window = log_canvas.create_window((0, 0), window=log_sub_frame, anchor="nw")
    log_scrollbar = tk.Scrollbar(log_frame, orient=tk.VERTICAL, command=log_canvas.yview, borderwidth=2, bg="#303030")
    log_canvas.configure(yscrollcommand=log_scrollbar.set)

    def on_frame_configure(event):
        log_canvas.configure(scrollregion=log_canvas.bbox("all"))
    def on_canvas_configure(event):
        log_canvas.itemconfig(log_window, width=event.width)
    def _on_mousewheel(event):
        log_canvas.yview_scroll(int(-1*(event.delta/120)), "units")
    def _on_mousewheel_mac(event):
        log_canvas.yview_scroll(int(-1 * event.delta), "units")
    
    log_sub_frame.bind("<Configure>", on_frame_configure)
    log_canvas.bind("<Configure>", on_canvas_configure)
    bind_mousewheel(log_canvas, _on_mousewheel, _on_mousewheel_mac)

    log_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
    log_canvas.pack(fill=tk.BOTH, padx=10, pady=10)
    log_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
    for log in chat_log_list:
        file_name, log_name, log_created = log
        log_button = tk.Frame(log_sub_frame, bg="#303030", highlightthickness=2)

        log_text = tk.Frame(log_button, bg="#303030")
        log_button_label = tk.Label(log_text, text=f"{log_name}", bg="#303030", fg="#FFFFFF", font=("Roboto", 16), justify=tk.LEFT, wraplength=300)
        log_button_metadata = tk.Label(log_text, text=f"Created: {conv_time(log_created)}", bg="#303030", fg="#FFFFFF", font=("Roboto", 8), justify=tk.LEFT, wraplength=300)
        log_text.bind("<Button-1>", lambda e, name=file_name: display_chat(WIN, name, model, tokenizer))
        for widget in log_text.winfo_children():
            widget.bind("<Button-1>", lambda e, name=file_name: display_chat(WIN, name, model, tokenizer))

        lb_inner_buttons = tk.Frame(log_button, bg="#303030", highlightthickness=0)
        rename_button = tk.Button(lb_inner_buttons, text="Rename", command=lambda name=file_name: rename_log(WIN, name, model, tokenizer), bg="#202020", fg="#5F5F5F", font=("Roboto", 10))
        delete_button = tk.Button(lb_inner_buttons, text="Delete", command=lambda name=file_name: delete_log(WIN, name, model, tokenizer), bg="#202020", fg="#5F5F5F", font=("Roboto", 10))
        rename_button.pack(padx=5, pady=5)
        delete_button.pack(padx=5, pady=5)

        lb_inner_buttons.pack(side=tk.RIGHT, padx=5, pady=5)
        log_button_label.pack(pady=5, padx=10, anchor=tk.W)
        log_button_metadata.pack(pady=5, padx=10, anchor=tk.W)
        log_text.pack(pady=5, fill=tk.X, padx=10, anchor=tk.W)
        log_button.pack(pady=5, fill=tk.X, padx=10)

    new_log_button = tk.Frame(log_sub_frame, bg="#303030", highlightthickness=2)
    new_log_button_label = tk.Label(new_log_button, text="+ Start a New Chat", bg="#303030", fg="#FFFFFF", font=("Roboto", 16), justify=tk.LEFT, wraplength=300)
    new_log_button_label.pack(pady=5, fill=tk.X, padx=10)
    new_log_button_label.bind("<Button-1>", lambda e: new_chat(WIN, model, tokenizer))
    new_log_button.pack(pady=5, fill=tk.X, padx=10)


def clean_line(input_text):
    #open the tokeniser file and load the special tokens
    with open('equipped/bpe_tokenizer.json', 'r') as file:
        tokenizer = json.load(file) 
        added_tokens = {token['content'] for token in tokenizer.get('added_tokens', [])}
        escaped_tokens = [re.escape(token) for token in added_tokens]
        pattern = "|".join(escaped_tokens)
        cleaned_text = re.sub(pattern, '', input_text) 
    return cleaned_text.strip()


def loading_screen(WIN):
    print("loading screen called")
    clear_window(WIN)
    loading_frame = tk.Frame(WIN, bg="#212121", highlightthickness=0)
    loading_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
    loading_label = tk.Label(loading_frame, text="Loading...", bg="#212121", fg="#FFFFFF", font=("Roboto", 24))
    loading_label.pack(pady=20)
    WIN.update_idletasks()


def bind_mousewheel(window, _on_mousewheel, _on_mousewheel_mac):
    system = platform.system()
    if system == "Windows":
        window.bind_all("<MouseWheel>", _on_mousewheel)
    elif system == "Darwin":  # macOS
        window.bind_all("<Button-4>", _on_mousewheel_mac)
        window.bind_all("<Button-5>", _on_mousewheel_mac)
        window.bind_all("<MouseWheel>", _on_mousewheel_mac)


def load_chat_log(WIN, log_name, model, tokenizer):
    print(f"Loading chat log: {log_name}")
    try:
        lines = []
        log_path = os.path.join('chat_logs', f'{log_name}.jsonl')
        print(f"Log path: {log_path}")
        with open(log_path, 'r') as file:
            print("Log file opened successfully")
            chat_data = [json.loads(line) for line in file.readlines()]
            for line in chat_data:
                if line['speaker'].startswith('speaker'):
                    timestamp = line['timestamp']
                    if line['speaker'] == 'speaker1':
                        user_speaker = True
                    else:
                        user_speaker = False
                    text = clean_line(line['text'])
                    lines.append((text, timestamp, user_speaker))
        print("Chat log loaded successfully")
        print(f"Lines loaded: {len(lines)}")
        return lines

    except Exception as e:
        print(f"Error loading chat log: {e}")
        #give user a message and return to log menu
        log_menu(WIN, model, tokenizer)

active_thread = None
stop_event = threading.Event()

def call_model(WIN, model, tokenizer, log_name):
    if stop_event.is_set():
        print("Thread terminated at start")
        return
    prompt = ""
    lines = load_chat_log(WIN, log_name, model, tokenizer)
    for text, timestamp, user_speaker in lines:
        if stop_event.is_set():
            print("Thread terminated before prompt build")
            return
        if user_speaker:
            prompt += f"<speaker1> {text}\n"
        else:
            prompt += f"<speaker2> {text}\n"
        print(f"Current Prompt: {prompt}")
    if stop_event.is_set():
        print("Thread terminated before generation")
        return
    if model != None or tokenizer != None:
        try:
            ai_response = generate.generate_text(model, tokenizer, prompt, context_window=1000, max_output=100, k=5, temp=1.0) #generate response using model
        except Exception as e:
            print("Error during response generation:",e)
    else:
        print("Model or tokenizer is missing, response cannot be generated")
        tk.messagebox.showerror("Error", "Model or tokenizer is missing, response cannot be generated")
    if stop_event.is_set():
        print("Thread terminated after generation")
        return
    timestamp = time.time()
    with open(os.path.join('chat_logs', f'{log_name}.jsonl'), 'a') as file:
        json.dump({"speaker": "speaker2", "text": ai_response, "timestamp": timestamp}, file)
        file.write("\n")
    display_chat(WIN, log_name, model, tokenizer)  #Refresh the chat display to show the new response


def send_message(WIN, textbox, log_name, model, tokenizer):
    global active_thread, stop_event
    user_ipt_text = textbox.get("1.0", tk.END).strip()
    if user_ipt_text:
        timestamp = time.time()
        with open(os.path.join('chat_logs', f'{log_name}.jsonl'), 'a') as file:
            json.dump({"speaker": "speaker1", "text": user_ipt_text, "timestamp": timestamp}, file)
            file.write("\n")
        textbox.delete("1.0", tk.END)
        # Refresh chat without loading screen and preserve scroll position
        display_chat(WIN, log_name, model, tokenizer, skip_loading=True)
        # Set stop_event and wait for previous thread to exit
        if active_thread is not None and active_thread.is_alive():
            stop_event.set()
            active_thread.join(timeout=5)  # Wait max 5 seconds for thread to exit
        stop_event.clear()
        active_thread = threading.Thread(target=call_model, args=(WIN, model, tokenizer, log_name))
        active_thread.daemon = True
        active_thread.start()


def display_chat(WIN, log_name, model, tokenizer, skip_loading=False):
    if not skip_loading:
        pass
        #loading_screen(WIN)
    if model is None or tokenizer is None:
        tk.messagebox.showerror("Error", "Model or tokenizer could not be found. Please ensure they are in the 'equipped' folder, then restart the program.")
        log_menu(WIN, model, tokenizer)
        return
    lines = load_chat_log(WIN, log_name, model, tokenizer)
    clear_window(WIN)
    chat_frame = tk.Frame(WIN, bg="#212121", highlightthickness=1, height=50)
    chat_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
    chat_frame.pack_propagate(False)
    chat_canvas = tk.Canvas(chat_frame, width=400, height=400, bg="#212121", highlightthickness=0)
    chat_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10, pady=0)
    chat_sub_frame = tk.Frame(chat_canvas, bg="#212121", highlightthickness=0)
    chat_window = chat_canvas.create_window((0, 0), window=chat_sub_frame, anchor="nw")
    chat_scrollbar = tk.Scrollbar(chat_frame, orient=tk.VERTICAL, command=chat_canvas.yview, borderwidth=2, bg="#303030")
    chat_canvas.configure(yscrollcommand=chat_scrollbar.set)

    def on_frame_configure(event):
        chat_canvas.configure(scrollregion=chat_canvas.bbox("all"))
    def on_canvas_configure(event):
        chat_canvas.itemconfig(chat_window, width=event.width)
    def _on_mousewheel(event):
        chat_canvas.yview_scroll(int(-1*(event.delta/120)), "units")
    def _on_mousewheel_mac(event):
        chat_canvas.yview_scroll(int(-1 * event.delta), "units")

    chat_sub_frame.bind("<Configure>", on_frame_configure)
    chat_canvas.bind("<Configure>", on_canvas_configure)

    # Mousewheel binding only when hovered
    def bind_chat_mousewheel(event):
        system = platform.system()
        if system == "Windows":
            chat_canvas.bind_all("<MouseWheel>", _on_mousewheel)
        elif system == "Darwin":
            chat_canvas.bind_all("<Button-4>", _on_mousewheel_mac)
            chat_canvas.bind_all("<Button-5>", _on_mousewheel_mac)
            chat_canvas.bind_all("<MouseWheel>", _on_mousewheel_mac)
    def unbind_chat_mousewheel(event):
        system = platform.system()
        if system == "Windows":
            chat_canvas.unbind_all("<MouseWheel>")
        elif system == "Darwin":
            chat_canvas.unbind_all("<Button-4>")
            chat_canvas.unbind_all("<Button-5>")
            chat_canvas.unbind_all("<MouseWheel>")

    chat_canvas.bind("<Enter>", bind_chat_mousewheel)
    chat_canvas.bind("<Leave>", unbind_chat_mousewheel)

    chat_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

    input_frame = tk.Frame(WIN, bg="#212121", highlightthickness=2)
    # Create a sub-frame for textbox and scrollbar
    textbox_frame = tk.Frame(input_frame, bg="#212121")
    textbox_frame.pack(fill=tk.X, expand=False, padx=10, pady=10)

    textbox = tk.Text(textbox_frame, bg="#303030", fg="#FFFFFF", font=("Roboto", 14), wrap=tk.WORD, height=8)  # ~8 lines tall
    textbox.pack(side=tk.LEFT, fill=tk.X, expand=True)

    textbox_scrollbar = tk.Scrollbar(textbox_frame, orient=tk.VERTICAL, command=textbox.yview)
    textbox_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
    textbox.config(yscrollcommand=textbox_scrollbar.set)

    def on_enter(event):
        # Shift pressed: event.state & 0x0001 (Shift mask)
        if event.state & 0x0001:
            textbox.insert(tk.INSERT, "\n")
            return "break"
        else:
            send_message(WIN, textbox, log_name, model, tokenizer)
            return "break"

    textbox.bind("<Return>", on_enter)

    send_button = tk.Button(input_frame, text="Send", command=lambda: send_message(WIN, textbox, log_name, model, tokenizer), bg="#AFAFAF", fg="#2F2F2F", font=("Roboto", 12))
    send_button.pack(side=tk.RIGHT, padx=10, pady=10)
    input_frame.pack(fill=tk.X, padx=10, pady=20)


    header_canvas = WIN.winfo_children()[0]  #Get the header canvas from window
    back_button = tk.Label(header_canvas, text="X", bg="#3F3F3F", fg="#AFAFAF", font=("Roboto", 12), padx=10, pady=5)
    back_button.bind("<Button-1>", lambda e: log_menu(WIN, model, tokenizer))  # Bind the click event to log_menu
    back_button.pack(side=tk.RIGHT, padx=10, pady=10)
    for item in lines:
        text, timestamp, user_speaker = item
        text_item = tk.Frame(chat_sub_frame, bg="#303030", padx=5, pady=5)
        textshow = tk.Label(text_item, text=text, bg="#303030", fg="#FFFFFF", font=("Roboto", 14), justify=tk.LEFT, wraplength=390)
        time = conv_time(timestamp)
        tstamp_display = tk.Label(text_item, text=time, bg="#303030", fg="#AFAFAF", font=("Roboto", 8), justify=tk.LEFT, wraplength=390)
        textshow.pack(anchor="w", padx=5, pady=0)
        tstamp_display.pack(anchor="w", padx=5, pady=0)
        text_item.pack(anchor=tk.E if user_speaker else tk.W, padx=5, pady=5)

    # Scroll to bottom ONCE after populating messages
    chat_canvas.update_idletasks()
    chat_canvas.yview_moveto(1.0)


def main():
    WIN = create_window()
    model, tokenizer = initiate_model()
    log_menu(WIN, model, tokenizer)  # Show the log menu on startup
    WIN.mainloop()

if __name__ == "__main__":
    main()