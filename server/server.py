import hashlib
import sys
import time
import uuid
from collections import deque
from pathlib import Path
from threading import Event, Lock, Thread
import tkinter as tk
from tkinter import filedialog, messagebox

import torch
from fastapi import FastAPI
import uvicorn
from eeg import (FS, WINDOW, HOP, CALIBRATION, CLASSES, load_model,
                 open_edf, predict, read_segment, sample_count, calibrate)

BASE = Path(sys.executable if getattr(sys, 'frozen', False) else __file__).resolve().parent
MODEL = BASE / 'models' / 'model.pt'
TTL = 2.0
THRESHOLD = 0.30
SYNTHETIC_SHA256 = "0b3218e3451ae0d35d90be8aad43b9fe7ebb4b1bc83e71eaa431a122d8056eb1"


class Player:
    def __init__(self):
        self.queue = deque()
        self.lock = Lock()
        self.stop_event = Event()
        self.thread = None
        self.running = False
        self.message = 'Выберите EDF-файлы'
        self.graph = None
        self.sequence = 0
        self.last_event = None
        self.server_id = uuid.uuid4().hex
        self.session_id = ''

    def start(self, paths):
        if self.thread and self.thread.is_alive():
            raise ValueError('Сначала остановите текущий поток')
        if not paths or not MODEL.is_file():
            raise ValueError('Выберите EDF-файлы и проверьте models/model.pt')
        self.stop_event.clear()
        with self.lock:
            self.queue.clear()
            self.session_id = uuid.uuid4().hex
            self.message = 'Загрузка модели...'
            self.last_event = None
            self.graph = None
        self.thread = Thread(target=self.play, args=(paths,), daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        with self.lock:
            self.queue.clear()
            self.running = False
            self.last_event = None

    def play(self, paths):
        message = 'Запись закончилась'
        feet_latched = False
        last_action = 'REST'
        try:
            model, meta = load_model(MODEL)
            allowed = {r['sha256'] for r in meta['manifest']['test']} | {SYNTHETIC_SHA256}
            if any(hashlib.sha256(Path(p).read_bytes()).hexdigest() not in allowed for p in paths):
                raise ValueError('Выберите EDF из тестовой выборки или синтетический S110R06.edf')

            graph_picks = [meta['channels'].index(name) for name in ('c3', 'cz', 'c4')]

            for path in paths:
                title = Path(path).name
                if hashlib.sha256(Path(path).read_bytes()).hexdigest() == SYNTHETIC_SHA256:
                    title += " (синтетика)"
                if self.stop_event.is_set():
                    break
                raw, _, picks = open_edf(path, meta['channels'])
                try:
                    with self.lock:
                        if self.stop_event.is_set():
                            break
                        self.running = True
                        self.graph = None
                        self.message = f'{title}: калибровка по покою (3 с)'
                        self.queue.clear()
                        self.last_event = None
                    previous = None
                    start = time.monotonic()
                    n_times = sample_count(raw)
                    if n_times < CALIBRATION + WINDOW:
                        raise ValueError('EDF too short for calibration and prediction')
                    if self.stop_event.wait(max(0, start + CALIBRATION / FS - time.monotonic())):
                        break
                    rest = read_segment(raw, picks, 0, CALIBRATION)
                    calibration = calibrate(rest, model[0])
                    with self.lock:
                        self.graph = rest[graph_picks, -WINDOW:]
                        self.message = f'{title}: калибровка завершена'
                    for end in range(CALIBRATION + WINDOW, n_times + 1, HOP):
                        if self.stop_event.wait(max(0, start + end / FS - time.monotonic())):
                            break
                        window = read_segment(raw, picks, end - WINDOW, end)
                        probs = predict(model, window, calibration)
                        raw_class = CLASSES[int(probs.argmax())]
                        confidence = float(probs.max())
                        candidate = raw_class if confidence >= THRESHOLD else None
                        confirmed = candidate is not None
                        action = candidate if confirmed else 'REST'
                        reason = ('low_confidence' if candidate is None else
                                  'awaiting_confirmation' if not confirmed else 'confirmed')
                        previous = candidate
                        trigger = action == 'BOTH_FEET' and not feet_latched
                        if confirmed:
                            feet_latched = action == 'BOTH_FEET'

                        with self.lock:
                            if self.stop_event.is_set():
                                break
                            self.graph = window[graph_picks]
                            self.prune()
                            self.sequence += 1
                            event = {'class': action, 'confidence': confidence,
                                     'raw_class': raw_class, 'feet_trigger': trigger,
                                     'changed': action != last_action, 'sequence': self.sequence,
                                     'available': True, 'time': end / FS, 'reason': reason}
                            self.last_event = event.copy()
                            self.queue.append((time.monotonic() + TTL, event))
                            explanation = {'low_confidence': 'низкая уверенность',
                                           'awaiting_confirmation': 'ожидание подтверждения',
                                           'confirmed': 'подтверждено'}[reason]
                            self.message = f'{title} | {end / FS:.1f} с\n{raw_class} → {action} | {confidence:.2f} | {explanation}'
                            last_action = action
                    self.stop_event.wait(max(0, start + n_times / FS - time.monotonic()))
                finally:
                    raw.close()
        except Exception as e:
            message = f'Ошибка: {e}'
            self.stop_event.set()
        finally:
            with self.lock:
                if self.stop_event.is_set():
                    self.queue.clear()
                    if not message.startswith('Ошибка:'):
                        message = 'Остановлено'
                self.running = False
                self.message = message

    def prune(self):
        while self.queue and self.queue[0][0] <= time.monotonic():
            self.queue.popleft()

    def prediction(self):
        with self.lock:
            self.prune()
            if self.queue:
                deadline, event = self.queue.popleft()
                event['ttl_remaining_ms'] = max(0, int((deadline - time.monotonic()) * 1000))
            else:
                event = {'class': 'REST', 'confidence': 0.0, 'feet_trigger': False,
                         'changed': False, 'sequence': self.sequence, 'available': False}
            return {**event, 'running': self.running or event['available'],
                    'source_running': self.running, 'server_id': self.server_id,
                    'session_id': self.session_id}


def create_app(player):
    app = FastAPI()

    @app.get('/prediction')
    def prediction():
        event = player.prediction()

        print(
            f"API | "
            f"raw={event.get('raw_class', '-')} | "
            f"sent={event['class']} | "
            f"confidence={event['confidence']:.3f} | "
            f"available={event['available']} | "
            f"reason={event.get('reason', 'empty_queue')} | "
            f"sequence={event['sequence']}",
            flush=True
        )

        return event

    @app.get('/status')
    def status():
        with player.lock:
            player.prune()
            return {'running': player.running, 'threshold': THRESHOLD,
                    'pending': len(player.queue), 'last_event': player.last_event,
                    'message': player.message}

    @app.get('/health')
    def health():
        return {'ok': True, 'server_id': player.server_id, 'classes': CLASSES,
                'fs': FS, 'window': WINDOW, 'hop': HOP}

    return app


def main():
    torch.set_num_threads(min(2, torch.get_num_threads()))
    player = Player()
    root = tk.Tk()
    root.title('NeuroFighter — EDF')
    root.geometry('720x710')
    root.resizable(False, False)

    page = '#F3EEFA'
    panel = '#FFFFFF'
    ink = '#17131D'
    pale = '#E5D6F8'
    line = '#DED0EE'
    font = 'Segoe UI'
    root.configure(bg=page)
    root.option_add('*Font', (font, 10))

    paths = []
    selected = tk.StringVar(value='Файлы не выбраны')
    status = tk.StringVar(value=player.message)

    def choose():
        files = filedialog.askopenfilenames(filetypes=[('EDF', '*.edf')])
        if files:
            paths[:] = files
            first = Path(files[0]).name
            selected.set(first if len(files) == 1 else f'{first}  ·  ещё {len(files) - 1}')

    def start():
        try:
            player.start(list(paths))
        except ValueError as e:
            messagebox.showerror('Ошибка', str(e))

    def button(parent, text, command, color):
        return tk.Button(parent, text=text, command=command, bg=color, fg=ink,
                         activebackground='#C8A8EF', activeforeground=ink,
                         disabledforeground=ink, relief='flat', bd=0,
                         highlightthickness=0, cursor='hand2',
                         font=(font, 10, 'bold'), width=16, pady=8)

    content = tk.Frame(root, bg=page)
    content.pack(fill='both', expand=True, padx=20, pady=12)

    tk.Label(content, text='NeuroFighter', bg=page, fg=ink,
             font=(font, 22, 'bold')).pack()
    tk.Label(content, text='EDF  /  Воспроизведение ЭЭГ', bg=page, fg='#58436D',
             font=(font, 10)).pack(pady=(0, 9))

    hero = tk.Canvas(content, width=680, height=112, bg='#BCA0E3',
                     highlightthickness=0)
    hero.pack()
    try:
        from PIL import Image, ImageOps, ImageTk
        with Image.open(BASE / 'podvorotnia.jpg') as source:
            image = ImageOps.fit(source.convert('RGB'), (680, 112),
                                 method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))
        hero.photo = ImageTk.PhotoImage(image)
        hero.create_image(0, 0, image=hero.photo, anchor='nw')
    except (OSError, ImportError):
        hero.create_rectangle(0, 0, 680, 112, fill='#E3D2F6', outline='')
        hero.create_oval(-110, -160, 300, 240, fill='#D2B9EF', outline='')
        hero.create_oval(470, -120, 830, 230, fill='#C5A7E9', outline='')
        hero.create_text(340, 56, text='NEUROFIGHTER', fill=ink,
                         font=(font, 18, 'bold'))

    controls = tk.Frame(content, bg=panel, highlightbackground=line, highlightthickness=1)
    controls.pack(fill='x', pady=(10, 0))
    tk.Label(controls, textvariable=selected, bg=panel, fg=ink,
             font=(font, 10), wraplength=640).pack(pady=(10, 7))
    buttons = tk.Frame(controls, bg=panel)
    buttons.pack(pady=(0, 10))
    choose_button = button(buttons, 'Выбрать EDF', choose, pale)
    start_button = button(buttons, 'Запустить', start, '#C7A4F1')
    stop_button = button(buttons, 'Остановить', player.stop, pale)
    for item in (choose_button, start_button, stop_button):
        item.pack(side='left', padx=5)

    status_panel = tk.Frame(content, bg='#EAE0F6', height=62)
    status_panel.pack(fill='x', pady=(9, 0))
    status_panel.pack_propagate(False)
    tk.Label(status_panel, textvariable=status, bg='#EAE0F6', fg=ink,
             font=(font, 10), justify='center', wraplength=650).pack(expand=True)

    graph_panel = tk.Frame(content, bg=panel, highlightbackground=line, highlightthickness=1)
    graph_panel.pack(fill='x', pady=(10, 0))
    tk.Label(graph_panel, text='Сигналы ЭЭГ', bg=panel, fg=ink,
             font=(font, 13, 'bold')).pack(pady=(8, 0))
    tk.Label(graph_panel, text=f'Последние {WINDOW / FS:g} с  ·  амплитуда, мкВ',
             bg=panel, fg=ink, font=(font, 9)).pack(pady=(0, 4))
    canvas = tk.Canvas(graph_panel, width=654, height=236,
                       bg=panel, highlightthickness=0)
    canvas.pack(pady=(0, 6))
    tk.Label(content, text='HTTP  ·  http://127.0.0.1:8000/prediction',
             bg=page, fg=ink, font=(font, 9)).pack(pady=(8, 0))

    def refresh():
        with player.lock:
            status.set(player.message)
            graph = player.graph
        busy = player.thread is not None and player.thread.is_alive()
        choose_button.configure(state='disabled' if busy else 'normal')
        start_button.configure(state='disabled' if busy or not paths else 'normal')
        stop_button.configure(state='normal' if busy else 'disabled')
        canvas.delete('all')
        colors = ('#7540AD', '#9255C4', '#58358E')
        left, right = 76, 640
        for i, name in enumerate(('C3', 'Cz', 'C4')):
            top = 5 + i * 70
            mid = top + 32
            canvas.create_rectangle(left, top, right, top + 64,
                                    fill='#FAF7FE', outline=line)
            for k in range(1, 4):
                x = left + (right - left) * k / 4
                canvas.create_line(x, top, x, top + 64, fill='#EDE4F7')
            canvas.create_line(left, mid, right, mid, fill='#BBA4D5', dash=(3, 3))
            canvas.create_text(14, mid - 9, text=name, anchor='w', fill=ink,
                               font=(font, 10, 'bold'))
            if graph is None:
                canvas.create_text(14, mid + 10, text='—', anchor='w', fill=ink)
                continue
            signal = graph[i]
            peak = max(5.0, float(abs(signal).max()))
            canvas.create_text(14, mid + 10, text=f'±{peak:.0f}', anchor='w',
                               fill=ink, font=(font, 9))
            points = []
            for j, value in enumerate(signal):
                points.extend((left + (right - left) * j / max(1, len(signal) - 1),
                               mid - 29 * value / peak))
            if len(points) >= 4:
                canvas.create_line(*points, fill=colors[i], width=1.5)
        for k in range(5):
            x = left + (right - left) * k / 4
            t = (k / 4 - 1) * WINDOW / FS
            label = f'{t:g} с' if k in (0, 4) else f'{t:g}'
            canvas.create_text(x, 225, text=label, fill=ink, font=(font, 9),
                               anchor='e' if k == 4 else 'center')
        root.after(100, refresh)

    root.update_idletasks()
    width = max(720, content.winfo_reqwidth() + 40)
    height = max(710, content.winfo_reqheight() + 24)
    x = max(0, (root.winfo_screenwidth() - width) // 2)
    y = max(0, (root.winfo_screenheight() - height) // 2 - 20)
    root.geometry(f'{width}x{height}+{x}+{y}')

    server = uvicorn.Server(
        uvicorn.Config(
            create_app(player),
            host='127.0.0.1',
            port=8000,
            log_level='info',
            access_log=True,
            ws='none'
        )
    )
    thread = Thread(target=server.run, daemon=True)
    thread.start()
    try:
        for _ in range(100):
            if server.started or not thread.is_alive():
                break
            time.sleep(.05)
        if not server.started:
            messagebox.showerror('Ошибка', 'Не удалось запустить HTTP-сервер на порту 8000')
            root.destroy()
            return
        refresh()
        root.mainloop()
    finally:
        player.stop()
        server.should_exit = True
        thread.join(timeout=3)


if __name__ == '__main__':
    main()
