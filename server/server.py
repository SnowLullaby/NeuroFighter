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
from eeg import FS, WINDOW, HOP, CLASSES, load_model, open_edf, predict

BASE = Path(sys.executable if getattr(sys, 'frozen', False) else __file__).resolve().parent
MODEL = BASE / 'models' / 'model.pt'
TTL = 2.0
THRESHOLD = 0.45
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
            self.graph = None
        self.thread = Thread(target=self.play, args=(paths,), daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        with self.lock:
            self.queue.clear()
            self.running = False

    def play(self, paths):
        message = 'Запись закончилась'
        feet_latched = False
        last_action = 'REST'
        try:
            model, meta = load_model(MODEL)
            # Разрешаем тестовые записи и один явно синтетический EDF.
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
                        self.message = f'{title}: накопление 2 секунд ЭЭГ'
                    previous = None
                    start = time.monotonic()
                    for end in range(WINDOW, raw.n_times + 1, HOP):
                        if self.stop_event.wait(max(0, start + end / FS - time.monotonic())):
                            break
                        window = raw.get_data(picks=picks, start=end-WINDOW, stop=end).astype('float32') * 1e6
                        probs = predict(model, window)
                        raw_class = CLASSES[int(probs.argmax())]
                        confidence = float(probs.max())
                        candidate = raw_class if confidence >= THRESHOLD else None
                        confirmed = candidate is not None and candidate == previous
                        action = candidate if confirmed else 'REST'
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
                                     'available': True, 'time': end / FS}
                            self.queue.append((time.monotonic() + TTL, event))
                            self.message = f'{title} | {end / FS:.1f} с\n{raw_class} → {action} | {confidence:.2f}'
                            last_action = action
                    self.stop_event.wait(max(0, start + raw.n_times / FS - time.monotonic()))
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
        return player.prediction()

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
    root.geometry('540x570')
    root.resizable(False, False)

    if (BASE / 'podvorotnia.jpg').exists():
        from PIL import Image, ImageTk
        image = Image.open(BASE / 'podvorotnia.jpg').resize((540, 260), Image.LANCZOS)
        background = ImageTk.PhotoImage(image)
        tk.Label(root, image=background).place(x=0, y=0, width=540, height=260)
    paths = []
    selected = tk.StringVar(value='Файлы не выбраны')
    status = tk.StringVar()

    def choose():
        files = filedialog.askopenfilenames(filetypes=[('EDF', '*.edf')])
        if files:
            paths[:] = files
            selected.set(' → '.join(Path(p).name for p in paths))

    def start():
        try:
            player.start(list(paths))
        except ValueError as e:
            messagebox.showerror('Ошибка', str(e))

    def refresh():
        with player.lock:
            status.set(player.message)
            graph = player.graph
        canvas.delete('all')
        for i, name in enumerate(('C3', 'Cz', 'C4')):
            mid = 45 + i * 90
            canvas.create_text(8, mid - 12, text=name, anchor='w', fill='white')
            canvas.create_line(65, mid, 505, mid, fill='#526070')
            if graph is None:
                continue
            signal = graph[i]
            peak = max(5.0, float(abs(signal).max()))
            canvas.create_text(8, mid + 8, text=f'±{peak:.0f}', anchor='w', fill='white')
            points = []
            for j, value in enumerate(signal):
                points.extend((65 + 440 * j / (len(signal) - 1), mid - 36 * value / peak))
            canvas.create_line(*points, fill=('#70c8ff', '#84deb0', '#ffca78')[i])
        root.after(100, refresh)

    tk.Button(root, text='Выбрать EDF', command=choose).pack(pady=8)
    tk.Label(root, textvariable=selected, wraplength=500).pack()
    tk.Button(root, text='Запустить', command=start).pack(pady=6)
    tk.Button(root, text='Остановить', command=player.stop).pack()
    tk.Label(root, textvariable=status, wraplength=500).pack(pady=12)
    tk.Label(root, text='http://127.0.0.1:8000/prediction').pack()
    tk.Label(root, text='ЭЭГ: последние 2 с, мкВ').pack(pady=(15, 2))
    canvas = tk.Canvas(root, width=520, height=270, bg='#17232f', highlightthickness=0)
    canvas.pack(pady=5)

    server = uvicorn.Server(uvicorn.Config(create_app(player), host='127.0.0.1', port=8000, log_level='warning', ws='none'))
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
