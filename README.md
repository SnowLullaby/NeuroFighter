# NeuroFighter

Проект состоит из двух частей:
- `server` - Python-сервер BCI: обучение модели, воспроизведение EDF/LSL, локальный HTTP API для Godot и графический монитор ЭЭГ.
- `godotProject` - игра на движке Godot.

## Cервер

Сервер читает EDF-запись по шагам, как входящий поток устройства: по 16 отсчетов на канал каждые 0.1 с при 160 Гц. После накопления окна 2 с модель классифицирует состояние и кладет результат в FIFO-очередь. 
Команда хранится не более 2 секунд; если игра забирает её через `GET /prediction`, она удаляется сразу. 

## Запуск и сборка

1. `install.bat` - создать `.venv` и установить зависимости.
2. `download.bat` - скачать нужные EDF из EEGMMIDB.
3. `train.bat` - обучить модель и сохранить `models/model.pt`.
4. `run_server.bat` - открыть GUI и API `http://127.0.0.1:8000/prediction`.
5. `build.bat` - собрать сервер в `dist/NeuroFighterServer/NeuroFighterServer.exe`.
6. `package_release.bat` - сделать общий архив `NeuroFighter-release.zip` из собранного сервера и папки `godotProject`.
