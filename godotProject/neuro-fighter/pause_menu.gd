extends Control

var endgame = false

func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS

	SignalBus.enemy_defeated.connect(handle_win)
	SignalBus.player_defeated.connect(handle_defeat)
	ServerPoll.neuro_action.connect(handle_neuro_action)

func handle_win() -> void:
	toggle_pause()
	endgame = true
	$RichTextLabel.text = "YOU WIN"

func handle_defeat() -> void:
	toggle_pause()
	endgame = true
	$RichTextLabel.text = "YOU LOSE"

func toggle_pause() -> void:
	get_tree().paused = not get_tree().paused
	self.visible = get_tree().paused

func _input(event: InputEvent) -> void:
	if event.is_action_pressed("pause"):
		perform_pause()

func handle_neuro_action(action: String) -> void:
	if action == "pause":
		perform_pause()

func perform_pause() -> void:
	if not endgame:
		toggle_pause()
	else:
		get_tree().paused = false
		get_tree().reload_current_scene()
