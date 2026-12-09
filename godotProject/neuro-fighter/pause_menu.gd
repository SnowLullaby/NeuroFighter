extends Control

var endgame = false

# Called when the node enters the scene tree for the first time.
func _ready() -> void:
	SignalBus.enemy_defeated.connect(handle_win)
	SignalBus.player_defeated.connect(handle_defeat)

func handle_win() -> void: 
	toggle_pause()
	endgame = true
	$RichTextLabel.text = "YOU WIN"

func handle_defeat() -> void: 
	toggle_pause()
	endgame = true
	$RichTextLabel.text = "YOU LOSE"

func toggle_pause() -> void: 
	get_tree().paused = not (get_tree().paused)
	self.visible = not (self.visible)
	
# Called every frame. 'delta' is the elapsed time since the previous frame.
func _process(delta: float) -> void:
	if Input.is_action_just_pressed("pause"):
		if !endgame:
			toggle_pause()
		else: 
			toggle_pause()
			get_tree().reload_current_scene()
