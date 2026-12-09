extends Node2D

@export var player_bar: ProgressBar
@export var enemy_bar: ProgressBar
@export var pause_menu: Control

var tween: Tween

# Called when the node enters the scene tree for the first time.
func _ready() -> void:
	SignalBus.enemy_hp_changed.connect(enemy_hp_display)
	SignalBus.player_hp_changed.connect(player_hp_display)
	pass # Replace with function body.

func enemy_hp_display(n: int) -> void: 
	var ratio: float = n / 100.
	if tween: 
		tween.kill()
	tween = create_tween()
	tween.tween_property(enemy_bar, "value", ratio * 100, 0.2)
	

func player_hp_display(n: int) -> void:
	var ratio: float = n / 200.
	if tween: 
		tween.kill()
	tween = create_tween()
	tween.tween_property(player_bar, "value", ratio * 100, 0.2)

# Called every frame. 'delta' is the elapsed time since the previous frame.
func _process(delta: float) -> void:
	pass
